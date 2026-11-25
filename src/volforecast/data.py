"""Bloomberg loading, universe selection and cleaning (CLAUDE.md section 2).

Pipeline of ``clean_panel``:
    prices: rule 1 -> rule 2 -> rule 2b, then IV: rule 3
    -> universe (first date with the 4 IV fields, after rule 3)
    -> kept assets only: rule 4 -> rule 5 -> rule 6.
Every rule returns the cleaned table and its counts per asset; the counts
become results/data_qc.csv.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.features import garman_klass

PRICE_FIELDS = ["open", "high", "low", "close"]
IV_FIELDS = ["iv1m", "iv3m", "iv90", "iv110"]
FIELDS = PRICE_FIELDS + IV_FIELDS
RAW_COLUMNS = ["date", *FIELDS, "ticker"]

BLOCK_WIDTH = 10                # Bloomberg sheet: 9 data columns + 1 empty column per asset
IV_MIN, IV_MAX = 5.0, 300.0     # rule 3
SPIKE_WINDOW = 10               # rule 4: median of the 10 previous rows...
SPIKE_MIN_VALUES = 5            # ...computed only if at least 5 of them are valid
SPIKE_RATIO = 2.5               # ...spike if IV moves by more than x2.5 from it
CALM_WINDOW = 22                # ...unless the day is turbulent: Garman-Klass variance
CALM_MIN_VALUES = 10            #    above 4 x its median over the 22 previous rows
CALM_RATIO = 4.0                #    (at least 10 values) -> genuine jump, kept
FFILL_LIMIT = 5                 # rule 5

# Windows checked by spike_diagnostics: name -> (start, end, ticker or None for all assets)
Windows = dict[str, tuple[str, str, str | None]]
KNOWN_SPIKE_CASES: Windows = {   # artefacts rule 4 must catch (CLAUDE.md section 2)
    "expiry_2010_04_16": ("2010-04-16", "2010-04-16", None),
    "expiry_2010_07_16": ("2010-07-16", "2010-07-16", None),
    "tmo_2006_12": ("2006-12-01", "2006-12-31", "TMO"),
    "nky_all_dates": ("1900-01-01", "2100-01-01", "NKY"),
}
CRISIS_WINDOWS: Windows = {      # genuine jumps rule 4 must not erase
    "covid_2020_03": ("2020-02-20", "2020-04-15", None),
    "yen_carry_2024_08": ("2024-07-31", "2024-08-15", None),
    "tariffs_2025_04": ("2025-04-01", "2025-04-30", None),
}

Counts = dict[str, pd.Series]


@dataclass(frozen=True)
class CleanResult:
    """Output of clean_panel."""

    panel: pd.DataFrame     # cleaned rows of the kept assets, sorted by ticker and date
    qc: pd.DataFrame        # one row per kept asset, one column per counter
    universe: pd.DataFrame  # every asset: ticker, iv_start, kept
    jumps: pd.DataFrame     # rule 4 candidates: ticker, date, field, ratio, gk_ratio, removed


# ---------------------------------------------------------------- loading


def _short_ticker(ticker: str) -> str:
    """'AAPL US Equity' -> 'AAPL', 'SPX Index' -> 'SPX'."""
    return ticker.replace(" US Equity", "").replace(" Index", "").strip()


def load_bloomberg(path: Path) -> pd.DataFrame:
    """Read the 'Data' sheet (one block of 10 columns per asset) into a long table."""
    sheet = pd.read_excel(path, sheet_name="Data", header=None)
    frames = []
    for start in range(0, sheet.shape[1], BLOCK_WIDTH):
        ticker = sheet.iat[0, start]
        if not isinstance(ticker, str):
            continue
        block = sheet.iloc[1:, start:start + len(FIELDS) + 1].copy()
        block.columns = ["date", *FIELDS]
        block["date"] = pd.to_datetime(block["date"], errors="coerce")
        block = block.dropna(subset=["date"])  # trailing empty rows of shorter blocks
        block[FIELDS] = block[FIELDS].apply(pd.to_numeric, errors="coerce")  # '#N/A N/A' -> NaN
        block["ticker"] = _short_ticker(ticker)
        frames.append(block)
    return pd.concat(frames, ignore_index=True)[RAW_COLUMNS]


def load_raw(xlsx: Path, cache_dir: Path) -> pd.DataFrame:
    """load_bloomberg with a parquet cache, rebuilt when the xlsx is newer."""
    cache = cache_dir / f"{xlsx.stem}_long.parquet"
    if cache.exists() and cache.stat().st_mtime >= xlsx.stat().st_mtime:
        return pd.read_parquet(cache)
    raw = load_bloomberg(xlsx)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(cache, index=False)
    return raw


# ----------------------------------------------------------------- helpers


def _count(df: pd.DataFrame, flags: pd.Series | pd.DataFrame) -> pd.Series:
    """Number of flagged rows (Series) or flagged values (DataFrame) per asset."""
    per_row = flags.sum(axis=1) if isinstance(flags, pd.DataFrame) else flags
    return per_row.astype(int).groupby(df["ticker"]).sum()


def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Copy, fix dtypes, sort by asset and date; refuse duplicated (ticker, date)."""
    df = raw[RAW_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df[FIELDS] = df[FIELDS].astype(float)
    df = df.sort_values(["ticker", "date"], ignore_index=True)
    duplicated = df.duplicated(["ticker", "date"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicated (ticker, date) rows")
    return df


# ----------------------------------------------------------- price rules


def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rows with all 8 fields missing (outside the asset's history): drop, count apart."""
    empty = df[FIELDS].isna().all(axis=1)
    return df.loc[~empty], {"r0_empty_rows": _count(df, empty)}


def drop_bad_prices(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 1: H, L or C missing, or H <= L -> drop the row (a day without trading)."""
    bad = df[["high", "low", "close"]].isna().any(axis=1) | (df["high"] <= df["low"])
    return df.loc[~bad], {"r1_bad_prices_dropped": _count(df, bad)}


def fill_missing_open(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 2: missing O -> close of the last kept row, clipped into [L, H].

    Must run after rule 1, so that the previous row is a kept row.
    """
    missing = df["open"].isna()
    previous_close = df.groupby("ticker")["close"].shift(1)
    proxy = previous_close.clip(lower=df["low"], upper=df["high"])
    out = df.assign(open=df["open"].fillna(proxy))
    return out, {"r2_open_filled": _count(df, missing & out["open"].notna())}


def drop_nonpositive_gk(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 2b: Garman-Klass variance <= 0 or undefined -> drop the row.

    Also counts, for information only, rows with O or C outside [L, H].
    """
    v = garman_klass(df["open"], df["high"], df["low"], df["close"])
    bad = ~(v > 0)  # also catches NaN (open still missing on an asset's first row)
    outside = ~df["open"].between(df["low"], df["high"]) | ~df["close"].between(df["low"], df["high"])
    counts = {
        "r2b_gk_nonpositive_dropped": _count(df, bad),
        "info_oc_outside_hl": _count(df, outside & df["open"].notna()),
    }
    return df.loc[~bad], counts


# -------------------------------------------------------------- IV rules


def mask_iv_out_of_range(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 3: IV outside [5, 300] -> NaN."""
    bad = df[IV_FIELDS].lt(IV_MIN) | df[IV_FIELDS].gt(IV_MAX)
    out = df.copy()
    out[IV_FIELDS] = df[IV_FIELDS].mask(bad)
    return out, {"r3_iv_out_of_range": _count(df, bad)}


def _trailing_median(log_iv: pd.DataFrame) -> pd.DataFrame:
    """Median of rows t-10..t-1 (not t itself), NaN ignored, at least 5 values."""
    return log_iv.shift(1).rolling(SPIKE_WINDOW, min_periods=SPIKE_MIN_VALUES).median()


def gk_turbulence(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass variance of day t / its median over the 22 previous rows.

    Uses rows <= t only. NaN with fewer than 10 previous values.
    """
    v = garman_klass(df["open"], df["high"], df["low"], df["close"])
    reference = v.groupby(df["ticker"]).transform(
        lambda s: s.shift(1).rolling(CALM_WINDOW, min_periods=CALM_MIN_VALUES).median())
    return v / reference


def mask_iv_spikes(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts, pd.DataFrame]:
    """Rule 4, field by field: IV moving by more than x2.5 from the median of its
    10 previous rows -> NaN, unless the day is turbulent (genuine jump, kept).

    A day is turbulent if gk_turbulence > 4; NaN turbulence counts as calm.
    Returns the cleaned table, the counts and the list of candidate jumps.
    """
    log_iv = np.log(df[IV_FIELDS])
    deviation = log_iv - log_iv.groupby(df["ticker"]).transform(_trailing_median)
    jump = deviation.abs() > np.log(SPIKE_RATIO)  # NaN deviation -> False: not tested
    turbulence = gk_turbulence(df)
    calm = ~(turbulence > CALM_RATIO)
    spike = jump.mul(calm, axis=0).astype(bool)  # row by row: jump AND calm day
    out = df.copy()
    out[IV_FIELDS] = df[IV_FIELDS].mask(spike)
    counts = {"r4_iv_spikes": _count(df, spike), "info_r4_jumps_kept": _count(df, jump & ~spike)}
    return out, counts, _jump_table(df, jump, spike, deviation, turbulence)


def _jump_table(df: pd.DataFrame, jump: pd.DataFrame, spike: pd.DataFrame,
                deviation: pd.DataFrame, turbulence: pd.Series) -> pd.DataFrame:
    """One row per candidate jump: ticker, date, field, ratio, gk_ratio, removed."""
    parts = [
        pd.DataFrame({
            "ticker": df.loc[jump[f], "ticker"],
            "date": df.loc[jump[f], "date"],
            "field": f,
            "ratio": np.exp(deviation.loc[jump[f], f]),  # IV_t / trailing median
            "gk_ratio": turbulence.loc[jump[f]],
            "removed": spike.loc[jump[f], f],
        })
        for f in IV_FIELDS
    ]
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"], ignore_index=True)


def fill_iv_gaps(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 5: forward-fill IV gaps over at most 5 rows, asset by asset."""
    by_asset = df.groupby("ticker")[IV_FIELDS]
    filled = by_asset.ffill(limit=FFILL_LIMIT)
    started = by_asset.transform(lambda x: x.notna().cummax())  # after the first valid value
    out = df.copy()
    out[IV_FIELDS] = filled
    counts = {
        "r5_iv_filled": _count(df, df[IV_FIELDS].isna() & filled.notna()),
        "r5_iv_still_missing": _count(df, filled.isna() & started),
    }
    return out, counts


def count_zero_skew(df: pd.DataFrame) -> tuple[pd.DataFrame, Counts]:
    """Rule 6: IV90 = IV110 -> keep the row, only count it."""
    return df, {"r6_zero_skew": _count(df, df["iv90"].eq(df["iv110"]))}


# --------------------------------------------------------------- universe


def select_universe(df: pd.DataFrame, iv_start_before: dt.date) -> pd.DataFrame:
    """Keep an asset if its 4 IV fields are all filled on some day before the cutoff."""
    complete = df[IV_FIELDS].notna().all(axis=1)
    iv_start = df.loc[complete].groupby("ticker")["date"].min()
    tickers = pd.Index(df["ticker"].unique(), name="ticker")
    table = iv_start.reindex(tickers).rename("iv_start").reset_index()
    table["kept"] = table["iv_start"] < pd.Timestamp(iv_start_before)  # NaT -> False
    return table


# --------------------------------------------------------------- pipeline


def clean_panel(raw: pd.DataFrame, iv_start_before: dt.date) -> CleanResult:
    """Apply the whole cleaning of CLAUDE.md section 2, in the decided order."""
    df = _prepare(raw)
    counts: Counts = {"n_rows_raw": _count(df, pd.Series(True, index=df.index))}
    for rule in (drop_empty_rows, drop_bad_prices, fill_missing_open,
                 drop_nonpositive_gk, mask_iv_out_of_range):
        df, rule_counts = rule(df)
        counts.update(rule_counts)
    universe = select_universe(df, iv_start_before)
    kept = sorted(universe.loc[universe["kept"], "ticker"])
    df = df.loc[df["ticker"].isin(kept)]
    df, rule_counts, jumps = mask_iv_spikes(df)
    counts.update(rule_counts)
    for rule in (fill_iv_gaps, count_zero_skew):
        df, rule_counts = rule(df)
        counts.update(rule_counts)
    counts["n_rows_clean"] = _count(df, pd.Series(True, index=df.index))
    qc = pd.DataFrame(counts).loc[kept].astype(int).rename_axis("ticker")
    return CleanResult(df.reset_index(drop=True), qc, universe, jumps)


# ------------------------------------------------------------ diagnostics


def in_window(jumps: pd.DataFrame, start: str, end: str, ticker: str | None) -> pd.Series:
    """Rows of the jump table inside [start, end], for one ticker or for all (None)."""
    selected = jumps["date"].between(start, end)
    if ticker is not None:
        selected &= jumps["ticker"] == ticker
    return selected


def spike_diagnostics(jumps: pd.DataFrame, windows: Windows) -> pd.DataFrame:
    """Rule 4 per window: candidate jumps, removed (calm day), kept (turbulent day)."""
    rows = {}
    for name, window in {"all": ("1900-01-01", "2100-01-01", None), **windows}.items():
        w = jumps.loc[in_window(jumps, *window)]
        removed = w[w["removed"]]
        rows[name] = {
            "candidates": len(w),
            "removed": len(removed),
            "kept_turbulent": len(w) - len(removed),
            "assets_removed": removed["ticker"].nunique(),
            "max_assets_removed_same_day":
                int(removed.groupby("date")["ticker"].nunique().max()) if len(removed) else 0,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("window")
