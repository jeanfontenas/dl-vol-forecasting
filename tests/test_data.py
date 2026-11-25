"""Each cleaning rule catches exactly the anomalies injected in the synthetic panel."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.data import (
    IV_FIELDS,
    RAW_COLUMNS,
    CleanResult,
    _prepare,
    clean_panel,
    count_zero_skew,
    drop_bad_prices,
    drop_empty_rows,
    drop_nonpositive_gk,
    fill_iv_gaps,
    fill_missing_open,
    load_bloomberg,
    mask_iv_out_of_range,
    mask_iv_spikes,
)

Keys = set[tuple[str, pd.Timestamp]]


def _keys(df: pd.DataFrame) -> Keys:
    """Set of (ticker, date) of a table."""
    return set(zip(df["ticker"], df["date"]))


def _injected(anomalies: pd.DataFrame, *kinds: str) -> Keys:
    return _keys(anomalies[anomalies["kind"].isin(kinds)])


@pytest.fixture(scope="session")
def prepared(synthetic_raw: pd.DataFrame) -> pd.DataFrame:
    return _prepare(synthetic_raw)


@pytest.fixture(scope="session")
def after_price_rules(prepared: pd.DataFrame) -> pd.DataFrame:
    df = prepared
    for rule in (drop_empty_rows, drop_bad_prices, fill_missing_open, drop_nonpositive_gk):
        df, _ = rule(df)
    return df


@pytest.fixture(scope="session")
def cleaned(synthetic_raw: pd.DataFrame) -> CleanResult:
    return clean_panel(synthetic_raw, dt.date(2010, 1, 1))


def test_rule_1_drops_exactly_missing_or_flat_prices(prepared: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    out, counts = drop_bad_prices(prepared)
    dropped = _keys(prepared) - _keys(out)
    assert dropped == _injected(synthetic_anomalies, "ohlc_missing", "high_eq_low")
    assert counts["r1_bad_prices_dropped"].sum() == len(dropped)


def test_rule_2_fills_exactly_missing_opens(prepared: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    df, _ = drop_bad_prices(prepared)
    out, counts = fill_missing_open(df)
    filled = _keys(df[df["open"].isna()])
    assert filled == _injected(synthetic_anomalies, "open_missing")
    assert counts["r2_open_filled"].sum() == len(filled)
    assert out["open"].between(out["low"], out["high"]).loc[df["open"].isna()].all()


def test_rule_2_uses_the_close_of_the_last_kept_row() -> None:
    """Day 2 is dropped by rule 1: day 3's open comes from day 1's close."""
    df = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "open": [100.0, 101.0, np.nan],
        "high": [102.0, 103.0, 104.0],
        "low": [99.0, 100.0, 97.0],
        "close": [101.5, np.nan, 103.0],
        "iv1m": 20.0, "iv3m": 20.0, "iv90": 21.0, "iv110": 19.0,
        "ticker": "AAA",
    })
    out, _ = fill_missing_open(drop_bad_prices(_prepare(df))[0])
    assert out["open"].tolist() == [100.0, 101.5]
    clipped, _ = fill_missing_open(df.assign(low=[99.0, 100.0, 102.0]).iloc[[0, 2]])
    assert clipped["open"].iat[1] == 102.0  # 101.5 clipped into [102, 104]


def test_rule_2b_drops_exactly_negative_garman_klass(prepared: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    df, _ = fill_missing_open(drop_bad_prices(prepared)[0])
    out, counts = drop_nonpositive_gk(df)
    assert _keys(df) - _keys(out) == _injected(synthetic_anomalies, "open_outside_range")
    assert counts["info_oc_outside_hl"].sum() == 2


def test_rule_2b_drops_a_first_row_whose_open_cannot_be_filled() -> None:
    df = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "open": [np.nan, 101.0],
        "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0],
        "iv1m": 20.0, "iv3m": 20.0, "iv90": 21.0, "iv110": 19.0, "ticker": "AAA",
    })
    out, counts = drop_nonpositive_gk(fill_missing_open(_prepare(df))[0])
    assert len(out) == 1 and counts["r2b_gk_nonpositive_dropped"].sum() == 1


def test_rule_3_masks_exactly_out_of_range_ivs(after_price_rules: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    out, counts = mask_iv_out_of_range(after_price_rules)
    masked = after_price_rules["iv1m"].notna() & out["iv1m"].isna()
    assert _keys(after_price_rules[masked]) == _injected(synthetic_anomalies, "iv_too_low", "iv_too_high")
    assert counts["r3_iv_out_of_range"].sum() == 2


def test_rule_4_masks_exactly_the_spikes(after_price_rules: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    df, _ = mask_iv_out_of_range(after_price_rules)  # order 3 -> 4: 1.18 is not a "spike"
    out, counts, jumps = mask_iv_spikes(df)
    removed, kept = jumps[jumps["removed"]], jumps[~jumps["removed"]]
    assert _keys(removed) == _injected(synthetic_anomalies, "iv_spike")
    assert _keys(kept) == _injected(synthetic_anomalies, "iv_jump_turbulent")
    assert set(jumps["field"]) == {"iv1m"} and (jumps["ratio"] > 2.5).all()
    assert (kept["gk_ratio"] > 4).all() and not (removed["gk_ratio"] > 4).any()
    assert counts["r4_iv_spikes"].sum() == 3 and counts["info_r4_jumps_kept"].sum() == 2
    kept_rows = df.set_index(["ticker", "date"]).index.isin(list(_keys(kept)))
    assert out.loc[kept_rows, "iv1m"].notna().all()  # genuine jumps are not masked


def _iv_jump_table(iv: list[float], high: list[float] | None = None) -> pd.DataFrame:
    """One asset with constant calm prices (or a custom high) and a given IV1M path."""
    n = len(iv)
    return pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=n), "ticker": "AAA",
        "open": 100.0, "high": high or [101.0] * n, "low": 99.0, "close": 100.5,
        "iv1m": iv, "iv3m": 20.0, "iv90": 21.0, "iv110": 19.0,
    })


def test_rule_4_needs_five_previous_values() -> None:
    iv = [20.0, 20.0, 20.0, 20.0, 80.0, 20.0, 20.0, 20.0, 20.0, 20.0, 80.0]
    _, _, jumps = mask_iv_spikes(_iv_jump_table(iv))
    assert jumps["date"].tolist() == [pd.Timestamp("2020-01-15")]  # row 4 has only 4 previous values
    assert jumps["removed"].all()  # calm day


def test_rule_4_keeps_a_jump_on_a_turbulent_day() -> None:
    """Same IV jump on row 10; the day's range is 10x wider -> GK ratio about 100 > 4."""
    iv = [20.0] * 10 + [80.0]
    high = [101.0] * 10 + [120.0]
    out, counts, jumps = mask_iv_spikes(_iv_jump_table(iv, high))
    assert len(jumps) == 1 and not jumps["removed"].iat[0]
    assert out["iv1m"].iat[10] == 80.0
    assert counts["info_r4_jumps_kept"].sum() == 1


def test_rule_5_fills_gaps_of_at_most_5_rows(after_price_rules: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    out, counts = fill_iv_gaps(after_price_rules)
    gaps = synthetic_anomalies[synthetic_anomalies["kind"].str.startswith("iv_gap")]
    long_gap = gaps[gaps["kind"] == "iv_gap_long"].sort_values("date")
    keys = list(zip(out["ticker"], out["date"]))
    still_nan = {k for k, missing in zip(keys, out["iv1m"].isna()) if missing}
    assert _keys(long_gap.iloc[5:]) <= still_nan          # last 3 days of the 8-day gap
    assert not (_keys(long_gap.iloc[:5]) & still_nan)      # first 5 days filled
    assert not (_injected(synthetic_anomalies, "iv_gap_short") & still_nan)


def test_rule_6_only_counts_zero_skew(after_price_rules: pd.DataFrame) -> None:
    out, counts = count_zero_skew(after_price_rules)
    assert out is after_price_rules
    assert counts["r6_zero_skew"].sum() == 3


def test_universe_keeps_5_synthetic_assets(cleaned: CleanResult) -> None:
    u = cleaned.universe.set_index("ticker")
    assert sorted(u.index[u["kept"]]) == ["SYN1", "SYN2", "SYN3", "SYN4", "SYN5"]
    assert u.loc["SYN6", "iv_start"] >= pd.Timestamp("2013-01-01")
    assert set(cleaned.panel["ticker"]) == set(u.index[u["kept"]])


def test_qc_report_is_consistent(cleaned: CleanResult) -> None:
    qc = cleaned.qc
    assert list(qc.index) == ["SYN1", "SYN2", "SYN3", "SYN4", "SYN5"]
    dropped = qc[["r0_empty_rows", "r1_bad_prices_dropped", "r2b_gk_nonpositive_dropped"]].sum(axis=1)
    assert (qc["n_rows_raw"] - dropped == qc["n_rows_clean"]).all()
    assert (qc["n_rows_clean"] == cleaned.panel.groupby("ticker").size()).all()


def test_clean_panel_has_no_bad_values(cleaned: CleanResult) -> None:
    p = cleaned.panel
    assert (p["high"] > p["low"]).all()
    ivs = p[IV_FIELDS]
    assert (ivs.isna() | (ivs.ge(5) & ivs.le(300))).all().all()
    assert not p.duplicated(["ticker", "date"]).any()


def test_duplicated_rows_are_refused(synthetic_raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        _prepare(pd.concat([synthetic_raw.head(3), synthetic_raw.head(1)]))


def test_load_bloomberg_reads_the_block_layout(tmp_path: Path) -> None:
    """Two assets in the Bloomberg layout: ticker on row 1, 9 columns + 1 empty per block."""
    dates = pd.bdate_range("2020-01-01", periods=3).to_pydatetime().tolist()
    na = "#N/A N/A"
    block_a = [["AAA US Equity"] + [None] * 9] + [
        [d, 100.0, 101.0, 99.0, 100.5, 20.0, 21.0, 22.0, 18.0, None] for d in dates]
    block_b = [["SPX Index"] + [None] * 8] + [
        [dates[0], na, 3010.0, 2990.0, 3000.0, 15.0, na, 16.0, 14.0], [None] * 9, [None] * 9]
    sheet = pd.DataFrame([a + b for a, b in zip(block_a, block_b)])
    path = tmp_path / "fake_bbg.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame([["params"]]).to_excel(writer, sheet_name="Params", header=False, index=False)
        sheet.to_excel(writer, sheet_name="Data", header=False, index=False)

    raw = load_bloomberg(path)
    assert list(raw.columns) == RAW_COLUMNS
    assert raw.groupby("ticker").size().to_dict() == {"AAA": 3, "SPX": 1}
    spx = raw[raw["ticker"] == "SPX"].iloc[0]
    assert np.isnan(spx["open"]) and np.isnan(spx["iv3m"]) and spx["close"] == 3000.0
    assert pd.api.types.is_datetime64_any_dtype(raw["date"])
