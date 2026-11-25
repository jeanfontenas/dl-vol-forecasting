"""Synthetic raw panel with the layout of ``load_bloomberg``'s output.

Used by the tests and by the ``--synthetic`` demo: no Bloomberg data needed.

Each asset gets:
- its own trading calendar (business days minus random holidays);
- a latent daily log-volatility h_t that follows an AR(1) process;
- OHLC prices from an overnight gap plus an intraday random walk;
- implied volatilities = expected volatility over the next 21 (or 63) days,
  computed from the latent h_t, times a premium, times noise. Prices only give
  a noisy view of h_t, so the IV carries extra information, as on real data.

The last two assets enter late: one in 2008 (kept by the universe rule), one
whose IVs only start in 2013 (excluded). Anomalies like those of the real data
are injected and listed in a log, so that the cleaning tests know what to find.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volforecast.data import IV_FIELDS, PRICE_FIELDS, RAW_COLUMNS, gk_turbulence

START, END = "2005-01-03", "2026-11-16"
LATE_PRICE_START = "2008-06-02"  # late entrant, kept by the universe rule
LATE_IV_START = "2013-01-02"     # IVs start after 2010-01-01: excluded

PHI, ETA = 0.98, 0.08    # AR(1) of daily log-vol: persistence, shock size (stationary sd 0.40)
HOLIDAY_RATE = 0.035     # share of business days without trading (about 9 per year)
OVERNIGHT_SHARE = 0.2    # share of the daily variance between close and next open
INTRADAY_STEPS = 48
IV_CLIP = (6.0, 250.0)   # keeps clean IVs (and IV90, IV110) inside the [5, 300] filter

ANOMALY_COUNTS = {
    "ohlc_missing": 4,        # whole OHLC missing, like an SX5E holiday row
    "high_eq_low": 3,         # O = H = L = C: Garman-Klass variance is 0
    "open_missing": 5,
    "open_outside_range": 2,  # open far above the high: Garman-Klass < 0 (open point C1)
    "iv_too_low": 1,          # 1.18, like NKY on 2024-02-07
    "iv_too_high": 1,
    "iv_spike": 3,            # IV1M = 3 x median of the 10 previous rows (ln 3 > ln 2.5)
    "iv_jump_turbulent": 2,   # same jump on a turbulent day: a genuine jump, rule 4 keeps it
    "iv_gap_short": 3,        # 3 missing days: filled by ffill(limit=5)
    "iv_gap_long": 1,         # 8 missing days: the last 3 stay missing
    "skew_zero": 3,           # IV90 = IV110
}
GAP_LENGTHS = {"iv_gap_short": 3, "iv_gap_long": 8}
ANCHOR_SPACING = 30  # rows between two anomalies of the same asset


@dataclass(frozen=True)
class AssetSpec:
    """Static description of one synthetic asset."""

    ticker: str
    price_start: str
    iv_start: str
    mean_vol: float  # long-run annualised volatility, e.g. 0.25 for 25 %


def make_synthetic_raw(n_assets: int = 6, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a raw panel shaped like ``load_bloomberg``'s output.

    Returns ``(raw, anomalies)``: ``raw`` has the columns RAW_COLUMNS, one row
    per (asset, trading day); ``anomalies`` lists every injected anomaly as
    (ticker, date, kind). Same seed, same panel.
    """
    if n_assets < 3:
        raise ValueError("n_assets must be >= 3 (two late entrants + one full history)")
    rng = np.random.default_rng(seed)  # one generator drives every random draw
    frames = [_simulate_asset(spec, rng) for spec in asset_specs(n_assets, rng)]
    raw = pd.concat(frames, ignore_index=True)
    raw, anomalies = _inject_anomalies(raw, rng)
    return raw[RAW_COLUMNS], anomalies


def asset_specs(n_assets: int, rng: np.random.Generator) -> list[AssetSpec]:
    """Assets SYN1..SYNn; the last two enter late (prices in 2008, IVs in 2013)."""
    specs = []
    for i in range(n_assets):
        price_start = LATE_PRICE_START if i == n_assets - 2 else START
        iv_start = LATE_IV_START if i == n_assets - 1 else price_start
        mean_vol = float(rng.uniform(0.18, 0.35))
        specs.append(AssetSpec(f"SYN{i + 1}", price_start, iv_start, mean_vol))
    return specs


# ------------------------------------------------------------- simulation


def _simulate_asset(spec: AssetSpec, rng: np.random.Generator) -> pd.DataFrame:
    """One asset: calendar, latent log-vol, OHLC prices and IVs."""
    dates = _calendar(spec.price_start, END, rng)
    mu = np.log(spec.mean_vol / np.sqrt(252))  # mean of the daily log-vol
    h = mu + _ar1(len(dates), rng)             # latent daily log-vol
    df = pd.concat([_simulate_ohlc(np.exp(h), rng), _simulate_iv(h, mu, rng)], axis=1)
    df.loc[dates < pd.Timestamp(spec.iv_start), IV_FIELDS] = np.nan
    df.insert(0, "date", dates)
    df["ticker"] = spec.ticker
    return df


def _calendar(start: str, end: str, rng: np.random.Generator) -> pd.DatetimeIndex:
    """Business days minus random holidays: each asset gets its own calendar."""
    days = pd.bdate_range(start, end)
    return days[rng.random(len(days)) > HOLIDAY_RATE]


def _ar1(n: int, rng: np.random.Generator) -> np.ndarray:
    """x_t = PHI * x_{t-1} + ETA * e_t, started from its stationary distribution."""
    shocks = ETA * rng.standard_normal(n)
    x = np.empty(n)
    x[0] = shocks[0] / np.sqrt(1 - PHI**2)
    for t in range(1, n):
        x[t] = PHI * x[t - 1] + shocks[t]
    return x


def _unit_student_t(n: int, rng: np.random.Generator, dof: int = 5) -> np.ndarray:
    """Student-t draws rescaled to unit variance (fat-tailed overnight gaps)."""
    return rng.standard_t(dof, n) / np.sqrt(dof / (dof - 2))


def _simulate_ohlc(sigma: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """OHLC from an overnight gap plus an intraday random walk.

    sigma[t] is the daily volatility of day t: the close-to-close log return
    has variance sigma[t]**2, split between overnight and intraday moves.
    """
    n = len(sigma)
    overnight = sigma * np.sqrt(OVERNIGHT_SHARE) * _unit_student_t(n, rng)
    step_sd = sigma * np.sqrt((1 - OVERNIGHT_SHARE) / INTRADAY_STEPS)
    steps = step_sd[:, None] * rng.standard_normal((n, INTRADAY_STEPS))
    log_close = np.log(100.0) + np.cumsum(overnight + steps.sum(axis=1))
    log_open = np.r_[np.log(100.0), log_close[:-1]] + overnight
    path = log_open[:, None] + np.cumsum(steps, axis=1)  # intraday log prices
    log_high = np.maximum.reduce([log_open, path.max(axis=1), log_close])
    log_low = np.minimum.reduce([log_open, path.min(axis=1), log_close])
    prices = np.exp(np.column_stack([log_open, log_high, log_low, log_close]))
    return pd.DataFrame(prices, columns=PRICE_FIELDS)


def _expected_variance(h: np.ndarray, mu: float, horizon: int) -> np.ndarray:
    """E_t[sum_{k=1..horizon} sigma^2_{t+k}] given the latent log-vol h_t.

    x = h - mu is an AR(1): x_{t+k} | x_t ~ N(PHI^k x_t, v_k) with
    v_k = ETA^2 (1 - PHI^(2k)) / (1 - PHI^2). Since sigma^2 = exp(2h),
    the log-normal mean gives E[exp(2 h_{t+k})] = exp(2 mu + 2 PHI^k x_t + 2 v_k).
    """
    k = np.arange(1, horizon + 1)
    v = ETA**2 * (1 - PHI ** (2 * k)) / (1 - PHI**2)
    exponent = 2 * mu + 2 * np.outer(h - mu, PHI**k) + 2 * v  # shape (n, horizon)
    return np.exp(exponent).sum(axis=1)


def _iv_points(expected_var: np.ndarray, horizon: int, premium: float, noise: np.ndarray) -> np.ndarray:
    """Annualised implied vol in points from the expected variance over `horizon` days."""
    vol = 100 * np.sqrt(expected_var * 252 / horizon) * np.exp(premium + noise)
    return np.clip(vol, *IV_CLIP)


def _simulate_iv(h: np.ndarray, mu: float, rng: np.random.Generator) -> pd.DataFrame:
    """IV1M, IV3M (ATM) and IV90, IV110 (skew): expected vol x premium x noise."""
    n = len(h)
    iv1m = _iv_points(_expected_variance(h, mu, 21), 21, 0.10, 0.05 * rng.standard_normal(n))
    iv3m = _iv_points(_expected_variance(h, mu, 63), 63, 0.08, 0.04 * rng.standard_normal(n))
    skew = np.clip(0.15 + 0.03 * rng.standard_normal(n), 0.02, 0.30)  # (IV90 - IV110) / IV1M
    return pd.DataFrame({
        "iv1m": iv1m,
        "iv3m": iv3m,
        "iv90": iv1m * (1 + skew / 2),
        "iv110": iv1m * (1 - skew / 2),
    })


# -------------------------------------------------------------- anomalies


def _inject_anomalies(raw: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject ANOMALY_COUNTS anomalies at distinct, well separated rows."""
    raw = raw.copy()
    kinds = [kind for kind, count in ANOMALY_COUNTS.items() for _ in range(count)]
    anchors = _pick_anchors(raw, len(kinds), rng)
    log = []
    for kind, row in zip(kinds, anchors):
        for r in _apply_anomaly(raw, kind, row):
            log.append((raw.at[r, "ticker"], raw.at[r, "date"], kind))
    return raw, pd.DataFrame(log, columns=["ticker", "date", "kind"])


def _pick_anchors(raw: pd.DataFrame, k: int, rng: np.random.Generator) -> np.ndarray:
    """Pick k rows on a 30-row grid per asset, so that anomalies never overlap.

    An anchor needs IVs 30 rows earlier (clean history for the spike median),
    30 rows left in its asset (room for the 8-day gap), and a median IV1M of
    the 10 previous rows in [10, 80], so that a spike (3 x that median) stays
    below 300 and only the spike rule can catch it. The day must also be calm
    (Garman-Klass below 2 x its recent median), so that rule 4 removes a spike.
    """
    by_asset = raw.groupby("ticker")
    pos = by_asset.cumcount()  # row number inside each asset
    size = by_asset["date"].transform("size")
    eligible = (
        (pos % ANCHOR_SPACING == 0)
        & (pos + ANCHOR_SPACING < size)
        & by_asset["iv1m"].shift(ANCHOR_SPACING).notna()
        & _previous_median_iv1m(raw).between(10, 80)
        & (gk_turbulence(raw) < 2)
    )
    return rng.choice(raw.index[eligible], size=k, replace=False)


def _previous_median_iv1m(raw: pd.DataFrame) -> pd.Series:
    """Median IV1M of the 10 previous rows of the same asset."""
    return raw.groupby("ticker")["iv1m"].transform(lambda s: s.shift(1).rolling(10).median())


def _widen_range(raw: pd.DataFrame, r: int) -> None:
    """Turbulent day: ln(H/L) = 4 x the widest range of the 22 previous rows.

    Garman-Klass then exceeds 15 x its recent median (> 4), O and C stay in [L, H].
    """
    width = 4 * np.log(raw.loc[r - 22:r - 1, "high"] / raw.loc[r - 22:r - 1, "low"]).max()
    body_high = max(raw.at[r, "open"], raw.at[r, "close"])
    body_low = min(raw.at[r, "open"], raw.at[r, "close"])
    raw.at[r, "high"] = body_high * np.exp(width / 2)
    raw.at[r, "low"] = body_low * np.exp(-width / 2)


def _apply_anomaly(raw: pd.DataFrame, kind: str, r: int) -> list[int]:
    """Modify ``raw`` in place at row r; return the rows touched."""
    if kind in GAP_LENGTHS:
        rows = list(range(r, r + GAP_LENGTHS[kind]))
        raw.loc[rows, IV_FIELDS] = np.nan
        return rows
    high, low, close = raw.at[r, "high"], raw.at[r, "low"], raw.at[r, "close"]
    if kind == "ohlc_missing":
        raw.loc[r, PRICE_FIELDS] = np.nan
    elif kind == "high_eq_low":
        raw.loc[r, PRICE_FIELDS] = close
    elif kind == "open_missing":
        raw.at[r, "open"] = np.nan
    elif kind == "open_outside_range":
        raw.at[r, "open"] = high * (high / low) ** 1.5  # |ln(C/O)| > 1.14 ln(H/L): GK < 0
    elif kind == "iv_too_low":
        raw.at[r, "iv1m"] = 1.18
    elif kind == "iv_too_high":
        raw.at[r, "iv1m"] = 350.0
    elif kind == "iv_spike":
        raw.at[r, "iv1m"] = 3.0 * raw.loc[r - 10:r - 1, "iv1m"].median()  # same asset: pos >= 30
    elif kind == "iv_jump_turbulent":
        raw.at[r, "iv1m"] = 3.0 * raw.loc[r - 10:r - 1, "iv1m"].median()
        _widen_range(raw, r)
    elif kind == "skew_zero":
        raw.loc[r, ["iv90", "iv110"]] = raw.at[r, "iv1m"]
    else:
        raise ValueError(f"unknown anomaly kind {kind!r}")
    return [r]
