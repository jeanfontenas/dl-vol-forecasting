"""Features, target and HAR regressors (CLAUDE.md section 3).

Every computation runs asset by asset, on rows sorted by date: a value of
one asset never depends on another asset's rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
GK_COEF = 2 * np.log(2) - 1  # Garman-Klass weight of the open-to-close term

FEATURE_COLUMNS = ["lgk", "ret", "liv1", "liv3", "skew"]
HAR_COLUMNS = ["har_d", "har_w", "har_m"]
INFO_SETS = {
    "prices": ["lgk", "ret"],
    "prices_iv1m": ["lgk", "ret", "liv1"],
    "full": FEATURE_COLUMNS,
}


def garman_klass(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Daily Garman-Klass variance: 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2."""
    return 0.5 * np.log(high / low) ** 2 - GK_COEF * np.log(close / open_) ** 2


def iv_to_log_variance(iv: pd.Series, horizon: int) -> pd.Series:
    """Annualised IV in vol points -> log implied variance over `horizon` days."""
    return np.log((iv / 100) ** 2 * horizon / TRADING_DAYS)


def future_log_rv(ret: pd.Series, horizon: int) -> pd.Series:
    """y_t = ln(r_{t+1}^2 + ... + r_{t+horizon}^2), for the rows of ONE asset.

    rolling(horizon) at row t+horizon sums rows t+1..t+horizon; shift(-horizon)
    moves that sum back to row t. The last `horizon` rows have no target.
    """
    total = (ret**2).rolling(horizon).sum().shift(-horizon)
    return np.log(total.where(total > 0))


def har_regressors(v: pd.Series) -> pd.DataFrame:
    """HAR regressors from the daily variance v of ONE asset: day, week, month."""
    return pd.DataFrame({
        "har_d": np.log(v),
        "har_w": np.log(v.rolling(5).mean()),   # v_{t-4..t}
        "har_m": np.log(v.rolling(22).mean()),  # v_{t-21..t}
    })


def _asset_features(g: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """All features of one asset; `g` holds its cleaned rows, sorted by date."""
    if not g["date"].is_monotonic_increasing:
        raise ValueError(f"{g['ticker'].iat[0]}: rows are not sorted by date")
    v = garman_klass(g["open"], g["high"], g["low"], g["close"])
    out = pd.DataFrame(index=g.index)
    out["ret"] = np.log(g["close"]).diff()
    out["lgk"] = np.log(v)
    out["liv1"] = iv_to_log_variance(g["iv1m"], horizon)
    out["liv3"] = iv_to_log_variance(g["iv3m"], horizon)
    out["skew"] = g["iv90"] - g["iv110"]  # in vol points
    out["y"] = future_log_rv(out["ret"], horizon)
    out["target_end"] = g["date"].shift(-horizon)  # last day covered by y_t
    out[HAR_COLUMNS] = har_regressors(v)
    return out


def add_features(panel: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Append features, target and HAR regressors to the cleaned panel."""
    parts = [_asset_features(g, horizon) for _, g in panel.groupby("ticker", sort=False)]
    return panel.join(pd.concat(parts))
