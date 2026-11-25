"""Baselines: HAR-RV and HAR-IV (OLS asset by asset on the train split), raw IV.

CLAUDE.md section 5.1. HAR forecasts estimate E[ln RV] (median scale); the
raw IV, ln of the 21-day implied variance, is used as is on both scales.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volforecast.features import HAR_COLUMNS
from volforecast.metrics import Forecast, make_forecast, residual_variance

HAR_RV_COLUMNS = list(HAR_COLUMNS)
HAR_IV_COLUMNS = [*HAR_COLUMNS, "liv1"]
HAR_MODELS = {"har_rv": HAR_RV_COLUMNS, "har_iv": HAR_IV_COLUMNS}
BASELINE_SCALES = {"har_rv": "median", "har_iv": "median", "raw_iv": "raw"}
REFERENCE = "har_iv"  # the main reference of the project


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares with an intercept: returns [b0, b1, ..., bk]."""
    if len(y) <= x.shape[1] + 1:
        raise ValueError(f"OLS needs more observations ({len(y)}) than coefficients")
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta


def fit_har(meta: pd.DataFrame, train_rows: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """One OLS per asset on its train examples: a row of coefficients per asset."""
    train = meta.iloc[train_rows]
    coefs = {ticker: ols(g[columns].to_numpy(), g["y"].to_numpy())
             for ticker, g in train.groupby("ticker")}
    table = pd.DataFrame.from_dict(coefs, orient="index", columns=["const", *columns])
    return table.rename_axis("ticker")


def predict_har(meta: pd.DataFrame, rows: np.ndarray, coefs: pd.DataFrame,
                columns: list[str]) -> np.ndarray:
    """b0 + sum_j b_j x_j, with the coefficients of each example's asset."""
    m = meta.iloc[rows]
    b = coefs.reindex(m["ticker"])  # one row of coefficients per example
    if b.isna().any().any():
        raise ValueError("some examples belong to an asset without HAR coefficients")
    return b["const"].to_numpy() + (m[columns].to_numpy() * b[columns].to_numpy()).sum(axis=1)


def raw_iv(meta: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Raw IV forecast: y_hat = liv1, no estimation at all."""
    return meta["liv1"].to_numpy()[rows]


def fit_baselines(meta: pd.DataFrame, train_rows: np.ndarray) -> dict[str, pd.DataFrame]:
    """Coefficients of HAR-RV and HAR-IV, asset by asset."""
    return {name: fit_har(meta, train_rows, cols) for name, cols in HAR_MODELS.items()}


def baseline_predictions(meta: pd.DataFrame, rows: np.ndarray,
                         coefs: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """y_hat of HAR-RV, HAR-IV and raw IV for the given examples."""
    preds = {name: predict_har(meta, rows, coefs[name], cols) for name, cols in HAR_MODELS.items()}
    preds["raw_iv"] = raw_iv(meta, rows)
    return preds


def validation_sigma2(meta: pd.DataFrame, val_rows: np.ndarray,
                      coefs: dict[str, pd.DataFrame]) -> dict[str, float]:
    """sigma2_val of each baseline: residual variance on the validation split.

    NaN for raw IV: it is never adjusted (section 8).
    """
    y = meta["y"].to_numpy()[val_rows]
    preds = baseline_predictions(meta, val_rows, coefs)
    return {name: residual_variance(y, yhat) if BASELINE_SCALES[name] != "raw" else float("nan")
            for name, yhat in preds.items()}


def baseline_forecasts(meta: pd.DataFrame, rows: np.ndarray, coefs: dict[str, pd.DataFrame],
                       sigma2: dict[str, float]) -> dict[str, Forecast]:
    """Forecasts on both scales; sigma2 always comes from the validation split."""
    preds = baseline_predictions(meta, rows, coefs)
    return {name: make_forecast(name, yhat, BASELINE_SCALES[name], sigma2[name])
            for name, yhat in preds.items()}
