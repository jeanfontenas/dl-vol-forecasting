"""Evaluation metrics 1 to 5 (metric 6, the strategy's Sharpe ratio, is in strategy.py).

1 MSE in log, 2 QLIKE, 3 MAE on the annualised vol, 4 out-of-sample R2 against
HAR-IV, 5 Diebold-Mariano test against HAR-IV.

Every forecast is on the ln RV scale. Each model gives two forecasts:
- ``med``:  an estimate of E[ln RV]  (median scale) -> MSE in log, MAE on vol;
- ``mean``: an estimate of ln E[RV]  (mean scale)   -> QLIKE, strategy.
If ln RV is normal with variance s2, ln E[RV] = E[ln RV] + s2 / 2 (Jensen).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from volforecast.config import Config

TRADING_DAYS = 252
SCALE_OF_LOSS = {"mse_log": "median", "mse_var": "mean", "qlike": "mean"}  # training loss -> scale of y_hat
DM_LOSSES = ("mse_log", "qlike")


@dataclass(frozen=True)
class Forecast:
    """One model's forecasts on both scales, for a given list of examples."""

    name: str
    med: np.ndarray   # estimate of E[ln RV]
    mean: np.ndarray  # estimate of ln E[RV]
    sigma2: float     # residual variance on the validation split (NaN for raw IV)


# ------------------------------------------------------------ two scales


def residual_variance(y: np.ndarray, yhat: np.ndarray) -> float:
    """Centred variance of y - y_hat: unchanged by a constant shift of y_hat."""
    return float(np.var(y - yhat))


def two_scales(yhat: np.ndarray, scale: str, sigma2: float) -> tuple[np.ndarray, np.ndarray]:
    """(yhat_med, yhat_mean) from a forecast on the `scale` it was trained for.

    "median": mse_log models and HAR; "mean": qlike and mse_var models;
    "raw": raw IV, used as is on both scales.
    """
    if scale == "median":
        return yhat, yhat + sigma2 / 2
    if scale == "mean":
        return yhat - sigma2 / 2, yhat
    if scale == "raw":
        return yhat, yhat
    raise ValueError(f"unknown scale {scale!r}")


def make_forecast(name: str, yhat: np.ndarray, scale: str, sigma2: float) -> Forecast:
    """Bundle a model's forecast with its two scales."""
    med, mean = two_scales(np.asarray(yhat, dtype=float), scale, sigma2)
    return Forecast(name, med, mean, sigma2)


# ------------------------------------------------------------ losses and metrics 1-4


def se_log(y: np.ndarray, yhat_med: np.ndarray) -> np.ndarray:
    """Squared error in log, observation by observation."""
    return (y - yhat_med) ** 2


def qlike_terms(y: np.ndarray, yhat_mean: np.ndarray) -> np.ndarray:
    """RV/h - ln(RV/h) - 1 with h = exp(yhat_mean), written e^(y-yhat) - (y-yhat) - 1. Not clipped."""
    e = y - yhat_mean
    return np.exp(e) - e - 1


def loss_terms(loss: str, y: np.ndarray, f: Forecast) -> np.ndarray:
    """Per-observation loss on the scale the loss requires (median for mse_log, mean for qlike)."""
    if loss == "mse_log":
        return se_log(y, f.med)
    if loss == "qlike":
        return qlike_terms(y, f.mean)
    raise ValueError(f"unknown loss {loss!r}")


def annualized_vol(log_var: np.ndarray, horizon: int = 21) -> np.ndarray:
    """Annualised volatility in vol points from ln of a variance over `horizon` days."""
    return 100 * np.sqrt(np.exp(log_var) * TRADING_DAYS / horizon)


def mae_vol(y: np.ndarray, yhat_med: np.ndarray, horizon: int = 21) -> float:
    """Metric 3: mean absolute error on annualised vol, in vol points (median scale)."""
    return float(np.mean(np.abs(annualized_vol(y, horizon) - annualized_vol(yhat_med, horizon))))


def oos_r2(loss_model: np.ndarray, loss_ref: np.ndarray) -> float:
    """Metric 4: 1 - sum(loss of the model) / sum(loss of the reference)."""
    return float(1 - np.sum(loss_model) / np.sum(loss_ref))


def point_metrics(y: np.ndarray, f: Forecast, horizon: int = 21) -> dict[str, float]:
    """Metrics 1 to 3 of one model."""
    return {
        "n": len(y),
        "mse_log": float(np.mean(se_log(y, f.med))),
        "qlike": float(np.mean(qlike_terms(y, f.mean))),
        "mae_vol": mae_vol(y, f.med, horizon),
    }


def r2_vs_reference(y: np.ndarray, f: Forecast, ref: Forecast) -> dict[str, float]:
    """Metric 4 for the MSE in log and for QLIKE."""
    return {f"r2_oos_{loss}": oos_r2(loss_terms(loss, y, f), loss_terms(loss, y, ref))
            for loss in DM_LOSSES}


# ------------------------------------------------------------ metric 5: Diebold-Mariano


def newey_west_variance(d: np.ndarray, lags: int) -> float:
    """Long-run variance of d, Bartlett kernel: g0 + 2 sum_k (1 - k/(lags+1)) g_k.

    g_k is the autocovariance at lag k, divided by T. The variance of the
    mean of d is this long-run variance divided by T.
    """
    u = np.asarray(d, dtype=float) - np.mean(d)
    n = len(u)
    lrv = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(lrv)


def dm_test(d: np.ndarray, lags: int) -> tuple[float, float]:
    """Diebold-Mariano test on d = loss(reference) - loss(model).

    Returns the statistic mean(d) / sqrt(lrv / T) and its two-sided p-value
    (normal law). A positive statistic means the model beats the reference.
    """
    d = np.asarray(d, dtype=float)
    lrv = newey_west_variance(d, lags)
    if not lrv > 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(lrv / len(d))
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def holm(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    """Holm step-down correction: reject the i-th smallest p-value while p <= alpha / (m - i)."""
    p = np.asarray(pvalues, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for i, j in enumerate(np.argsort(p)):
        if p[j] > alpha / (len(p) - i):
            break  # once one test is not rejected, no larger p-value is
        reject[j] = True
    return reject


def dm_by_asset(frame: pd.DataFrame, lags: int, min_obs: int, alpha: float) -> dict[str, int]:
    """Per-asset DM tests (assets with >= min_obs observations), Holm across assets.

    `frame` has columns ticker, date, d. Returns the counts of assets where the
    model is significantly better, the reference is, or neither is.
    """
    results = [dm_test(g.sort_values("date")["d"].to_numpy(), lags)
               for _, g in frame.groupby("ticker") if len(g) >= min_obs]
    stat = np.array([r[0] for r in results])
    reject = holm(np.array([r[1] for r in results]), alpha)
    return {
        "assets_tested": len(results),
        "model_better": int((reject & (stat > 0)).sum()),
        "reference_better": int((reject & (stat < 0)).sum()),
        "no_difference": int((~reject).sum()),
    }


def dm_global(frame: pd.DataFrame, lags: int) -> tuple[float, float]:
    """Global DM test: d averaged over the assets present each date, then dm_test."""
    d = frame.groupby("date")["d"].mean().sort_index()
    return dm_test(d.to_numpy(), lags)


def dm_vs_reference(meta: pd.DataFrame, y: np.ndarray, f: Forecast, ref: Forecast,
                    evaluation: Config) -> pd.DataFrame:
    """Metric 5: global and per-asset DM tests, both losses, main and robustness lags.

    `meta` holds the ticker and date of each example, aligned with y and the forecasts.
    """
    rows = []
    for loss in DM_LOSSES:
        d = loss_terms(loss, y, ref) - loss_terms(loss, y, f)
        frame = pd.DataFrame({"ticker": meta["ticker"].to_numpy(), "date": meta["date"].to_numpy(), "d": d})
        for lags in [evaluation["dm_lags"], *evaluation["dm_lags_robustness"]]:
            stat, p = dm_global(frame, lags)
            counts = dm_by_asset(frame, lags, evaluation["dm_min_obs"], evaluation["alpha"])
            rows.append({"model": f.name, "reference": ref.name, "loss": loss, "lags": lags,
                         "global_stat": stat, "global_p": p, **counts})
    return pd.DataFrame(rows)
