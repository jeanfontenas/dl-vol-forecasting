"""HAR baselines, and HAR-IV by OLS = a linear layer trained by gradient descent.

CLAUDE.md sections 5.1, 7 (step 2) and 10, decision B2. For each synthetic
asset, an nn.Linear(4, 1) trained by full-batch gradient descent on the MSE
recovers the OLS coefficients of HAR-IV within 1e-3. Inputs are standardised
(raw, X'X is so badly conditioned that ~10^5 steps would be needed), the
layer outputs z_hat, the loss is losses.mse_log on y_hat = mu_a + sigma_a z_hat
(as in train.py), and the learned weights are converted back to original units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import torch

from volforecast.baselines import (
    HAR_IV_COLUMNS,
    HAR_RV_COLUMNS,
    baseline_forecasts,
    fit_baselines,
    fit_har,
    predict_har,
    validation_sigma2,
)
from volforecast.dataset import PanelDataset
from volforecast.losses import mse_log

N_STEPS = 2000  # full-batch gradient steps (measured: 1e-6 after 1000, 4e-12 after 2000)
LR = 0.1        # stable: below 2 / (largest curvature of the standardised MSE on z, about 8)


@pytest.fixture(scope="module")
def har_iv_coefs(synthetic_dataset: PanelDataset) -> pd.DataFrame:
    ds = synthetic_dataset
    return fit_har(ds.meta, ds.splits["train"], HAR_IV_COLUMNS)


def _gradient_descent_fit(x: torch.Tensor, y: torch.Tensor, mu: float, sigma: float,
                          seed: int = 0) -> tuple[np.ndarray, float]:
    """Train Linear(4, 1) on all examples at every step (no mini-batch noise), in float64.

    mse_log on y_hat = mu + sigma z_hat equals sigma^2 times the MSE on z, so
    its gradient is sigma^2 times larger: a step LR / sigma^2 follows exactly
    the path of plain gradient descent on z.
    """
    torch.manual_seed(seed)
    layer = torch.nn.Linear(x.shape[1], 1).double()
    optimizer = torch.optim.SGD(layer.parameters(), lr=LR / sigma**2)  # plain gradient descent
    for _ in range(N_STEPS):
        optimizer.zero_grad()
        loss = mse_log(mu + sigma * layer(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
    return layer.weight.detach().numpy()[0], float(layer.bias.detach())


def _to_original_units(w: np.ndarray, b: float, m: np.ndarray, s: np.ndarray,
                       mu: float, sigma: float) -> np.ndarray:
    """z = b + w (x - m) / s and y = mu + sigma z  =>  beta = sigma w / s, b0 = mu + sigma b - beta m."""
    beta = sigma * w / s
    return np.r_[mu + sigma * b - beta @ m, beta]


def test_fit_har_matches_statsmodels_ols(synthetic_dataset: PanelDataset,
                                         har_iv_coefs: pd.DataFrame) -> None:
    train = synthetic_dataset.meta.iloc[synthetic_dataset.splits["train"]]
    for ticker, g in train.groupby("ticker"):
        params = sm.OLS(g["y"], sm.add_constant(g[HAR_IV_COLUMNS])).fit().params
        assert np.allclose(har_iv_coefs.loc[ticker].to_numpy(), params.to_numpy(), atol=1e-8)


def test_linear_layer_recovers_har_iv_asset_by_asset(synthetic_dataset: PanelDataset,
                                                     har_iv_coefs: pd.DataFrame) -> None:
    ds = synthetic_dataset
    train = ds.splits["train"]
    tickers = ds.meta["ticker"].to_numpy()[train]
    assert len(np.unique(tickers)) == 5  # the kept synthetic assets
    for ticker in np.unique(tickers):
        rows = train[tickers == ticker]
        x = ds.meta.loc[rows, HAR_IV_COLUMNS].to_numpy()  # meta's index is the row number
        m, s = x.mean(axis=0), x.std(axis=0)
        y = torch.tensor(ds.meta.loc[rows, "y"].to_numpy(), dtype=torch.float64)  # a copy
        mu, sigma = ds.target_stats.loc[ticker, ["mu", "sigma"]]
        w, b = _gradient_descent_fit(torch.from_numpy((x - m) / s), y, float(mu), float(sigma))
        coefs = _to_original_units(w, b, m, s, mu, sigma)
        assert np.allclose(coefs, har_iv_coefs.loc[ticker].to_numpy(), atol=1e-3), ticker


def test_predict_har_uses_the_coefficients_of_each_asset(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    coefs = fit_har(ds.meta, ds.splits["train"], HAR_RV_COLUMNS)
    rows = ds.splits["val"]
    yhat = predict_har(ds.meta, rows, coefs, HAR_RV_COLUMNS)
    for i in (0, len(rows) // 2, len(rows) - 1):
        r = ds.meta.iloc[rows[i]]
        b = coefs.loc[r["ticker"]]
        assert yhat[i] == pytest.approx(b["const"] + sum(b[c] * r[c] for c in HAR_RV_COLUMNS))


def test_baseline_scales_and_validation_sigma2(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    coefs = fit_baselines(ds.meta, ds.splits["train"])
    rows = ds.splits["val"]
    sigma2 = validation_sigma2(ds.meta, rows, coefs)
    f = baseline_forecasts(ds.meta, rows, coefs, sigma2)
    y = ds.meta["y"].to_numpy()[rows]
    assert sigma2["har_iv"] == pytest.approx(np.var(y - f["har_iv"].med))
    assert np.allclose(f["har_iv"].mean, f["har_iv"].med + sigma2["har_iv"] / 2)  # median scale + Jensen
    assert np.isnan(sigma2["raw_iv"])
    assert np.array_equal(f["raw_iv"].med, ds.meta["liv1"].to_numpy()[rows])
    assert np.array_equal(f["raw_iv"].mean, f["raw_iv"].med)  # raw IV: never adjusted


def test_an_asset_without_coefficients_is_refused(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    coefs = fit_har(ds.meta, ds.splits["train"], HAR_RV_COLUMNS).iloc[1:]
    with pytest.raises(ValueError):
        predict_har(ds.meta, ds.splits["val"], coefs, HAR_RV_COLUMNS)
