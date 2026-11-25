"""Training losses on the ln RV scale (CLAUDE.md sections 6 and 10, decision C3)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from volforecast.dataset import PanelDataset
from volforecast.losses import (
    QLIKE_CLIP,
    LossConstants,
    get_loss,
    loss_constants,
    mse_log,
    mse_var,
    qlike,
)
from volforecast.metrics import qlike_terms, se_log


def _t(x: np.ndarray | list[float]) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=float))


def _log_rv(n: int = 5000, seed: int = 0) -> np.ndarray:
    """ln RV drawn from N(-5, 0.6^2): RV is log-normal."""
    return np.random.default_rng(seed).normal(-5.0, 0.6, n)


def test_qlike_is_nonnegative_and_zero_only_when_y_hat_equals_y() -> None:
    y = _log_rv(200)
    yhat = y + np.random.default_rng(1).normal(0.0, 2.0, len(y))
    terms = [float(qlike(_t([a]), _t([b]))) for a, b in zip(yhat, y)]  # one example at a time
    assert min(terms) > 0
    for e in (-1e-3, 1e-3, 0.5, -3.0):
        assert float(qlike(_t(y + e), _t(y))) > 0
    assert float(qlike(_t(y), _t(y))) == 0.0


@pytest.mark.parametrize(("loss", "best"), [
    ("qlike", lambda y: np.log(np.mean(np.exp(y)))),    # ln E[RV]: mean scale
    ("mse_var", lambda y: np.log(np.mean(np.exp(y)))),  # ln E[RV]: mean scale
    ("mse_log", np.mean),                               # E[ln RV]: median scale
])
def test_best_constant_forecast(loss: str, best) -> None:
    """The constant c minimising the mean loss, found numerically (section 10)."""
    y = _log_rv()
    fn = get_loss(loss, LossConstants(s=float(np.std(np.exp(y))), y_max=float(y.max() + 1)))
    found = minimize_scalar(lambda c: float(fn(_t(np.full_like(y, c)), _t(y))),
                            bounds=(-8.0, -2.0), method="bounded", options={"xatol": 1e-9})
    assert found.x == pytest.approx(best(y), abs=1e-4)


def test_the_two_scales_differ_by_half_the_variance() -> None:
    """Jensen: ln E[RV] - E[ln RV] = sigma^2 / 2 for log-normal RV (here 0.6^2 / 2 = 0.18)."""
    y = _log_rv(200_000)
    assert np.log(np.mean(np.exp(y))) - np.mean(y) == pytest.approx(0.18, abs=0.01)


def test_losses_match_the_metrics() -> None:
    y = _log_rv(300)
    yhat = y + np.random.default_rng(2).normal(0.2, 0.5, len(y))
    assert float(mse_log(_t(yhat), _t(y))) == pytest.approx(np.mean(se_log(y, yhat)))
    assert float(qlike(_t(yhat), _t(y))) == pytest.approx(np.mean(qlike_terms(y, yhat)))  # |y - y_hat| < 15


def test_mse_var_is_the_squared_variance_error_over_s() -> None:
    y, yhat = np.array([-5.0, -4.0]), np.array([-4.5, -4.2])
    expected = np.mean(((np.exp(yhat) - np.exp(y)) / 0.01) ** 2)
    assert float(mse_var(_t(yhat), _t(y), s=0.01, y_max=0.0)) == pytest.approx(expected)


def test_bounds_keep_the_losses_finite() -> None:
    """qlike clips y - y_hat to +-15; mse_var caps y_hat at y_max. Beyond, no gradient."""
    yhat = torch.tensor([-100.0, 1000.0], dtype=torch.float64, requires_grad=True)
    y = _t([0.0, 0.0])
    q = qlike(yhat[:1], y[:1])
    assert q.item() == pytest.approx(np.exp(QLIKE_CLIP) - QLIKE_CLIP - 1)
    v = mse_var(yhat[1:], y[1:], s=1.0, y_max=2.0)
    assert v.item() == pytest.approx((np.exp(2.0) - 1.0) ** 2)
    (q + v).backward()
    assert torch.equal(yhat.grad, torch.zeros(2, dtype=torch.float64))


def test_loss_constants_come_from_the_train_split_only(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    y = ds.meta["y"].to_numpy()[ds.splits["train"]]
    constants = loss_constants(ds)
    assert constants.s == pytest.approx(np.std(np.exp(y), ddof=1))
    assert constants.y_max == pytest.approx(y.max() + 1)
    meta = ds.meta.copy()
    outside = np.r_[ds.splits["val"], ds.splits["test"]]
    meta.loc[outside, "y"] = 0.0  # huge RV outside the train split
    assert loss_constants(dataclasses.replace(ds, meta=meta)) == constants


def test_unknown_loss_is_refused() -> None:
    with pytest.raises(ValueError):
        get_loss("mae", LossConstants(s=1.0, y_max=0.0))
