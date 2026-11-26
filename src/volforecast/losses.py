"""Training losses on the ln RV scale: mse_log, mse_var and qlike.

Every loss takes the forecast y_hat = mu_a + sigma_a * z_hat and the target y,
both on the ln RV scale, and returns the mean over the examples.
- mse_log: (y_hat - y)^2, minimised by E[ln RV]  -> median scale;
- mse_var: ((e^y_hat - e^y) / s)^2, minimised by ln E[RV] -> mean scale;
- qlike:   e^(y - y_hat) - (y - y_hat) - 1, minimised by ln E[RV] -> mean scale.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from volforecast.dataset import PanelDataset

QLIKE_CLIP = 15.0  # bound on y - y_hat inside the qlike training loss
Y_MAX_MARGIN = 1.0  # mse_var: y_hat is capped at max(y on train) + 1

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LossConstants:
    """Constants of mse_var, common to all assets (a scale per asset would reweight them)."""

    s: float      # std of RV = e^y on the train split (after stride)
    y_max: float  # cap on y_hat: max of y on the train split + 1


def loss_constants(ds: PanelDataset) -> LossConstants:
    """s and y_max from the train split only."""
    y = ds.meta["y"].to_numpy()[ds.splits["train"]]
    return LossConstants(s=float(np.std(np.exp(y), ddof=1)), y_max=float(y.max() + Y_MAX_MARGIN))


def mse_log(yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean of (y_hat - y)^2."""
    return ((yhat - y) ** 2).mean()


def mse_var(yhat: torch.Tensor, y: torch.Tensor, s: float, y_max: float) -> torch.Tensor:
    """Mean of ((e^y_hat - e^y) / s)^2; y_hat capped at y_max so that e^y_hat cannot explode.

    The cap is a fuse (611 times the median RV on the real data): beyond it,
    the gradient is zero.
    """
    return (((torch.exp(yhat.clamp(max=y_max)) - torch.exp(y)) / s) ** 2).mean()


def qlike(yhat: torch.Tensor, y: torch.Tensor, clip: float = QLIKE_CLIP) -> torch.Tensor:
    """Mean of e^e - e - 1 with e = y - y_hat clipped to [-clip, clip].

    It is RV/h - ln(RV/h) - 1 with h = e^y_hat: >= 0, and 0 only when y_hat = y.
    """
    e = (y - yhat).clamp(-clip, clip)
    return (torch.exp(e) - e - 1).mean()


def get_loss(name: str, constants: LossConstants) -> LossFn:
    """The loss function `name`, with its constants already filled in.

    functools.partial(f, s=...) returns a new function: f with some
    arguments fixed, so every loss is called the same way, loss(y_hat, y).
    """
    if name == "mse_log":
        return mse_log
    if name == "qlike":
        return qlike
    if name == "mse_var":
        return functools.partial(mse_var, s=constants.s, y_max=constants.y_max)
    raise ValueError(f"unknown loss {name!r}")
