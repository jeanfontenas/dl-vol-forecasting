"""Training loop, early stopping, run_id, runs.csv.

One run = one configuration trained with one seed: one network ("pooled")
or one network per asset ("per_asset", all in a single run). A run is identified by
its run_id (a hash of all that can change it) and leaves three traces: one line of runs.csv,
its weights in models/<run_id>.pt and its learning curves in results/curves/.
Only the train and validation splits are read here: no test metric before
the FREEZE commit.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from volforecast.config import Config, RunSpec
from volforecast.dataset import PanelDataset, from_z, make_loader, make_windows
from volforecast.losses import LossFn, get_loss, loss_constants
from volforecast.metrics import (
    SCALE_OF_LOSS,
    make_forecast,
    point_metrics,
    residual_variance,
    se_log,
    two_scales,
)
from volforecast.models import build_model, count_parameters
from volforecast.utils import set_seed, stable_hash

FIT_SPLITS = ("train", "val")
PREDICT_BATCH = 8192
RUNS_FILE = "runs.csv"
RUN_ID_SECTIONS = ("model", "train", "dates", "horizon")  # the config sections that change a run
MODEL_COLUMNS = ["arch", "info", "loss", "scheme", "window", "dropout", "weight_decay"]
RUNS_COLUMNS = [
    "run_id", "hp", "value", "seed", *MODEL_COLUMNS, "n_params", "best_epoch", "epochs_run",
    "seconds", "train_mse_log", "val_mse_log", "val_qlike", "val_mae_vol", "sigma2_val",
    "status", "error", "git_commit", "data_hash", "timestamp",
]  # no test column, ever
TEXT_COLUMNS = {c: str for c in ("run_id", "hp", "value", "status", "error", "git_commit", "data_hash")}

Curve = list[dict[str, float]]


class DivergenceError(RuntimeError):
    """A loss is not finite: the run is marked failed and no model is returned.

    A custom exception is a class that inherits from a Python exception; it
    can carry extra information, here the learning curves up to the failure.
    """

    def __init__(self, message: str, curves: dict[str, Curve]) -> None:
        super().__init__(message)
        self.curves = curves


@dataclass
class FitResult:
    """One trained network: the weights of its best epoch and its learning curve."""

    state: dict[str, torch.Tensor]
    best_epoch: int
    curve: Curve


@dataclass
class TrainedRun:
    """The networks of one run and their forecasts of the train and validation splits."""

    weights: dict[str, dict[str, torch.Tensor]]  # network name ("pooled" or a ticker) -> weights
    curves: dict[str, Curve]
    best_epochs: list[int]
    preds: dict[str, np.ndarray]  # "train" / "val" -> y_hat, aligned with ds.splits


@dataclass(frozen=True)
class RunContext:
    """What every run of a sweep shares: the data, the fingerprints, where to write."""

    ds: PanelDataset
    data_hash: str
    code_hash: str
    git_commit: str
    results: Path
    models: Path


# ------------------------------------------------------------ one network


def _windows(ds: PanelDataset, rows: np.ndarray | torch.Tensor, model_cfg: Config) -> torch.Tensor:
    return make_windows(ds, rows, model_cfg["window"], model_cfg["info"])


def train_epoch(model: nn.Module, ds: PanelDataset, loader: DataLoader,
                optimizer: torch.optim.Optimizer, loss_fn: LossFn, cfg: Config) -> float:
    """One pass over the train examples; mean loss, or NaN as soon as a mini-batch diverges."""
    model.train()  # dropout on
    total, count = 0.0, 0
    for rows, y, mu, sigma in loader:
        loss = loss_fn(mu + sigma * model(_windows(ds, rows, cfg["model"])), y)  # on y_hat
        if not torch.isfinite(loss):
            return float("nan")
        optimizer.zero_grad()  # PyTorch adds gradients up: reset them before each step
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        optimizer.step()
        total += loss.item() * len(rows)
        count += len(rows)
    return total / count


def predict(model: nn.Module, ds: PanelDataset, rows: np.ndarray, model_cfg: Config) -> np.ndarray:
    """y_hat = mu_a + sigma_a * z_hat for the given rows, by batches, dropout off."""
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    parts = []
    with torch.no_grad():  # a context manager: no gradient bookkeeping inside this block
        for start in range(0, len(rows), PREDICT_BATCH):
            parts.append(model(_windows(ds, rows[start:start + PREDICT_BATCH], model_cfg)))
    zhat = torch.cat(parts).double().numpy() if parts else np.empty(0)
    return from_z(ds, rows, zhat)


def evaluate_loss(model: nn.Module, ds: PanelDataset, rows: np.ndarray,
                  loss_fn: LossFn, model_cfg: Config) -> float:
    """The training loss on other examples (the validation split), dropout off."""
    yhat = torch.from_numpy(predict(model, ds, rows, model_cfg))
    y = torch.from_numpy(ds.meta["y"].to_numpy()[rows])
    return float(loss_fn(yhat, y))


def fit(model: nn.Module, ds: PanelDataset, cfg: Config, seed: int,
        rows: dict[str, np.ndarray], name: str = "pooled") -> FitResult:
    """Adam, gradient clipping, early stopping on the validation loss.

    `rows` holds the train and validation row numbers of this network. The
    model ends with the weights of its best epoch. Raises DivergenceError on
    a non-finite loss: a diverged model is never returned.
    """
    if len(rows["val"]) == 0:
        raise ValueError(f"{name}: no validation example for early stopping")
    t = cfg["train"]
    loss_fn = get_loss(cfg["model"]["loss"], loss_constants(ds))
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=cfg["model"]["weight_decay"])
    loader = make_loader(ds, rows["train"], t["batch"], seed=seed)
    curve: Curve = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, t["max_epochs"] + 1):
        start = time.perf_counter()
        train_loss = train_epoch(model, ds, loader, optimizer, loss_fn, cfg)
        val_loss = (evaluate_loss(model, ds, rows["val"], loss_fn, cfg["model"])
                    if np.isfinite(train_loss) else float("nan"))
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                      "seconds": time.perf_counter() - start})
        if not np.isfinite(val_loss):
            where = "train" if not np.isfinite(train_loss) else "validation"
            raise DivergenceError(f"{name}: non-finite {where} loss at epoch {epoch}", {name: curve})
        if val_loss < best_loss:  # strict improvement
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())  # a copy: training keeps changing the weights
        elif epoch - best_epoch >= t["patience"]:
            break
    model.load_state_dict(best_state)
    return FitResult(best_state, best_epoch, curve)


# ------------------------------------------------------------ one run


def network_groups(ds: PanelDataset, scheme: str) -> dict[str, dict[str, np.ndarray]]:
    """Positions, inside each split, of the examples each network learns from.

    pooled: one network on every example; per_asset: one network per asset
    of the train split, all trained in the same run.
    """
    if scheme == "pooled":
        return {"pooled": {s: np.arange(len(ds.splits[s])) for s in FIT_SPLITS}}
    tickers = ds.meta["ticker"].to_numpy()
    names = np.unique(tickers[ds.splits["train"]])
    return {str(t): {s: np.flatnonzero(tickers[ds.splits[s]] == t) for s in FIT_SPLITS} for t in names}


def train_model(ds: PanelDataset, cfg: Config, seed: int) -> TrainedRun:
    """Train the networks of one run, then forecast the train and validation splits."""
    run = TrainedRun(weights={}, curves={}, best_epochs=[],
                     preds={s: np.full(len(ds.splits[s]), np.nan) for s in FIT_SPLITS})
    for name, positions in network_groups(ds, cfg["model"]["scheme"]).items():
        rows = {s: ds.splits[s][positions[s]] for s in FIT_SPLITS}
        set_seed(seed)  # before each network: the same start whatever the order of the assets
        model = build_model(cfg["model"])
        result = fit(model, ds, cfg, seed, rows, name)
        for s in FIT_SPLITS:
            run.preds[s][positions[s]] = predict(model, ds, rows[s], cfg["model"])
        run.weights[name], run.curves[name] = result.state, result.curve
        run.best_epochs.append(result.best_epoch)
    if any(np.isnan(p).any() for p in run.preds.values()):
        raise RuntimeError("some train or validation examples have no forecast")
    return run


def score_run(ds: PanelDataset, model_cfg: Config, preds: dict[str, np.ndarray],
              horizon: int) -> dict[str, float]:
    """Train and validation columns of runs.csv, each on the scale its metric needs (median or mean)."""
    y = {s: ds.meta["y"].to_numpy()[ds.splits[s]] for s in FIT_SPLITS}
    sigma2 = residual_variance(y["val"], preds["val"])
    scale = SCALE_OF_LOSS[model_cfg["loss"]]
    val = point_metrics(y["val"], make_forecast("run", preds["val"], scale, sigma2), horizon)
    train_med, _ = two_scales(preds["train"], scale, sigma2)
    return {"train_mse_log": float(np.mean(se_log(y["train"], train_med))),
            "val_mse_log": val["mse_log"], "val_qlike": val["qlike"],
            "val_mae_vol": val["mae_vol"], "sigma2_val": sigma2}


# ------------------------------------------------------------ run_id, files, runs.csv


def make_run_id(cfg: Config, seed: int, data_hash: str, code_hash: str, w_max: int) -> str:
    """Hash of everything that can change a run, and only of that."""
    sections = {name: cfg[name] for name in RUN_ID_SECTIONS}
    sections["train"] = {k: v for k, v in cfg["train"].items() if k != "seeds"}
    return stable_hash({"config": sections, "seed": seed, "data": data_hash, "code": code_hash,
                        "w_max": w_max, "torch": torch.__version__})


def read_runs(path: Path) -> pd.DataFrame:
    """runs.csv as a table (empty if absent); refuses a file with other columns."""
    if not path.exists():
        return pd.DataFrame(columns=RUNS_COLUMNS)
    runs = pd.read_csv(path, dtype=TEXT_COLUMNS)
    if list(runs.columns) != RUNS_COLUMNS:
        raise ValueError(f"{path}: columns differ from RUNS_COLUMNS")
    return runs


def append_run(row: dict[str, Any], path: Path) -> None:
    """Add one line to runs.csv; the header is written with the first line."""
    unknown = set(row) - set(RUNS_COLUMNS)
    if unknown:
        raise ValueError(f"not a runs.csv column: {sorted(unknown)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    line = pd.DataFrame([row], columns=RUNS_COLUMNS)
    line.to_csv(path, mode="a", header=not path.exists(), index=False)


def save_curves(results: Path, run_id: str, curves: dict[str, Curve]) -> None:
    """results/curves/<run_id>.json: per network, per epoch, the losses and seconds."""
    folder = results / "curves"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{run_id}.json", "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "curves": curves}, f, indent=1)


def save_weights(models: Path, run_id: str, cfg: Config, seed: int, run: TrainedRun) -> None:
    """models/<run_id>.pt: the weights of every network, with the configuration that built them."""
    models.mkdir(parents=True, exist_ok=True)
    torch.save({"run_id": run_id, "seed": seed, "config": json.dumps(cfg, default=str),
                "weights": run.weights}, models / f"{run_id}.pt")


def predict_saved(ds: PanelDataset, path: Path, split: str) -> np.ndarray:
    """Forecasts of a saved run on one split, without retraining."""
    saved = torch.load(path, weights_only=True)  # weights_only: never runs code stored in the file
    model_cfg = json.loads(saved["config"])["model"]
    tickers = ds.meta["ticker"].to_numpy()[ds.splits[split]]
    preds = np.full(len(tickers), np.nan)
    for name, state in saved["weights"].items():
        positions = np.arange(len(tickers)) if name == "pooled" else np.flatnonzero(tickers == name)
        model = build_model(model_cfg)
        model.load_state_dict(state)
        preds[positions] = predict(model, ds, ds.splits[split][positions], model_cfg)
    return preds


# ------------------------------------------------------------ one logged run


def _known_columns(ctx: RunContext, spec: RunSpec, seed: int, run_id: str) -> dict[str, Any]:
    """Columns known before training: identity, configuration, size, fingerprints."""
    m = spec.config["model"]
    n_networks = len(network_groups(ctx.ds, m["scheme"]))
    return {"run_id": run_id, "hp": spec.hp, "value": spec.value, "seed": seed,
            **{k: m[k] for k in MODEL_COLUMNS},
            "n_params": count_parameters(build_model(m)) * n_networks,
            "git_commit": ctx.git_commit, "data_hash": ctx.data_hash}


def _epochs(run: TrainedRun) -> dict[str, float]:
    """best_epoch and epochs_run: the median over the networks of the run (several in per_asset)."""
    return {"best_epoch": float(np.median(run.best_epochs)),
            "epochs_run": float(np.median([len(c) for c in run.curves.values()]))}


def run_one(ctx: RunContext, spec: RunSpec, seed: int) -> tuple[str, dict[str, Any] | None]:
    """Train, score and log one (configuration, seed).

    Returns its run_id and its runs.csv line, or None if the run_id is
    already in runs.csv, ok or failed: resuming skips it (training is deterministic on the CPU).
    """
    cfg = spec.config
    run_id = make_run_id(cfg, seed, ctx.data_hash, ctx.code_hash, ctx.ds.w_max)
    runs_path = ctx.results / RUNS_FILE
    if run_id in set(read_runs(runs_path)["run_id"]):
        return run_id, None
    start = time.perf_counter()
    row = _known_columns(ctx, spec, seed, run_id)
    try:
        run = train_model(ctx.ds, cfg, seed)
    except DivergenceError as err:
        row.update(status="failed", error=str(err))
        save_curves(ctx.results, run_id, err.curves)
    else:
        row.update(status="ok", error="", **_epochs(run),
                   **score_run(ctx.ds, cfg["model"], run.preds, cfg["horizon"]))
        save_weights(ctx.models, run_id, cfg, seed, run)
        save_curves(ctx.results, run_id, run.curves)
    row.update(seconds=time.perf_counter() - start,
               timestamp=dt.datetime.now().isoformat(timespec="seconds"))
    append_run(row, runs_path)
    return run_id, row
