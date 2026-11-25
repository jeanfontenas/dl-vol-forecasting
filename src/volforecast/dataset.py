"""Common sample, chronological split with purge, per-asset normalisation, windows, mini-batches.

CLAUDE.md section 4. The panel must be sorted by ticker then date, one row per
(asset, trading day). A "row number" is a position in that panel, and the
window of length L for row t is made of rows t-L+1..t.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, TensorDataset

from volforecast.config import Config
from volforecast.features import FEATURE_COLUMNS, HAR_COLUMNS, INFO_SETS

SPLITS = ("train", "val", "test")
META_COLUMNS = ["ticker", "date", "target_end", "y", "liv1", *HAR_COLUMNS]


@dataclass(frozen=True)
class PanelDataset:
    """Everything the baselines and the networks read; built once by build_dataset.

    A dataclass is a class that only groups named fields; ``frozen=True``
    forbids reassigning a field after creation.
    """

    meta: pd.DataFrame              # one row per panel row (META_COLUMNS), index 0..n-1
    x_all: torch.Tensor             # (n_rows, 5) features z-scored per asset; NaN kept
    splits: dict[str, np.ndarray]   # "train" / "val" / "test" -> row numbers (train after stride)
    feature_stats: pd.DataFrame     # per asset: columns ("mean" | "std", feature)
    target_stats: pd.DataFrame      # per asset: mu, sigma of y on the train split
    w_max: int                      # largest window of the grid (sets the common sample)


# ------------------------------------------------------------ common sample


def common_sample_mask(panel: pd.DataFrame, w_max: int) -> pd.Series:
    """True for (asset, t) usable by every configuration and every baseline.

    Rows t-w_max+1..t of the same asset complete for the 5 features, y known,
    HAR regressors known. The rolling count runs asset by asset, so a window
    never reaches into the previous asset.
    """
    complete = panel[FEATURE_COLUMNS].notna().all(axis=1).astype(int)
    n_complete = complete.groupby(panel["ticker"]).transform(lambda s: s.rolling(w_max).sum())
    window_ok = n_complete.eq(w_max)
    return window_ok & panel["y"].notna() & panel[HAR_COLUMNS].notna().all(axis=1)


def split_masks(panel: pd.DataFrame, valid: pd.Series, dates: Config) -> dict[str, pd.Series]:
    """Chronological hold-out; the conditions on target_end purge 21 days at each boundary."""
    d = {name: pd.Timestamp(value) for name, value in dates.items()}
    date, end = panel["date"], panel["target_end"]
    return {
        "train": valid & (end <= d["train_end"]),
        "val": valid & (date >= d["val_start"]) & (end <= d["val_end"]),
        "test": valid & (date >= d["test_start"]),
    }


def apply_train_stride(panel: pd.DataFrame, train: pd.Series, stride: int) -> pd.Series:
    """Keep train examples number 0, stride, 2*stride... of each asset (deterministic)."""
    if stride < 1:
        raise ValueError(f"train_stride must be >= 1, got {stride}")
    rank = train.astype(int).groupby(panel["ticker"]).cumsum() - 1  # rank among the asset's train examples
    return train & (rank % stride == 0)


# ------------------------------------------------------------ normalisation


def feature_stats(panel: pd.DataFrame, train_end: dt.date) -> pd.DataFrame:
    """Mean and std of each feature per asset, on the rows dated <= train_end."""
    rows = panel.loc[panel["date"] <= pd.Timestamp(train_end)]
    by_asset = rows.groupby("ticker")[FEATURE_COLUMNS]
    return pd.concat({"mean": by_asset.mean(), "std": by_asset.std()}, axis=1)


def target_stats(panel: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    """mu_a and sigma_a of the target y per asset, on the train split (after stride)."""
    y = panel.loc[train, "y"]
    by_asset = y.groupby(panel.loc[train, "ticker"])
    return pd.DataFrame({"mu": by_asset.mean(), "sigma": by_asset.std()})


def normalize_features(panel: pd.DataFrame, stats: pd.DataFrame) -> np.ndarray:
    """(n_rows, 5) float32 array of z-scored features; NaN stay NaN."""
    mean = stats["mean"].reindex(panel["ticker"]).to_numpy()
    std = stats["std"].reindex(panel["ticker"]).to_numpy()
    return ((panel[FEATURE_COLUMNS].to_numpy() - mean) / std).astype(np.float32)


def _check_stats(f_stats: pd.DataFrame, t_stats: pd.DataFrame, used: np.ndarray) -> None:
    """Every asset with examples needs finite statistics and strictly positive std."""
    f, t = f_stats.reindex(used), t_stats.reindex(used)
    bad_f = f.isna().any(axis=1) | f["std"].le(0).any(axis=1)
    bad_t = t.isna().any(axis=1) | t["sigma"].le(0)
    bad = sorted(set(f.index[bad_f]) | set(t.index[bad_t]))
    if bad:
        raise ValueError(f"missing or degenerate normalisation statistics for {bad}")


# ------------------------------------------------------------ building


def _check_sorted(panel: pd.DataFrame) -> pd.DataFrame:
    """Refuse a panel whose assets are not contiguous blocks sorted by date."""
    ticker = panel["ticker"]
    n_blocks = int((ticker != ticker.shift()).sum())
    if n_blocks != ticker.nunique():
        raise ValueError("each asset's rows must be contiguous (sort by ticker, then date)")
    step = panel.groupby("ticker")["date"].diff()
    if (step <= pd.Timedelta(0)).any():
        raise ValueError("dates must be strictly increasing within each asset")
    return panel.reset_index(drop=True)


def build_dataset(panel: pd.DataFrame, cfg: Config, w_max: int) -> PanelDataset:
    """Common sample, splits, stride and normalisation, computed once (section 4)."""
    panel = _check_sorted(panel)
    valid = common_sample_mask(panel, w_max)
    masks = split_masks(panel, valid, cfg["dates"])
    masks["train"] = apply_train_stride(panel, masks["train"], cfg["train"]["train_stride"])
    f_stats = feature_stats(panel, cfg["dates"]["train_end"])
    t_stats = target_stats(panel, masks["train"])
    used = panel.loc[masks["train"] | masks["val"] | masks["test"], "ticker"].unique()
    _check_stats(f_stats, t_stats, used)
    return PanelDataset(
        meta=panel[META_COLUMNS].copy(),
        x_all=torch.from_numpy(normalize_features(panel, f_stats)),
        splits={name: np.flatnonzero(masks[name].to_numpy()) for name in SPLITS},
        feature_stats=f_stats,
        target_stats=t_stats,
        w_max=w_max,
    )


def load_panel(processed: Path) -> pd.DataFrame:
    """Read panel.parquet written by scripts/01_build_dataset.py."""
    path = processed / "panel.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/01_build_dataset.py first "
                                "(with --synthetic for the demo)")
    return pd.read_parquet(path)


# ------------------------------------------------------------ windows and target


def info_columns(info: str) -> list[int]:
    """Positions in x_all of the features of an information set."""
    return [FEATURE_COLUMNS.index(c) for c in INFO_SETS[info]]


def make_windows(ds: PanelDataset, rows: np.ndarray | torch.Tensor, window: int,
                 info: str = "full") -> torch.Tensor:
    """Inputs of shape (B, L, F): rows t-L+1..t of the same asset, oldest first.

    rows[:, None] + offsets is a (B, L) table of row numbers; indexing x_all
    with it gathers all windows at once (technique of the old notebook).
    """
    if window > ds.w_max:
        raise ValueError(f"window {window} > W_MAX {ds.w_max}: it could cross two assets")
    rows = torch.as_tensor(rows, dtype=torch.long)
    offsets = torch.arange(-window + 1, 1)
    return ds.x_all[rows[:, None] + offsets][:, :, info_columns(info)]


def target_moments(ds: PanelDataset, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mu_a and sigma_a of each example's asset."""
    stats = ds.target_stats.reindex(ds.meta["ticker"].to_numpy()[rows])
    return stats["mu"].to_numpy(), stats["sigma"].to_numpy()


def to_z(ds: PanelDataset, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Normalised target z = (y - mu_a) / sigma_a."""
    mu, sigma = target_moments(ds, rows)
    return (y - mu) / sigma


def from_z(ds: PanelDataset, rows: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Forecast on the ln RV scale: y_hat = mu_a + sigma_a * z_hat."""
    mu, sigma = target_moments(ds, rows)
    return mu + sigma * z


# ------------------------------------------------------------ mini-batches


def make_loader(ds: PanelDataset, rows: np.ndarray, batch: int, seed: int | None = None) -> DataLoader:
    """Mini-batches of (row numbers, y, mu_a, sigma_a) for the given examples.

    A DataLoader is the PyTorch object that hands out mini-batches. With a
    seed, its sampler shuffles the examples with a generator seeded by it
    (a new order at each epoch, the same orders for the same seed); without,
    it keeps their order. The BatchSampler draws `batch` positions at once,
    so each mini-batch is fetched in one indexing operation; the windows are
    then gathered by make_windows.
    """
    rows = np.asarray(rows, dtype=np.int64)
    mu, sigma = target_moments(ds, rows)
    y = ds.meta["y"].to_numpy()[rows]
    # torch.tensor copies: pandas 3 hands out read-only arrays, which torch refuses to share
    data = TensorDataset(torch.tensor(rows, dtype=torch.long),
                         *(torch.tensor(a, dtype=torch.float32) for a in (y, mu, sigma)))
    if seed is None:
        order = SequentialSampler(data)
    else:
        order = RandomSampler(data, generator=torch.Generator().manual_seed(seed))
    # batch_size=None: the BatchSampler already groups the positions
    return DataLoader(data, sampler=BatchSampler(order, batch, drop_last=False), batch_size=None)


# ------------------------------------------------------------ summary


def split_summary(ds: PanelDataset) -> pd.DataFrame:
    """Counts and dates per split: examples, assets, first and last date (aggregates only)."""
    rows = {}
    for name, idx in ds.splits.items():
        m = ds.meta.iloc[idx]
        rows[name] = {
            "examples": len(idx),
            "assets": m["ticker"].nunique(),
            "first_date": m["date"].min(),
            "last_date": m["date"].max(),
            "last_target_end": m["target_end"].max(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("split")
