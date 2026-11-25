"""Common sample, windows, stride and normalisation (CLAUDE.md section 4)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from volforecast.config import load_base_config, load_sweep, window_max
from volforecast.dataset import (
    PanelDataset,
    build_dataset,
    common_sample_mask,
    from_z,
    make_loader,
    make_windows,
    split_summary,
    to_z,
)
from volforecast.features import FEATURE_COLUMNS, add_features


def _toy_panel(n: int = 300, tickers: tuple[str, ...] = ("AAA",), seed: int = 0) -> pd.DataFrame:
    """Clean panel with features: random-walk closes, consistent OHLC, noisy IVs."""
    rng = np.random.default_rng(seed)
    frames = []
    for ticker in tickers:
        close = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(n)))
        open_ = close * np.exp(0.005 * rng.standard_normal(n))
        iv = 20 * np.exp(0.1 * rng.standard_normal(n))
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2014-01-01", periods=n), "ticker": ticker,
            "open": open_, "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99, "close": close,
            "iv1m": iv, "iv3m": iv * 1.1, "iv90": iv * 1.1, "iv110": iv * 0.9,
        }))
    return add_features(pd.concat(frames, ignore_index=True))


@pytest.mark.parametrize(("w_max", "first"), [(10, 21), (30, 30), (132, 132)])
def test_first_valid_example(w_max: int, first: int) -> None:
    """ret starts at row 1 and har_m at row 21: the first example needs both constraints."""
    n = 300
    valid = common_sample_mask(_toy_panel(n), w_max).to_numpy()
    assert np.flatnonzero(valid)[0] == first
    assert np.flatnonzero(valid)[-1] == n - 22  # y_t needs the returns of rows t+1..t+21
    assert valid[first:n - 21].all()


def test_a_missing_value_removes_the_next_w_max_examples() -> None:
    panel = _toy_panel(400)
    panel.loc[150, "liv3"] = np.nan
    valid = common_sample_mask(panel, 30).to_numpy()
    assert not valid[150:180].any()  # every window containing row 150
    assert valid[149] and valid[180]


def test_windows_hold_the_rows_t_minus_l_plus_1_to_t(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    rows = ds.splits["val"][::500]
    x = make_windows(ds, rows, 22, info="prices_iv1m").numpy()
    assert x.shape == (len(rows), 22, 3)
    for i, t in enumerate(rows):
        assert np.array_equal(x[i], ds.x_all.numpy()[t - 21:t + 1, :3])  # lgk, ret, liv1


def test_stride_keeps_one_train_example_in_five(synthetic_panel: pd.DataFrame,
                                                synthetic_dataset: PanelDataset) -> None:
    cfg = load_base_config()
    cfg["train"]["train_stride"] = 5
    strided = build_dataset(synthetic_panel, cfg, window_max(load_sweep(cfg)))
    full_train = synthetic_dataset.meta.iloc[synthetic_dataset.splits["train"]]
    for ticker, g in full_train.groupby("ticker"):
        expected = g.index.to_numpy()[::5]
        kept = strided.splits["train"][strided.meta["ticker"].to_numpy()[strided.splits["train"]] == ticker]
        assert np.array_equal(kept, expected)
    for name in ("val", "test"):
        assert np.array_equal(strided.splits[name], synthetic_dataset.splits[name])


def test_target_round_trip_and_train_moments(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    rows = ds.splits["train"]
    y = ds.meta["y"].to_numpy()[rows]
    z = to_z(ds, rows, y)
    assert np.allclose(from_z(ds, rows, z), y, atol=1e-12)
    by_asset = pd.Series(z).groupby(ds.meta["ticker"].to_numpy()[rows])
    assert np.allclose(by_asset.mean(), 0, atol=1e-10)
    assert np.allclose(by_asset.std(), 1, atol=1e-10)


def test_features_are_z_scored_per_asset_on_train_rows(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    train_rows = (ds.meta["date"] <= pd.Timestamp(load_base_config()["dates"]["train_end"])).to_numpy()
    x = pd.DataFrame(ds.x_all.numpy()[train_rows].astype(float), columns=FEATURE_COLUMNS)
    by_asset = x.groupby(ds.meta["ticker"].to_numpy()[train_rows])
    assert np.allclose(by_asset.mean(), 0, atol=1e-5)  # float32 storage
    assert np.allclose(by_asset.std(), 1, atol=1e-5)


def test_unsorted_panel_is_refused(synthetic_panel: pd.DataFrame) -> None:
    cfg = load_base_config()
    shuffled = synthetic_panel.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError):
        build_dataset(shuffled, cfg, 132)


def test_split_summary_counts_examples_and_assets(synthetic_dataset: PanelDataset) -> None:
    summary = split_summary(synthetic_dataset)
    for name, rows in synthetic_dataset.splits.items():
        assert summary.loc[name, "examples"] == len(rows)
        assert summary.loc[name, "assets"] == synthetic_dataset.meta.iloc[rows]["ticker"].nunique()


def test_base_config_is_not_modified_by_build(synthetic_panel: pd.DataFrame) -> None:
    cfg = load_base_config()
    before = copy.deepcopy(cfg)
    build_dataset(synthetic_panel, cfg, 132)
    assert cfg == before


# ------------------------------------------------------------ DataLoader (phase 3)


def _epoch_orders(ds: PanelDataset, rows: np.ndarray, seed: int, epochs: int = 2) -> list[torch.Tensor]:
    """Row numbers in the order the loader hands them out, epoch after epoch."""
    loader = make_loader(ds, rows, 256, seed=seed)
    return [torch.cat([batch[0] for batch in loader]) for _ in range(epochs)]


def test_loader_shuffles_reproducibly_and_sees_each_row_once(synthetic_dataset: PanelDataset) -> None:
    rows = synthetic_dataset.splits["train"][:1000]
    a, b, c = (_epoch_orders(synthetic_dataset, rows, seed) for seed in (0, 0, 1))
    assert all(torch.equal(x, y) for x, y in zip(a, b))  # same seed: same orders
    assert not torch.equal(a[0], c[0])                  # another seed: another order
    assert not torch.equal(a[0], a[1])                  # a new order at each epoch
    for order in a:
        assert np.array_equal(np.sort(order.numpy()), np.sort(rows))  # each row exactly once


def test_loader_without_seed_keeps_the_order_and_carries_the_target(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    rows = ds.splits["val"][:600]
    batches = list(make_loader(ds, rows, 256))
    assert [len(b[0]) for b in batches] == [256, 256, 88]
    r, y, mu, sigma = (torch.cat(parts).numpy() for parts in zip(*batches))
    y_true = ds.meta["y"].to_numpy()[rows]
    assert np.array_equal(r, rows)
    assert np.allclose(y, y_true, atol=1e-5)  # float32
    assert np.allclose(mu + sigma * to_z(ds, rows, y_true), y_true, atol=1e-4)
