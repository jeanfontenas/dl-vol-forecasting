"""No information from the future reaches an input (CLAUDE.md sections 4 and 10).

The most important tests of the project. They perturb the synthetic raw data
after a date D, rerun the whole pipeline (cleaning, features, dataset) and
check that nothing dated <= D has moved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volforecast.config import Config, load_base_config, load_sweep, window_max
from volforecast.data import IV_FIELDS, PRICE_FIELDS, clean_panel
from volforecast.dataset import PanelDataset, build_dataset, make_windows
from volforecast.features import FEATURE_COLUMNS, HAR_COLUMNS, add_features

INPUT_COLUMNS = FEATURE_COLUMNS + HAR_COLUMNS


def _panel(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Raw -> cleaned panel with features, exactly as scripts/01_build_dataset.py does."""
    return add_features(clean_panel(raw, cfg["universe"]["iv_start_before"]).panel, cfg["horizon"])


def _dataset(raw: pd.DataFrame) -> PanelDataset:
    cfg = load_base_config()
    return build_dataset(_panel(raw, cfg), cfg, window_max(load_sweep(cfg)))


def _perturb_after(raw: pd.DataFrame, date: str, seed: int = 1) -> pd.DataFrame:
    """Change every price and IV dated after `date` (OHLC stay consistent: L <= O, C <= H)."""
    out = raw.copy()
    after = (out["date"] > pd.Timestamp(date)).to_numpy()
    rng = np.random.default_rng(seed)
    n = int(after.sum())
    level = np.exp(0.05 * rng.standard_normal(n))  # moves the close, hence the returns
    prices = out.loc[after, PRICE_FIELDS].to_numpy() * level[:, None]
    prices[:, 1] *= np.exp(0.01 * np.abs(rng.standard_normal(n)))   # high up
    prices[:, 2] *= np.exp(-0.01 * np.abs(rng.standard_normal(n)))  # low down
    out.loc[after, PRICE_FIELDS] = prices
    ivs = out.loc[after, IV_FIELDS].to_numpy() * np.exp(0.2 * rng.standard_normal((n, len(IV_FIELDS))))
    ivs[rng.random(ivs.shape) < 0.01] = np.nan  # and some new holes
    out.loc[after, IV_FIELDS] = ivs
    return out


def _rows_up_to(panel: pd.DataFrame, date: str) -> pd.DataFrame:
    return panel.loc[panel["date"] <= pd.Timestamp(date)].reset_index(drop=True)


@pytest.mark.parametrize("cutoff", ["2008-06-30", "2012-06-29", "2017-06-30"])
def test_inputs_up_to_d_ignore_data_after_d(synthetic_raw: pd.DataFrame, cutoff: str) -> None:
    cfg = load_base_config()
    before = _panel(synthetic_raw, cfg)
    after = _panel(_perturb_after(synthetic_raw, cutoff), cfg)
    keep = ["ticker", "date", *INPUT_COLUMNS]
    pd.testing.assert_frame_equal(_rows_up_to(before, cutoff)[keep], _rows_up_to(after, cutoff)[keep])
    # sanity check: the perturbation did change the data after D
    later_a = before.loc[before["date"] > pd.Timestamp(cutoff), "liv1"].to_numpy()
    later_b = after.loc[after["date"] > pd.Timestamp(cutoff), "liv1"].to_numpy()
    assert len(later_a) != len(later_b) or not np.allclose(later_a, later_b, equal_nan=True)


def test_windows_up_to_d_ignore_data_after_d(synthetic_raw: pd.DataFrame,
                                             synthetic_dataset: PanelDataset) -> None:
    """D after train_end: the normalisation is unchanged, so every window up to D must be too.

    (With D inside the train period, normalised windows legitimately move: the
    z-score uses all train rows. The raw inputs are tested above for such D.)
    """
    cutoff = "2017-06-30"
    a, b = synthetic_dataset, _dataset(_perturb_after(synthetic_raw, cutoff))
    rows_a = np.concatenate(list(a.splits.values()))
    rows_a = rows_a[(a.meta["date"].to_numpy()[rows_a] <= np.datetime64(cutoff))]
    key = pd.MultiIndex.from_frame(a.meta.loc[rows_a, ["ticker", "date"]])
    lookup = pd.Series(np.arange(len(b.meta)), index=pd.MultiIndex.from_frame(b.meta[["ticker", "date"]]))
    rows_b = lookup.reindex(key).to_numpy()
    assert not np.isnan(rows_b.astype(float)).any()  # every row up to D still exists
    windows_a = make_windows(a, rows_a, a.w_max)
    windows_b = make_windows(b, rows_b.astype(np.int64), b.w_max)
    assert np.array_equal(windows_a.numpy(), windows_b.numpy())


def test_normalisation_ignores_data_after_train_end(synthetic_raw: pd.DataFrame,
                                                    synthetic_dataset: PanelDataset) -> None:
    perturbed = _dataset(_perturb_after(synthetic_raw, "2015-12-31"))
    pd.testing.assert_frame_equal(synthetic_dataset.feature_stats, perturbed.feature_stats)
    pd.testing.assert_frame_equal(synthetic_dataset.target_stats, perturbed.target_stats)
    # same train examples, compared by (ticker, date): row numbers may shift when
    # an earlier asset gains or loses rows after 2015
    a, b = (ds.meta.iloc[ds.splits["train"]][["ticker", "date", "y"]].reset_index(drop=True)
            for ds in (synthetic_dataset, perturbed))
    pd.testing.assert_frame_equal(a, b)


def test_targets_never_cross_a_split_boundary(synthetic_dataset: PanelDataset) -> None:
    m, s = synthetic_dataset.meta, synthetic_dataset.splits
    for earlier, later in (("train", "val"), ("val", "test")):
        last_end = m.iloc[s[earlier]].groupby("ticker")["target_end"].max()
        first_day = m.iloc[s[later]].groupby("ticker")["date"].min()
        assert (last_end < first_day.reindex(last_end.index)).all()  # per asset...
        assert last_end.max() < first_day.min()                       # ...and globally
    assert not set(s["train"]) & set(s["val"]) and not set(s["val"]) & set(s["test"])


def test_windows_never_cross_assets_nor_contain_nan(synthetic_dataset: PanelDataset) -> None:
    ds = synthetic_dataset
    asset = pd.factorize(ds.meta["ticker"])[0]  # an integer code per asset
    offsets = np.arange(-ds.w_max + 1, 1)
    for name, rows in ds.splits.items():
        assert len(rows) > 0, name
        window_rows = rows[:, None] + offsets
        assert (window_rows >= 0).all()
        assert (asset[window_rows] == asset[rows][:, None]).all()
        for chunk in np.array_split(rows, 8):
            assert not make_windows(ds, chunk, ds.w_max).isnan().any()


def test_a_window_longer_than_w_max_is_refused(synthetic_dataset: PanelDataset) -> None:
    with pytest.raises(ValueError):
        make_windows(synthetic_dataset, synthetic_dataset.splits["train"][:4], synthetic_dataset.w_max + 1)
