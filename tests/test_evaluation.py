"""Evaluation of a set of forecasts on one split (CLAUDE.md sections 7 and 8; decisions F1, B5, B7, C5).

Toy arrays for the ensembles, the synthetic validation split for the tables:
no Bloomberg data, no training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volforecast.baselines import fit_baselines
from volforecast.config import load_base_config
from volforecast.dataset import PanelDataset
from volforecast.evaluation import (
    baseline_split_forecasts,
    ensemble_forecast,
    evaluate,
    evaluated_networks,
    regime_mask,
    seed_mse,
    write_tables,
)
from volforecast.metrics import Forecast, make_forecast, residual_variance

# ------------------------------------------------------------ ensembles (decision F1)


def test_an_ensemble_of_identical_seeds_is_that_seed() -> None:
    rng = np.random.default_rng(0)
    y_val, v, p = rng.normal(size=50), rng.normal(size=50), rng.normal(size=30)
    f = ensemble_forecast("net", "mse_log", y_val, np.stack([v, v, v]), np.stack([p, p, p]))
    single = make_forecast("net", p, "median", residual_variance(y_val, v))
    # (p + p + p) / 3 may differ from p in the last bit: compare to 1e-15, not exactly
    np.testing.assert_allclose(f.med, single.med, rtol=0, atol=1e-15)
    np.testing.assert_allclose(f.mean, single.mean, rtol=0, atol=1e-15)
    assert f.sigma2 == pytest.approx(single.sigma2, abs=1e-15)


def test_ensemble_sigma2_comes_from_its_own_validation_residuals() -> None:
    rng = np.random.default_rng(1)
    y_val = rng.normal(size=200)
    val = y_val + rng.normal(scale=0.5, size=(3, 200))  # three noisy seeds
    preds = rng.normal(size=(3, 40))
    f = ensemble_forecast("net", "qlike", y_val, val, preds)
    expected = np.var(y_val - val.mean(axis=0))
    assert f.sigma2 == pytest.approx(expected)
    assert f.sigma2 < min(np.var(y_val - v) for v in val)  # averaging removes part of the seed noise
    np.testing.assert_allclose(f.mean, preds.mean(axis=0))  # qlike: trained on the mean scale
    np.testing.assert_allclose(f.med, preds.mean(axis=0) - expected / 2)


def test_seed_mse_gives_each_seed_alone_and_the_ensemble_does_at_least_as_well() -> None:
    rng = np.random.default_rng(2)
    y_val, y = rng.normal(size=100), rng.normal(size=80)
    val = y_val + rng.normal(scale=0.3, size=(3, 100))
    preds = y + rng.normal(scale=0.3, size=(3, 80))
    line = seed_mse("net", "mse_log", y_val, y, val, preds)
    each = [np.mean((y - p) ** 2) for p in preds]
    assert line["seeds"] == 3 and line["mse_log_mean"] == pytest.approx(np.mean(each))
    assert line["mse_log_std"] == pytest.approx(np.std(each, ddof=1))
    ensemble = ensemble_forecast("net", "mse_log", y_val, val, preds)
    assert np.mean((y - ensemble.med) ** 2) <= line["mse_log_mean"]  # convexity of the square


def test_a_network_with_the_runs_of_another_is_shown_once() -> None:
    def record(run_ids: dict[int, str]) -> dict:
        return {"run_ids": run_ids, "model": {"loss": "mse_log"}}

    final_config = {"reference": record({0: "a"}), "final": record({0: "b"}),
                    "prices_only": record({0: "c"}), "same_info": record({0: "b"})}
    assert list(evaluated_networks(final_config)) == ["gru_reference", "final", "prices_only"]  # B7
    final_config["same_info"] = record({0: "d"})
    assert list(evaluated_networks(final_config)) == ["gru_reference", "final", "prices_only", "same_info"]


# ------------------------------------------------------------ regimes (decision C5)


def test_regime_threshold_is_per_asset_not_common() -> None:
    meta = pd.DataFrame({"ticker": ["calm"] * 100 + ["wild"] * 100,
                         "y": np.r_[np.arange(100.0), 1000 + np.arange(100.0)]})
    high = regime_mask(meta, "y")
    assert high[:100].sum() == 10 and high[100:].sum() == 10  # a common threshold would keep only "wild"
    assert high[90:100].all() and high[190:].all()


# ------------------------------------------------------------ tables on the synthetic validation split


@pytest.fixture(scope="module")
def evaluated(synthetic_dataset: PanelDataset) -> tuple[dict[str, Forecast], dict[str, pd.DataFrame], np.ndarray]:
    """The baselines evaluated once on the synthetic validation split: forecasts, tables, y."""
    ds, cfg = synthetic_dataset, load_base_config()
    forecasts = baseline_split_forecasts(ds, fit_baselines(ds.meta, ds.splits["train"]), "val")
    tables, _ = evaluate(ds, "val", forecasts, cfg)
    return forecasts, tables, ds.meta["y"].to_numpy()[ds.splits["val"]]


def test_metrics_table_and_strategy(evaluated: tuple) -> None:
    forecasts, tables, y = evaluated
    metrics = tables["metrics"]
    assert list(metrics.index) == ["har_rv", "har_iv", "raw_iv", "always_short"]
    assert metrics.loc["har_iv", "mse_log"] == pytest.approx(np.mean((y - forecasts["har_iv"].med) ** 2))
    assert metrics.loc["har_iv", "r2_oos_mse_log"] == 0
    assert np.isnan(metrics.loc["raw_iv", "strat_sharpe"])  # decision B5: no strategy for raw IV
    assert metrics.loc["always_short", "strat_share_short"] == 1
    assert set(tables["dm"]["model"]) == {"har_rv", "raw_iv"}  # every model against HAR-IV


def test_years_and_regimes_split_the_examples(evaluated: tuple) -> None:
    _, tables, y = evaluated
    assert (tables["years"].groupby("model")["n"].sum() == len(y)).all()
    regimes = tables["regimes"].set_index(["subset", "model"])["n"]
    for column in ("y", "liv1"):
        high, other = regimes[(f"high_{column}", "har_iv")], regimes[(f"other_{column}", "har_iv")]
        assert high + other == len(y) and 0.09 < high / len(y) < 0.12  # about 10 % of the days
    assert (tables["regimes"].query("model == 'har_iv'")["r2_oos_mse_log"] == 0).all()


def test_write_tables_keeps_named_indexes_only(evaluated: tuple, tmp_path: Path) -> None:
    _, tables, _ = evaluated
    write_tables(tmp_path, tables)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dm.csv", "metrics.csv", "regimes.csv", "years.csv"]
    assert pd.read_csv(tmp_path / "metrics.csv").columns[0] == "model"
    assert pd.read_csv(tmp_path / "dm.csv").columns[0] == "model"  # no unnamed index column
