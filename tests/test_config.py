"""configs/*.yaml are read, validated and expanded into the 17 configurations of the sweep."""

from __future__ import annotations

import datetime as dt

import pytest
import yaml

from volforecast.config import (
    REPO_ROOT,
    Config,
    ConfigError,
    Sweep,
    expand_sweep,
    get_paths,
    validate_base_config,
    validate_sweep,
    window_max,
)


def test_base_config_holds_the_reference(base_config: Config) -> None:
    model, train = base_config["model"], base_config["train"]
    assert (model["arch"], model["info"], model["loss"], model["scheme"]) == (
        "gru", "full", "mse_log", "pooled")
    assert (model["window"], model["dropout"], model["weight_decay"]) == (22, 0.1, 0.0)
    assert train["lr"] == pytest.approx(1e-3)
    assert train["seeds"] == [0, 1, 2]
    assert base_config["universe"]["iv_start_before"] == dt.date(2010, 1, 1)


def test_unknown_arch_is_rejected(base_config: Config) -> None:
    base_config["model"]["arch"] = "resnet"
    with pytest.raises(ConfigError):
        validate_base_config(base_config)


def test_pyyaml_reads_1e_minus_3_as_text() -> None:
    """Documents the pitfall: YAML 1.1 needs a dot in a float (1.0e-3)."""
    assert yaml.safe_load("lr: 1e-3")["lr"] == "1e-3"
    assert yaml.safe_load("lr: 1.0e-3")["lr"] == 1e-3


def test_number_written_as_text_is_rejected(base_config: Config) -> None:
    base_config["train"]["lr"] = "1e-3"
    with pytest.raises(ConfigError):
        validate_base_config(base_config)


def test_split_dates_out_of_order_are_rejected(base_config: Config) -> None:
    base_config["dates"]["val_start"] = dt.date(2015, 6, 1)  # before train_end
    with pytest.raises(ConfigError):
        validate_base_config(base_config)


def test_sweep_expands_to_17_distinct_configs(base_config: Config, sweep_config: Sweep) -> None:
    specs = expand_sweep(base_config, sweep_config)
    models = {tuple(sorted(s.config["model"].items())) for s in specs}
    assert len(specs) == 17 and len(models) == 17
    assert sum(s.config["model"] == base_config["model"] for s in specs) == 1
    assert base_config["model"]["arch"] == "gru"  # the base config was not modified


def test_regularization_values_set_dropout_and_weight_decay(
        base_config: Config, sweep_config: Sweep) -> None:
    specs = {(s.hp, s.value): s.config["model"] for s in expand_sweep(base_config, sweep_config)}
    assert specs[("regularization", "wd_1e-4")]["dropout"] == 0.0
    assert specs[("regularization", "wd_1e-4")]["weight_decay"] == pytest.approx(1e-4)
    assert specs[("regularization", "none")]["dropout"] == 0.0


def test_window_max_is_132(sweep_config: Sweep) -> None:
    assert window_max(sweep_config) == 132


def test_sweep_without_the_reference_value_is_rejected(
        base_config: Config, sweep_config: Sweep) -> None:
    del sweep_config["arch"]["gru"]
    with pytest.raises(ConfigError):
        validate_sweep(sweep_config, base_config)


def test_synthetic_outputs_never_touch_the_real_tree(base_config: Config) -> None:
    """--synthetic writes only under synthetic_out/."""
    real = get_paths(base_config, synthetic=False)
    fake = get_paths(base_config, synthetic=True)
    assert fake.raw_xlsx is None
    real_dirs = [real.processed, real.results, real.models, real.raw_xlsx.parent]
    for f in (fake.processed, fake.results, fake.models):
        assert f.is_relative_to(REPO_ROOT / "synthetic_out")
        assert not any(f.is_relative_to(r) or r.is_relative_to(f) for r in real_dirs)


@pytest.mark.parametrize("bad_root", ["results", ".", ""])
def test_synthetic_root_inside_the_real_tree_is_rejected(base_config: Config, bad_root: str) -> None:
    base_config["synthetic"]["root"] = bad_root
    with pytest.raises(ConfigError):
        get_paths(base_config, synthetic=True)


def test_evaluation_and_strategy_sections_hold_the_protocol(base_config: Config) -> None:
    ev, st = base_config["evaluation"], base_config["strategy"]
    assert (ev["dm_lags"], ev["dm_lags_robustness"], ev["dm_min_obs"]) == (42, [21, 63], 100)
    assert ev["alpha"] == pytest.approx(0.05)
    assert (st["position_day"], st["holding_days"], st["periods_per_year"]) == (
        "first_trading_day_of_month", 21, 12)


def test_holding_period_different_from_horizon_is_rejected(base_config: Config) -> None:
    base_config["strategy"]["holding_days"] = 22
    with pytest.raises(ConfigError):
        validate_base_config(base_config)


def test_alpha_outside_0_1_is_rejected(base_config: Config) -> None:
    base_config["evaluation"]["alpha"] = 1.5
    with pytest.raises(ConfigError):
        validate_base_config(base_config)
