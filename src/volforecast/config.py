"""Read and validate the YAML configuration files.

- ``configs/base.yaml``: reference configuration, universe, split dates, paths,
  Diebold-Mariano settings and strategy protocol.
- ``configs/sweep.yaml``: the 6 hyperparameters studied and their values.

Scripts never build an output path themselves: they call ``get_paths``,
which sends every output of the ``--synthetic`` demo to its own folder.
"""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# parents[0] = src/volforecast, parents[1] = src, parents[2] = repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

ALLOWED_CHOICES = {
    "arch": {"mlp", "cnn", "lstm", "gru", "transformer"},
    "info": {"prices", "prices_iv1m", "full"},
    "loss": {"mse_log", "mse_var", "qlike"},
    "scheme": {"pooled", "per_asset"},
}
REQUIRED_SECTIONS = (
    "paths", "synthetic", "universe", "dates", "horizon", "model", "train", "evaluation", "strategy",
)
MODEL_NUMBERS = {"hidden": int, "window": int, "dropout": float, "weight_decay": float}
TRAIN_NUMBERS = {
    "lr": float, "batch": int, "max_epochs": int,
    "patience": int, "grad_clip": float, "train_stride": int,
}
EVALUATION_NUMBERS = {"dm_lags": int, "dm_min_obs": int, "alpha": float}
STRATEGY_NUMBERS = {"holding_days": int, "periods_per_year": int}
POSITION_DAYS = {"first_trading_day_of_month"}
SPLIT_DATES = ("train_end", "val_start", "val_end", "test_start")
SWEEP_HYPERPARAMETERS = {"arch", "info", "loss", "scheme", "window", "regularization"}

Config = dict[str, Any]
Sweep = dict[str, dict[str, dict[str, Any]]]


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


@dataclass(frozen=True)
class Paths:
    """Where one pipeline run reads its inputs and writes its outputs."""

    raw_xlsx: Path | None  # None in synthetic mode: the data are generated
    processed: Path
    results: Path
    models: Path


@dataclass(frozen=True)
class RunSpec:
    """One configuration of the sweep: which hyperparameter moved, to which value."""

    hp: str
    value: str
    config: Config


# ---------------------------------------------------------------- reading


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping."""
    with open(path, encoding="utf-8") as f:
        content = yaml.safe_load(f)
    if not isinstance(content, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return content


def load_base_config(path: Path = CONFIG_DIR / "base.yaml") -> Config:
    """Read and validate configs/base.yaml."""
    cfg = read_yaml(Path(path))
    validate_base_config(cfg)
    return cfg


def load_sweep(base: Config, path: Path = CONFIG_DIR / "sweep.yaml") -> Sweep:
    """Read configs/sweep.yaml and validate it against the base configuration."""
    sweep = read_yaml(Path(path)).get("hyperparameters")
    validate_sweep(sweep, base)
    return sweep


# ------------------------------------------------------------- validation


def validate_base_config(cfg: Config) -> None:
    """Raise ConfigError if base.yaml is incomplete or holds an invalid value."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"missing sections: {missing}")
    validate_model(cfg["model"])
    _check_numbers("train", cfg["train"], TRAIN_NUMBERS)
    seeds = cfg["train"].get("seeds")
    if not seeds or not all(_is_int(s) for s in seeds):
        raise ConfigError("train.seeds must be a non-empty list of integers")
    if not _is_int(cfg["horizon"]) or cfg["horizon"] <= 0:
        raise ConfigError("horizon must be a positive integer")
    _check_date("universe.iv_start_before", cfg["universe"].get("iv_start_before"))
    _check_split_dates(cfg["dates"])
    validate_evaluation(cfg["evaluation"])
    validate_strategy(cfg["strategy"], cfg["horizon"])


def validate_evaluation(evaluation: Config) -> None:
    """Diebold-Mariano settings: positive lags, minimum sample, level in (0, 1)."""
    _check_numbers("evaluation", evaluation, EVALUATION_NUMBERS)
    robustness = evaluation.get("dm_lags_robustness")
    if not isinstance(robustness, list) or not all(_is_int(k) and k > 0 for k in robustness):
        raise ConfigError("evaluation.dm_lags_robustness must be a list of positive integers")
    if not 0.0 < evaluation["alpha"] < 1.0:
        raise ConfigError("evaluation.alpha must be in (0, 1)")


def validate_strategy(strategy: Config, horizon: int) -> None:
    """Strategy protocol: known position day, holding period equal to the target horizon."""
    _check_numbers("strategy", strategy, STRATEGY_NUMBERS)
    if strategy.get("position_day") not in POSITION_DAYS:
        raise ConfigError(f"strategy.position_day must be one of {sorted(POSITION_DAYS)}")
    if strategy["holding_days"] != horizon:
        raise ConfigError("strategy.holding_days must equal horizon (the P&L uses the target y)")


def validate_model(model: Config) -> None:
    """Check the model section: allowed choices, numeric types and ranges."""
    for key, allowed in ALLOWED_CHOICES.items():
        if model.get(key) not in allowed:
            raise ConfigError(f"model.{key}={model.get(key)!r} not in {sorted(allowed)}")
    _check_numbers("model", model, MODEL_NUMBERS)
    if not 0.0 <= model["dropout"] < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")


def validate_sweep(sweep: Any, base: Config) -> None:
    """Check that the sweep has the 6 hyperparameters and valid overrides."""
    if not isinstance(sweep, dict) or set(sweep) != SWEEP_HYPERPARAMETERS:
        raise ConfigError(f"sweep must list exactly {sorted(SWEEP_HYPERPARAMETERS)}")
    for hp, values in sweep.items():
        _validate_hp_values(hp, values, base["model"])


def _validate_hp_values(hp: str, values: Any, base_model: Config) -> None:
    """Check the values of one hyperparameter; the reference must appear once."""
    if not isinstance(values, dict) or len(values) < 2:
        raise ConfigError(f"sweep.{hp}: expected at least 2 named values")
    n_reference = 0
    for label, overrides in values.items():
        if not isinstance(label, str) or not isinstance(overrides, dict):
            raise ConfigError(f"sweep.{hp}.{label}: expected 'label: {{param: value}}'")
        unknown = set(overrides) - set(base_model)
        if unknown:
            raise ConfigError(f"sweep.{hp}.{label}: unknown model parameters {unknown}")
        validate_model({**base_model, **overrides})
        n_reference += _is_reference(base_model, overrides)
    if n_reference != 1:
        raise ConfigError(f"sweep.{hp}: the reference value must appear exactly once")


def _is_int(x: Any) -> bool:
    """True for a Python int that is not a bool (in Python, True is an int)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _check_numbers(section: str, values: Config, expected: dict[str, type]) -> None:
    """Check type and sign of numeric fields; YAML strings like '1e-3' are refused."""
    for key, kind in expected.items():
        x = values.get(key)
        ok_type = _is_int(x) if kind is int else (_is_int(x) or isinstance(x, float))
        if not ok_type:
            raise ConfigError(f"{section}.{key}={x!r} must be a {kind.__name__}")
        if x < 0 or (kind is int and x == 0):
            raise ConfigError(f"{section}.{key}={x!r} out of range")


def _check_date(name: str, value: Any) -> None:
    """YAML turns an unquoted 2016-01-01 into a datetime.date."""
    if not isinstance(value, dt.date):
        raise ConfigError(f"{name}={value!r} must be a date (YYYY-MM-DD)")


def _check_split_dates(dates: Config) -> None:
    """train_end < val_start <= val_end < test_start."""
    for name in SPLIT_DATES:
        _check_date(f"dates.{name}", dates.get(name))
    d = dates
    if not (d["train_end"] < d["val_start"] <= d["val_end"] < d["test_start"]):
        raise ConfigError(f"split dates out of order: {[str(d[n]) for n in SPLIT_DATES]}")


# ------------------------------------------------------------------ sweep


def _is_reference(base_model: Config, overrides: Config) -> bool:
    """True if the overrides leave the reference model unchanged."""
    return all(base_model[k] == v for k, v in overrides.items())


def expand_sweep(base: Config, sweep: Sweep) -> list[RunSpec]:
    """List the distinct configurations: the reference, then one change at a time."""
    specs = [RunSpec(hp="reference", value="reference", config=copy.deepcopy(base))]
    for hp, values in sweep.items():
        for label, overrides in values.items():
            if _is_reference(base["model"], overrides):
                continue  # already in the list as "reference"
            cfg = copy.deepcopy(base)  # deep copy: never modify the base config
            cfg["model"].update(overrides)
            specs.append(RunSpec(hp=hp, value=label, config=cfg))
    return specs


def window_max(sweep: Sweep) -> int:
    """W_MAX: the largest window of the grid (sets the common sample)."""
    windows = [ov["window"] for values in sweep.values() for ov in values.values() if "window" in ov]
    if not windows:
        raise ConfigError("the sweep defines no window")
    return max(windows)


# ------------------------------------------------------------------ paths


def get_paths(cfg: Config, synthetic: bool, root: Path = REPO_ROOT) -> Paths:
    """Resolve input/output paths; synthetic runs mirror the tree under synthetic.root."""
    p = cfg["paths"]
    real = Paths(
        raw_xlsx=root / p["raw_xlsx"],
        processed=root / p["processed"],
        results=root / p["results"],
        models=root / p["models"],
    )
    if not synthetic:
        return real
    base = root / cfg["synthetic"]["root"]
    fake = Paths(
        raw_xlsx=None,
        processed=base / p["processed"],
        results=base / p["results"],
        models=base / p["models"],
    )
    _check_disjoint(fake, real)
    return fake


def _check_disjoint(fake: Paths, real: Paths) -> None:
    """Refuse a synthetic folder equal to, inside, or containing a real one."""
    real_dirs = [real.processed, real.results, real.models, real.raw_xlsx.parent]
    for f in (fake.processed, fake.results, fake.models):
        for r in real_dirs:
            if f.is_relative_to(r) or r.is_relative_to(f):
                raise ConfigError(f"synthetic path {f} overlaps real path {r}")
