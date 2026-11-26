"""Decision rule, combination, prices-only and same-information networks.

This module reads runs.csv and decides; it trains nothing, so it is left out
of code_hash. A *group* is one configuration: its runs, one per seed, found by
run_id. A run reused from the sweep keeps its sweep label, so labels are never
used to find runs. Every comparison uses the validation MSE in log
(val_mse_log), already on the median scale whatever the training loss.

A value with a failed seed is never retained: dropping the seed that diverges
(the worst outcome) would flatter the mean. The same-information network is the
final configuration with HAR-IV's information: info=prices_iv1m.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from volforecast.config import Config, RunSpec, Sweep, validate_model
from volforecast.train import make_run_id

Key = tuple[str, str]  # (hp, value), e.g. ("window", "66")
Groups = dict[Key, dict[int, str]]  # group -> seed -> run_id
REFERENCE_KEY: Key = ("reference", "reference")
COMBINATION_HP = "combination"
PRICES_ONLY_HP = "prices_only"
SAME_INFO_HP = "same_info"
SAME_INFO = "prices_iv1m"  # lgk and liv1, like HAR-IV, plus ret
# Verdicts of the per-hyperparameter table (notebook 02 and the figures)
VERDICT_REFERENCE = "reference"
VERDICT_RETAINED = "retained"
VERDICT_NOT_BEST = "beats the reference, another value is lower"  # one value per hyperparameter
VERDICT_FAILED = "not retained: a seed failed or is missing"
VERDICT_NO = "not retained"
FINAL_CONFIG_FILE = "final_config.yaml"
FINAL_CONFIG_HEADER = (
    "# Written by scripts/03_run_sweep.py --stage prices_only: the final configuration and the networks\n"
    "# evaluated on the test split, with the decision trail.\n"
    "# Validation only: no test metric before the FREEZE commit.\n"
)


class SelectionError(RuntimeError):
    """The rule cannot decide (runs missing, a failed reference seed...): the user decides."""


@dataclass(frozen=True)
class Choice:
    """A retained configuration: its specification, its run_id per seed, its validation summary."""

    spec: RunSpec
    run_ids: dict[int, str]
    summary: pd.Series


# ------------------------------------------------------------ summary of the groups


def summarize(runs: pd.DataFrame, groups: Groups) -> pd.DataFrame:
    """Per group: seeds expected, ok, failed and missing (not trained yet); mean and
    standard deviation (ddof=1) of val_mse_log over the ok seeds. Index: (hp, value)."""
    if runs["run_id"].duplicated().any():
        raise SelectionError("runs.csv holds the same run_id twice (two runs launched at once?)")
    rows = []
    for (hp, value), by_seed in groups.items():
        found = runs[runs["run_id"].isin(by_seed.values())]
        ok = found.loc[found["status"] == "ok", "val_mse_log"].astype(float)
        rows.append({"hp": hp, "value": value, "seeds": len(by_seed), "ok": len(ok),
                     "failed": int((found["status"] == "failed").sum()),
                     "missing": len(by_seed) - len(found),
                     "mean": ok.mean(), "std": ok.std(ddof=1)})
    return pd.DataFrame(rows).set_index(["hp", "value"])


def run_groups(specs: list[RunSpec], seeds: list[int], fingerprints: dict[str, str], w_max: int) -> Groups:
    """run_id of every (configuration, seed), recomputed from the configuration and the
    fingerprints written in final_config.yaml: no need to load the panel."""
    return {(s.hp, s.value): {seed: make_run_id(s.config, seed, fingerprints["data_hash"],
                                                fingerprints["code_hash"], w_max)
                              for seed in seeds} for s in specs}


def group_row(table: pd.DataFrame, key: Key) -> pd.Series:
    """One group of a summary table (a list in .loc: the tuple is read as a row key)."""
    return table.loc[[key]].iloc[0]


def require_trained(table: pd.DataFrame, what: str) -> None:
    """Refuse to decide while some runs of the table are not trained yet."""
    missing = [f"{hp}={value}" for (hp, value), n in table["missing"].items() if n > 0]
    if missing:
        raise SelectionError(f"{what}: runs not trained yet for {missing}")


def usable(group: pd.Series) -> bool:
    """Every seed trained and none failed."""
    return bool(group["failed"] == 0 and group["missing"] == 0)


# ------------------------------------------------------------ decision rule


def require_usable(group: pd.Series, what: str) -> None:
    """Stop if a seed of this group failed or is missing: the rule cannot decide."""
    if not usable(group):
        raise SelectionError(f"{what} {group.name}: a seed failed or is missing, the rule cannot decide")


def check_reference(reference: pd.Series) -> None:
    """The rule needs every seed of the reference."""
    require_usable(reference, "reference")


def beats(candidate: pd.Series, reference: pd.Series) -> bool:
    """The decision rule: mean(c) < mean(r) - max(std(c), std(r)); never with a failed seed."""
    check_reference(reference)
    if not usable(candidate):
        return False
    margin = np.max([candidate["std"], reference["std"]])  # np.max: a NaN stays NaN
    if np.isnan(margin):
        raise SelectionError("a standard deviation needs at least 2 seeds")
    return bool(candidate["mean"] < reference["mean"] - margin)


def winners(summary: pd.DataFrame) -> pd.DataFrame:
    """The values that beat the reference, at most one per hyperparameter (the lowest
    mean), sorted by mean: the first row is the best single change."""
    require_trained(summary, "sweep")
    reference = group_row(summary, REFERENCE_KEY)
    check_reference(reference)
    beat = [key for key, group in summary.iterrows() if key != REFERENCE_KEY and beats(group, reference)]
    ranked = summary.loc[beat].sort_values("mean", kind="stable")  # stable: equal means keep the sweep order
    return ranked.groupby(level="hp", sort=False).head(1)


def rule_threshold(candidate: pd.Series, opponent: pd.Series) -> float:
    """The mean a candidate must go below to beat its opponent,
    mean(opponent) - max(std(candidate), std(opponent)). For display: beats() decides."""
    return float(opponent["mean"] - np.max([candidate["std"], opponent["std"]]))


def _is_reference_value(base: Config, overrides: dict[str, Any]) -> bool:
    """True if this value of sweep.yaml leaves the reference model unchanged."""
    return all(base["model"][k] == v for k, v in overrides.items())


def _verdict(key: Key, group: pd.Series, reference: pd.Series, retained: set[Key]) -> str:
    """The decision rule for one value, in words."""
    if key == REFERENCE_KEY:
        return VERDICT_REFERENCE
    if key in retained:
        return VERDICT_RETAINED
    if not usable(group):
        return VERDICT_FAILED
    return VERDICT_NOT_BEST if beats(group, reference) else VERDICT_NO


def hp_table(summary: pd.DataFrame, sweep: Sweep, base: Config, hp: str) -> pd.DataFrame:
    """The decision rule for one hyperparameter: its values in the order of sweep.yaml (the reference at
    its place), mean and std (ddof=1) over the seeds, threshold of the rule, margin
    (threshold - mean: > 0 means the value beats the reference) and verdict."""
    reference = group_row(summary, REFERENCE_KEY)
    retained = set(winners(summary).index)
    rows = []
    for value, overrides in sweep[hp].items():
        key = REFERENCE_KEY if _is_reference_value(base, overrides) else (hp, value)
        group = group_row(summary, key)
        threshold = np.nan if key == REFERENCE_KEY else rule_threshold(group, reference)
        rows.append({"value": value, "ok": int(group["ok"]), "failed": int(group["failed"]),
                     "mean": group["mean"], "std": group["std"], "threshold": threshold,
                     "margin": threshold - group["mean"],
                     "verdict": _verdict(key, group, reference, retained)})
    return pd.DataFrame(rows).set_index("value")


# ------------------------------------------------------------ combination


def combined_overrides(sweep: Sweep, keys: list[Key]) -> dict[str, Any]:
    """Union of the model overrides of the winning values; two values may not set the same parameter."""
    merged: dict[str, Any] = {}
    for hp, value in keys:
        overrides = sweep[hp][value]
        clash = set(overrides) & set(merged)
        if clash:
            raise SelectionError(f"{hp}={value} sets {sorted(clash)}, already set by another winning value")
        merged.update(overrides)
    return merged


def combination_spec(base: Config, sweep: Sweep, win: pd.DataFrame) -> RunSpec:
    """The reference with every winning value; label such as 'arch=lstm+window=66'."""
    if len(win) < 2:
        raise SelectionError("a combination needs at least 2 winning values")
    keys = [key for hp in sweep for key in win.index if key[0] == hp]  # in the sweep order
    cfg = copy.deepcopy(base)  # never modify the base configuration
    cfg["model"].update(combined_overrides(sweep, keys))
    validate_model(cfg["model"])
    label = "+".join(f"{hp}={value}" for hp, value in keys)
    return RunSpec(hp=COMBINATION_HP, value=label, config=cfg)


def final_choice(summary: pd.DataFrame, win: pd.DataFrame,
                 combination: pd.Series | None) -> tuple[Key, str]:
    """The key of the final configuration, and why. The combination is kept only if it beats,
    with the same rule, the reference and the best single change; in doubt, the configuration
    closest to the reference is kept."""
    if win.empty:
        return REFERENCE_KEY, "no value beats the reference"
    best = win.iloc[0]
    if len(win) == 1:
        return best.name, "a single winning value: no combination"
    if combination is None or combination["missing"] > 0:
        raise SelectionError("at least 2 winning values: train the combination first (--stage combination)")
    if beats(combination, group_row(summary, REFERENCE_KEY)) and beats(combination, best):
        return combination.name, "the combination beats the reference and the best single change"
    return best.name, "the combination does not beat both: the best single change is kept"


# ------------------------------------------------------------ prices-only network


def prices_only_specs(final: RunSpec, sweep: Sweep) -> list[RunSpec]:
    """The final configuration with info=prices, at every window of the sweep."""
    if final.config["model"]["info"] == "prices":
        raise SelectionError("the final configuration already uses prices only: the user decides")
    specs = []
    for label, overrides in sweep["window"].items():
        cfg = copy.deepcopy(final.config)
        cfg["model"].update(info="prices", **overrides)
        specs.append(RunSpec(hp=PRICES_ONLY_HP, value=label, config=cfg))
    return specs


def prices_only_window(table: pd.DataFrame) -> Key:
    """The window of lowest mean, without the standard-deviation rule (the best competitor
    without IV); a window with a failed seed is set aside."""
    require_trained(table, "prices-only network")
    kept = table[table["failed"] == 0]
    if kept.empty:
        raise SelectionError("every prices-only window has a failed seed: the user decides")
    return kept["mean"].idxmin()  # first of equal means: the sweep order


# ------------------------------------------------------------ same-information network


def same_info_spec(final: RunSpec) -> RunSpec:
    """The final configuration with info=prices_iv1m; the final configuration itself if it
    already uses it (same runs, nothing to train)."""
    if final.config["model"]["info"] == SAME_INFO:
        return final
    cfg = copy.deepcopy(final.config)  # never modify the final configuration
    cfg["model"]["info"] = SAME_INFO
    return RunSpec(hp=SAME_INFO_HP, value=SAME_INFO, config=cfg)


# ------------------------------------------------------------ final_config.yaml


def _choice_record(choice: Choice) -> dict[str, Any]:
    """A retained configuration as plain YAML values."""
    return {"hp": choice.spec.hp, "value": choice.spec.value, "model": dict(choice.spec.config["model"]),
            "run_ids": {int(seed): run_id for seed, run_id in choice.run_ids.items()},
            "val_mse_log_mean": float(choice.summary["mean"]),
            "val_mse_log_std": float(choice.summary["std"])}


def _table_record(table: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows of a summary table as plain YAML values."""
    return [{"hp": hp, "value": value, "ok": int(g["ok"]), "failed": int(g["failed"]),
             "mean": float(g["mean"]), "std": float(g["std"])} for (hp, value), g in table.iterrows()]


def final_config_record(final: Choice, reason: str, networks: dict[str, Choice],
                        tables: dict[str, pd.DataFrame], fingerprints: dict[str, str]) -> dict[str, Any]:
    """Content of final_config.yaml: the networks evaluated in test (the final configuration,
    then e.g. reference, prices_only, same_info), and the decision trail."""
    return {"final": {**_choice_record(final), "reason": reason},
            **{name: _choice_record(choice) for name, choice in networks.items()},
            "decisions": {name: _table_record(t) for name, t in tables.items()},
            "fingerprints": dict(fingerprints)}


def write_final_config(path: Path, record: dict[str, Any]) -> None:
    """Write final_config.yaml (aggregates and run_ids only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(FINAL_CONFIG_HEADER)
        yaml.safe_dump(record, f, sort_keys=False, allow_unicode=True)


def read_final_config(path: Path) -> dict[str, Any]:
    """final_config.yaml as written by write_final_config; stops if it does not exist yet."""
    if not path.exists():
        raise SelectionError(f"{path} not found: run --stage prices_only first")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
