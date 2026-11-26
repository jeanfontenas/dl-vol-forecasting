"""Decision rule, combination and prices-only network (CLAUDE.md section 7, decisions C4, C7, E5).

Every test runs on a toy runs.csv: no data, no training, a few milliseconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from volforecast.config import Config, RunSpec, Sweep, expand_sweep
from volforecast.selection import (
    REFERENCE_KEY,
    VERDICT_FAILED,
    VERDICT_NO,
    VERDICT_NOT_BEST,
    VERDICT_REFERENCE,
    VERDICT_RETAINED,
    Choice,
    Groups,
    Key,
    SelectionError,
    beats,
    combination_spec,
    final_choice,
    final_config_record,
    group_row,
    hp_table,
    prices_only_specs,
    prices_only_window,
    require_usable,
    rule_threshold,
    run_groups,
    same_info_spec,
    summarize,
    winners,
    write_final_config,
)
from volforecast.train import make_run_id

MISSING = "missing"  # a run not trained yet
REF = [0.383, 0.382, 0.384]  # mean 0.383, standard deviation (ddof=1) 0.001


def _toy(groups: dict[Key, list[float | None | str]]) -> tuple[pd.DataFrame, Groups]:
    """A toy runs.csv: per group, one value per seed; None = a failed seed, MISSING = not trained."""
    rows, ids = [], {}
    for (hp, value), seeds in groups.items():
        ids[(hp, value)] = {seed: f"{hp}-{value}-{seed}" for seed in range(len(seeds))}
        for seed, v in enumerate(seeds):
            if v != MISSING:
                rows.append({"run_id": ids[(hp, value)][seed], "status": "failed" if v is None else "ok",
                             "val_mse_log": np.nan if v is None else v})
    return pd.DataFrame(rows), ids


def _summary(groups: dict[Key, list[float | None | str]]) -> pd.DataFrame:
    return summarize(*_toy(groups))


# ------------------------------------------------------------ summary and rule (step 5)


def test_summary_counts_seeds_and_uses_ddof_1() -> None:
    table = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.38, None, MISSING]})
    ref, lstm = group_row(table, REFERENCE_KEY), group_row(table, ("arch", "lstm"))
    assert ref["mean"] == pytest.approx(0.383) and ref["std"] == pytest.approx(0.001)  # ddof=0: 0.00082
    assert (lstm["ok"], lstm["failed"], lstm["missing"]) == (1, 1, 1)


def test_summary_refuses_a_run_id_logged_twice() -> None:
    runs, ids = _toy({REFERENCE_KEY: REF})
    with pytest.raises(SelectionError):
        summarize(pd.concat([runs, runs.iloc[:1]]), ids)


@pytest.mark.parametrize("values, expected", [
    ([0.380, 0.381, 0.382], True),      # 0.381 < 0.383 - 0.001
    ([0.3815, 0.3825, 0.3835], False),  # lower mean, but by less than one standard deviation
    ([0.377, 0.381, 0.385], False),     # same mean as the first case, larger std: the max is used
])
def test_beats_needs_a_gap_larger_than_the_larger_std(values: list[float], expected: bool) -> None:
    table = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): values})
    assert beats(group_row(table, ("arch", "lstm")), group_row(table, REFERENCE_KEY)) is expected


def test_a_failed_seed_is_never_retained_and_blocks_the_reference() -> None:
    table = _summary({REFERENCE_KEY: REF, ("loss", "qlike"): [0.30, 0.30, None]})
    assert not beats(group_row(table, ("loss", "qlike")), group_row(table, REFERENCE_KEY))  # decision C7
    broken = _summary({REFERENCE_KEY: [0.383, 0.382, None], ("arch", "lstm"): [0.30, 0.30, 0.30]})
    with pytest.raises(SelectionError):
        winners(broken)


def test_winners_keep_the_lowest_mean_per_hyperparameter() -> None:
    table = _summary({
        REFERENCE_KEY: REF,
        ("arch", "lstm"): [0.380, 0.381, 0.382],         # wins, but transformer is lower
        ("arch", "transformer"): [0.379, 0.380, 0.381],  # wins
        ("loss", "qlike"): [0.3815, 0.3825, 0.3835],     # does not win
        ("window", "66"): [0.3795, 0.3805, 0.3815],      # wins
    })
    assert list(winners(table).index) == [("arch", "transformer"), ("window", "66")]  # sorted by mean


@pytest.mark.parametrize("values", [[0.380, 0.381, 0.382], [0.3815, 0.3825, 0.3835], [0.377, 0.381, 0.385]])
def test_rule_threshold_agrees_with_beats(values: list[float]) -> None:
    table = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): values})
    lstm, ref = group_row(table, ("arch", "lstm")), group_row(table, REFERENCE_KEY)
    assert rule_threshold(lstm, ref) == pytest.approx(0.383 - max(lstm["std"], 0.001))
    assert beats(lstm, ref) is bool(lstm["mean"] < rule_threshold(lstm, ref))  # bool(): a NumPy boolean otherwise


def test_hp_table_lists_the_values_of_sweep_yaml_with_their_verdict(base_config: Config,
                                                                    sweep_config: Sweep) -> None:
    table = hp_table(_summary({
        REFERENCE_KEY: REF,                               # window 22
        ("window", "5"): [0.380, 0.381, 0.382],           # beats the reference, but 66 is lower
        ("window", "66"): [0.379, 0.380, 0.381],          # retained
        ("window", "132"): [0.30, 0.30, None],            # lowest values, but a failed seed (C7)
        ("arch", "lstm"): [0.3815, 0.3825, 0.3835],       # another hyperparameter: not in the table
    }), sweep_config, base_config, "window")
    assert list(table.index) == ["5", "22", "66", "132"]  # sweep.yaml order, the reference at its place
    assert list(table["verdict"]) == [VERDICT_NOT_BEST, VERDICT_REFERENCE, VERDICT_RETAINED, VERDICT_FAILED]
    assert table.loc["66", "threshold"] == pytest.approx(0.382)    # 0.383 - max(0.001, 0.001)
    assert table.loc["66", "margin"] == pytest.approx(0.002)       # threshold - mean > 0: it beats
    assert np.isnan(table.loc["22", "threshold"])
    no = hp_table(_summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.3815, 0.3825, 0.3835]}),
                  {"arch": {"gru": {"arch": "gru"}, "lstm": {"arch": "lstm"}}}, base_config, "arch")
    assert list(no["verdict"]) == [VERDICT_REFERENCE, VERDICT_NO] and no.loc["lstm", "margin"] < 0


def test_run_groups_recompute_the_run_ids(base_config: Config, sweep_config: Sweep) -> None:
    specs = expand_sweep(base_config, sweep_config)
    fingerprints = {"data_hash": "d", "code_hash": "c"}
    groups = run_groups(specs, [0, 2], fingerprints, 132)
    assert len(groups) == 17 and list(groups[REFERENCE_KEY]) == [0, 2]
    prices = next(s for s in specs if (s.hp, s.value) == ("info", "prices"))
    assert groups[("info", "prices")][2] == make_run_id(prices.config, 2, "d", "c", 132)
    assert len({i for g in groups.values() for i in g.values()}) == 34  # every run_id differs


def test_winners_wait_for_every_run_and_may_be_empty() -> None:
    with pytest.raises(SelectionError):
        winners(_summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.380, 0.381, MISSING]}))
    table = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.383, 0.384, 0.385]})
    win = winners(table)
    assert win.empty and final_choice(table, win, None) == (REFERENCE_KEY, "no value beats the reference")


# ------------------------------------------------------------ combination (step 6)


def _win(*keys: Key) -> pd.DataFrame:
    return pd.DataFrame({"mean": range(len(keys))}, index=pd.MultiIndex.from_tuples(keys, names=["hp", "value"]))


def test_combination_spec_merges_the_winning_values(base_config: Config, sweep_config: Sweep) -> None:
    spec = combination_spec(base_config, sweep_config, _win(("regularization", "wd_1e-4"), ("arch", "lstm")))
    assert spec.hp == "combination" and spec.value == "arch=lstm+regularization=wd_1e-4"  # sweep order
    m = spec.config["model"]
    assert (m["arch"], m["dropout"], m["weight_decay"], m["window"]) == ("lstm", 0.0, 1.0e-4, 22)
    assert base_config["model"]["arch"] == "gru"  # the base configuration is not modified
    with pytest.raises(SelectionError):
        combination_spec(base_config, sweep_config, _win(("arch", "lstm")))
    clash = {"a": {"x": {"dropout": 0.3}}, "b": {"y": {"dropout": 0.0}}}
    with pytest.raises(SelectionError):
        combination_spec(base_config, clash, _win(("a", "x"), ("b", "y")))


def _two_winners_and(combination: list[float | None | str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    table = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.380, 0.381, 0.382],
                      ("window", "66"): [0.3795, 0.3805, 0.3815]})
    comb = _summary({("combination", "arch=lstm+window=66"): combination})
    return table, winners(table), group_row(comb, ("combination", "arch=lstm+window=66"))


def test_final_choice_between_combination_and_best_single_change() -> None:
    table, win, comb = _two_winners_and([0.376, 0.377, 0.378])  # 0.377 < 0.3805 - 0.001
    assert final_choice(table, win, comb)[0] == ("combination", "arch=lstm+window=66")
    for not_enough in ([0.3790, 0.3800, 0.3810], [0.37, 0.37, None]):  # too close; a failed seed
        table, win, comb = _two_winners_and(not_enough)
        assert final_choice(table, win, comb)[0] == ("window", "66")
    single = _summary({REFERENCE_KEY: REF, ("arch", "lstm"): [0.380, 0.381, 0.382]})
    assert final_choice(single, winners(single), None)[0] == ("arch", "lstm")


def test_final_choice_waits_for_the_combination() -> None:
    table, win, _ = _two_winners_and([0.376, 0.377, 0.378])
    with pytest.raises(SelectionError):
        final_choice(table, win, None)
    table, win, comb = _two_winners_and([0.376, 0.377, MISSING])
    with pytest.raises(SelectionError):
        final_choice(table, win, comb)


# ------------------------------------------------------------ prices-only network (step 7)


def test_prices_only_specs_reuse_the_sweep_run(base_config: Config, sweep_config: Sweep) -> None:
    specs = {(s.hp, s.value): s for s in expand_sweep(base_config, sweep_config)}
    prices = prices_only_specs(specs[REFERENCE_KEY], sweep_config)
    assert [s.value for s in prices] == ["5", "22", "66", "132"]
    assert all(s.config["model"]["info"] == "prices" and s.hp == "prices_only" for s in prices)
    assert prices[1].config == specs[("info", "prices")].config  # same configuration, hence same run_id
    assert specs[REFERENCE_KEY].config["model"]["info"] == "full"  # the final configuration is not modified
    with pytest.raises(SelectionError):
        prices_only_specs(specs[("info", "prices")], sweep_config)


def test_prices_only_window_is_the_plain_minimum_without_failed_seeds() -> None:
    table = _summary({("prices_only", "5"): [0.405, 0.410, 0.415],
                      ("prices_only", "22"): [0.395, 0.400, 0.405],
                      ("prices_only", "66"): [0.3949, 0.3999, 0.4049],  # lower by 1e-4 only: still chosen
                      ("prices_only", "132"): [0.30, 0.30, None]})       # best values, but a failed seed
    assert prices_only_window(table) == ("prices_only", "66")
    with pytest.raises(SelectionError):
        prices_only_window(_summary({("prices_only", "5"): [0.40, 0.40, None]}))
    with pytest.raises(SelectionError):
        prices_only_window(_summary({("prices_only", "5"): [0.40, 0.40, MISSING]}))


# ------------------------------------------------------------ same-information network (B7)


def test_same_info_spec_reuses_the_sweep_run_or_the_final_itself(base_config: Config,
                                                                 sweep_config: Sweep) -> None:
    specs = {(s.hp, s.value): s for s in expand_sweep(base_config, sweep_config)}
    same = same_info_spec(specs[REFERENCE_KEY])
    assert same.hp == "same_info" and same.config == specs[("info", "prices_iv1m")].config  # same run_id
    assert specs[REFERENCE_KEY].config["model"]["info"] == "full"  # the final configuration is not modified
    assert same_info_spec(specs[("info", "prices_iv1m")]) is specs[("info", "prices_iv1m")]  # nothing to train
    model = same_info_spec(specs[("window", "66")]).config["model"]
    assert (model["info"], model["window"]) == ("prices_iv1m", 66)  # every other value of the final is kept
    broken = _summary({("same_info", "prices_iv1m"): [0.38, None, 0.38]})
    with pytest.raises(SelectionError):  # a failed seed: the user decides (decision C7)
        require_usable(group_row(broken, ("same_info", "prices_iv1m")), "same-information network")


# ------------------------------------------------------------ final_config.yaml


def test_final_config_round_trip(base_config: Config, sweep_config: Sweep, tmp_path: Path) -> None:
    specs = {(s.hp, s.value): s for s in expand_sweep(base_config, sweep_config)}
    runs, ids = _toy({REFERENCE_KEY: REF, ("window", "66"): [0.378, 0.379, 0.380]})
    table = summarize(runs, ids)
    prices = prices_only_specs(specs[("window", "66")], sweep_config)[3]
    same = same_info_spec(specs[("window", "66")])

    def choice(key: Key, spec: RunSpec | None = None) -> Choice:
        return Choice(spec or specs[key], ids[key], group_row(table, key))

    networks = {"reference": choice(REFERENCE_KEY), "prices_only": choice(REFERENCE_KEY, prices),
                "same_info": choice(REFERENCE_KEY, same)}
    record = final_config_record(choice(("window", "66")), "a single winning value: no combination",
                                 networks, {"sweep": table, "winners": winners(table)}, {"code_hash": "c"})
    write_final_config(tmp_path / "final_config.yaml", record)
    text = (tmp_path / "final_config.yaml").read_text(encoding="utf-8")
    assert text.startswith("# Written by") and "test_" not in text
    back = yaml.safe_load(text)
    assert list(back) == ["final", "reference", "prices_only", "same_info", "decisions", "fingerprints"]
    assert back["final"]["run_ids"] == {0: "window-66-0", 1: "window-66-1", 2: "window-66-2"}
    assert back["final"]["model"]["window"] == 66 and back["prices_only"]["model"]["info"] == "prices"
    assert back["same_info"]["model"]["info"] == "prices_iv1m"
    assert back["final"]["val_mse_log_mean"] == pytest.approx(0.379)
    assert [w["value"] for w in back["decisions"]["winners"]] == ["66"]
