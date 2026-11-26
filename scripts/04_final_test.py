"""The test, once: the frozen models on the test split (2020 onwards).

    python scripts/04_final_test.py --check            # every guard, then stop: nothing is forecast
    python scripts/04_final_test.py                    # THE test run, once
    python scripts/04_final_test.py --force "reason"   # again, over results/test/ (to be justified)
    python scripts/04_final_test.py --synthetic        # demo: synthetic_out/results/test/

Models: HAR-RV, HAR-IV, raw IV and the networks of final_config.yaml (the reference
GRU, the final configuration, which is also the same-information network, shown once,
and the prices-only network), each network the ensemble of its seeds, with the code of
--stage report (evaluation.py). Plus Spearman's rho between the validation and the test
ranks of the 17 sweep configurations, from their saved weights, without retraining.

Guards, all checked before anything is forecast (the script refuses to run otherwise):
- no uncommitted change anywhere in the repository (strict; only a warning with --synthetic);
- a FREEZE commit in the history of HEAD, and no change since it to the frozen files
  (only a warning with --synthetic: the demo must run in any copy of the repository);
- code_hash and data_hash equal to the fingerprints of final_config.yaml; every run used
  is ok in runs.csv and has its weights;
- no results/test/ yet, unless --force with a reason (written to manifest.yaml).

Everything is computed in memory, then written, then printed: no number is shown before
every table is saved. Outputs, aggregates only (never a daily forecast): results/test/
metrics, dm, regimes, years, seeds, strategy_monthly, spearman, spearman_summary (.csv)
and manifest.yaml.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from volforecast.baselines import fit_baselines
from volforecast.config import (
    CONFIG_DIR,
    REPO_ROOT,
    Config,
    Paths,
    RunSpec,
    Sweep,
    expand_sweep,
    get_paths,
    load_base_config,
    load_sweep,
    window_max,
)
from volforecast.dataset import PanelDataset, build_dataset, load_panel
from volforecast.evaluation import (
    NETWORKS,
    ConsistencyError,
    baseline_split_forecasts,
    check_against_runs,
    evaluate,
    network_forecasts,
    print_evaluation,
    print_spearman,
    spearman_summary,
    strategy_monthly,
    sweep_ranking,
    sweep_seed_mse,
    write_tables,
)
from volforecast.selection import FINAL_CONFIG_FILE, Groups, SelectionError, read_final_config, run_groups
from volforecast.strategy import overlap_summary
from volforecast.train import RUNS_FILE, read_runs
from volforecast.utils import code_hash, data_hash, git_commit

TEST_DIR = "test"                 # results/test/
MANIFEST_FILE = "manifest.yaml"   # how, when and from which commit the test ran
FREEZE_MARK = "FREEZE"            # the word in the message of the freeze commit
# Frozen by the FREEZE commit and read by this script: the networks evaluated, the
# configuration (strategy and Diebold-Mariano protocols), the metrics and the strategy.
# The training code is checked by code_hash.
FROZEN_PATHS = ("results/final_config.yaml", "configs", "src/volforecast/metrics.py",
                "src/volforecast/strategy.py")
SHOWN_CHANGES = 10  # uncommitted changes listed in a refusal

pd.set_option("display.width", 160)


class GuardError(RuntimeError):
    """A guard of the test refuses the run; the message says why."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the frozen models on the test split, once.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "base.yaml")
    parser.add_argument("--synthetic", action="store_true",
                        help="use the synthetic panel and synthetic_out/ (run 01 to 03 with --synthetic first)")
    parser.add_argument("--check", action="store_true", help="run every guard, then stop: no test forecast")
    parser.add_argument("--force", metavar="REASON",
                        help="run again over an existing results/test/; the reason goes to manifest.yaml")
    return parser.parse_args(argv)


# ------------------------------------------------------------ guards: git


def git(args: list[str], root: Path) -> str:
    """Run a git command in `root` and return its output."""
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout.rstrip()  # rstrip: keep the leading space of "git status" lines


def uncommitted(root: Path) -> list[str]:
    """Every uncommitted change of the repository, untracked files included; files ignored
    by .gitignore or excluded by .git/info/exclude (data/, models/...) are not changes."""
    return git(["status", "--porcelain", "--untracked-files=all"], root).splitlines()


def require_clean_repo(root: Path, synthetic: bool) -> None:
    """The test runs from a commit, so that its results can be traced (strict rule:
    the whole repository); with --synthetic, the demo, only a warning."""
    changes = uncommitted(root)
    if not changes:
        return
    listing = "\n  ".join(changes[:SHOWN_CHANGES]) + ("\n  ..." if len(changes) > SHOWN_CHANGES else "")
    if synthetic:
        print(f"WARNING: uncommitted changes (allowed with --synthetic only):\n  {listing}")
        return
    raise GuardError(f"uncommitted changes, commit them first (the test runs from a commit):\n  {listing}")


def freeze_commit(root: Path) -> str:
    """The first commit of HEAD's history whose message contains FREEZE (a later
    commit that mentions the word cannot move the reference point)."""
    commits = git(["log", f"--grep={FREEZE_MARK}", "--format=%H"], root).splitlines()
    if not commits:
        raise GuardError("no FREEZE commit in the history of HEAD: freeze the final configuration first")
    return commits[-1]  # git log lists the newest first


def require_frozen(root: Path, freeze: str, paths: tuple[str, ...] = FROZEN_PATHS) -> None:
    """No frozen file has changed between the FREEZE commit and HEAD."""
    changed = git(["diff", "--name-only", freeze, "HEAD", "--", *paths], root).splitlines()
    if changed:
        raise GuardError(f"frozen files changed since the FREEZE commit {freeze[:12]}: {changed}")


def check_freeze(root: Path, synthetic: bool) -> str:
    """The FREEZE commit, and no frozen file changed since it. Strict for the test; with
    --synthetic (the demo), a failure is only a warning, so that the demo runs in any copy
    of the repository, even one with a later change to a frozen file or a shallow history."""
    try:
        freeze = freeze_commit(root)
        require_frozen(root, freeze)
    except GuardError as err:
        if not synthetic:
            raise
        print(f"WARNING (allowed with --synthetic only): {err}")
        return "none"
    return freeze


# ------------------------------------------------------------ guards: outputs, fingerprints, runs


def require_new_output(folder: Path, force: str | None) -> None:
    """The test runs once; running it again needs --force and a reason."""
    if force is not None and not force.strip():
        raise GuardError('--force needs a reason, e.g. --force "bug in ...: fixed in commit ..."')
    if folder.exists() and force is None:
        raise GuardError(f"{folder} exists: the test runs once (--force \"reason\" to run it again)")


def require_fingerprints(final_config: dict[str, Any], panel_hash: str) -> None:
    """The training code and the data are those of the runs of final_config.yaml."""
    expected = final_config["fingerprints"]
    for name, found in (("code_hash", code_hash()), ("data_hash", panel_hash)):
        if found != expected[name]:
            raise GuardError(f"{name} is {found}, but final_config.yaml was written with {expected[name]}")


def used_run_ids(final_config: dict[str, Any], groups: Groups) -> list[str]:
    """Every run the test reads: the evaluated networks, then the sweep (Spearman), each once."""
    ids = [run_id for key in NETWORKS.values() for run_id in final_config[key]["run_ids"].values()]
    ids += [run_id for by_seed in groups.values() for run_id in by_seed.values()]
    return list(dict.fromkeys(ids))  # a dict keeps the first occurrence of each, in order


def require_runs(runs: pd.DataFrame, run_ids: list[str], models: Path) -> None:
    """Every run used is ok in runs.csv (once) and has its weights in models/."""
    if runs["run_id"].duplicated().any():
        raise GuardError("runs.csv holds the same run_id twice")
    status = runs.set_index("run_id")["status"]
    not_ok = [r for r in run_ids if status.get(r) != "ok"]
    no_weights = [r for r in run_ids if not (models / f"{r}.pt").exists()]
    if not_ok or no_weights:
        raise GuardError(f"runs missing or not ok in runs.csv: {not_ok}; runs without weights: {no_weights}")


@dataclass(frozen=True)
class Inputs:
    """What the guards checked, and what the test needs."""

    panel: pd.DataFrame
    final_config: dict[str, Any]
    runs: pd.DataFrame
    specs: list[RunSpec]
    groups: Groups
    freeze: str


def guarded_inputs(args: argparse.Namespace, cfg: Config, sweep: Sweep, paths: Paths) -> Inputs:
    """Every guard of the test, in order, before anything is forecast."""
    require_clean_repo(REPO_ROOT, args.synthetic)
    freeze = check_freeze(REPO_ROOT, args.synthetic)
    require_new_output(paths.results / TEST_DIR, args.force)
    final_config = read_final_config(paths.results / FINAL_CONFIG_FILE)
    panel = load_panel(paths.processed)
    require_fingerprints(final_config, data_hash(panel))
    specs = expand_sweep(cfg, sweep)  # the 17 configurations of the sweep (Spearman)
    groups = run_groups(specs, cfg["train"]["seeds"], final_config["fingerprints"], window_max(sweep))
    runs = read_runs(paths.results / RUNS_FILE)
    require_runs(runs, used_run_ids(final_config, groups), paths.models)
    return Inputs(panel, final_config, runs, specs, groups, freeze)


# ------------------------------------------------------------ the test


def compute_tables(ds: PanelDataset, cfg: Config, inputs: Inputs,
                   models: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Every table of the test, in memory; and the positions of "always short" (diagnostic
    of the overlaps between consecutive positions)."""
    baselines = baseline_split_forecasts(ds, fit_baselines(ds.meta, ds.splits["train"]), "test")
    networks, seeds = network_forecasts(ds, models, inputs.final_config, "test")
    forecasts = {**baselines, **networks}
    tables, always = evaluate(ds, "test", forecasts, cfg)
    per_seed = sweep_seed_mse(ds, models, inputs.specs, inputs.groups)
    check_against_runs(per_seed, inputs.runs)  # the weights read are those of the runs
    ranking = sweep_ranking(per_seed)
    tables.update(seeds=seeds, strategy_monthly=strategy_monthly(ds, "test", forecasts, cfg),
                  spearman=ranking.reset_index(), spearman_summary=spearman_summary(ranking))
    return tables, always


def manifest(ds: PanelDataset, inputs: Inputs, args: argparse.Namespace, seconds: float) -> dict[str, Any]:
    """How, when and from which commit the test ran (aggregates only)."""
    test = ds.meta.iloc[ds.splits["test"]]
    fingerprints = inputs.final_config["fingerprints"]
    return {"written_by": "scripts/04_final_test.py (the single test run)",
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": git_commit(), "freeze_commit": inputs.freeze[:12],
            "code_hash": fingerprints["code_hash"], "data_hash": fingerprints["data_hash"],
            "torch": str(torch.__version__),  # a TorchVersion: str() makes it plain text for YAML
            "threads": torch.get_num_threads(),
            "synthetic": bool(args.synthetic), "force_reason": args.force,
            "test_examples": int(len(test)), "test_assets": int(test["ticker"].nunique()),
            "test_first_date": f"{test['date'].min():%Y-%m-%d}",
            "test_last_date": f"{test['date'].max():%Y-%m-%d}",
            "seconds": round(seconds, 1)}


def write_outputs(folder: Path, tables: dict[str, pd.DataFrame], record: dict[str, Any]) -> None:
    """results/test/, written as a whole: first into test.partial/, renamed test/ at the end,
    so that a crash never leaves a half-written results/test/. An existing one (only with
    --force) is replaced: the strict rule means it was committed, so git history keeps it."""
    manifest_text = yaml.safe_dump(record, sort_keys=False, allow_unicode=True)  # fails before any write
    partial = folder.with_name(folder.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by an earlier crash: nothing was shown from it
    write_tables(partial, tables)
    (partial / MANIFEST_FILE).write_text(manifest_text, encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    partial.rename(folder)


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    cfg = load_base_config(args.config)
    sweep = load_sweep(cfg, args.config.parent / "sweep.yaml")
    paths = get_paths(cfg, synthetic=args.synthetic)
    try:
        inputs = guarded_inputs(args, cfg, sweep, paths)
    except (GuardError, SelectionError) as err:
        raise SystemExit(f"\nRefused: {err}") from None
    fp = inputs.final_config["fingerprints"]
    print(f"Every guard passed | FREEZE {inputs.freeze[:12]} | code {fp['code_hash']} | data {fp['data_hash']}"
          f" | torch {torch.__version__}, {torch.get_num_threads()} threads | git {git_commit()}", flush=True)
    if args.check:
        print("--check: stopped before any test forecast.")
        return
    ds = build_dataset(inputs.panel, cfg, window_max(sweep))
    try:
        tables, always = compute_tables(ds, cfg, inputs, paths.models)
    except ConsistencyError as err:
        raise SystemExit(f"\nStopped, nothing written: {err}") from None
    folder = paths.results / TEST_DIR
    write_outputs(folder, tables, manifest(ds, inputs, args, time.perf_counter() - start))
    print_evaluation("Test", tables, overlap_summary(always))
    print_spearman("test", tables["spearman"].set_index(["hp", "value"]), tables["spearman_summary"])
    print(f"\nWritten to {folder} in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
