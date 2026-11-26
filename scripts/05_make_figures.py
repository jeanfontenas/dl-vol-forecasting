"""Every figure of the project, from results/ only (no panel, no training).

    python scripts/05_make_figures.py              # results/figures/*.png
    python scripts/05_make_figures.py --synthetic  # synthetic_out/results/figures/

Validation figures: the 6 hyperparameter figures of the sweep (one common scale,
info=prices as an arrow) and the 2x2 table of question 1. They need runs.csv,
final_config.yaml and results/validation/ (03_run_sweep.py --stage report).

Test figures: the 2x2 table, the validation-vs-test scatter with Spearman's rho, R2
against HAR-IV by year and by regime, the cumulative P&L of the strategy. They need
results/test/ (04_final_test.py); without it, only the validation figures are made.

The drawing code is in volforecast/figures.py, shared with notebook 02. Aggregates only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from matplotlib.figure import Figure

from volforecast.baselines import REFERENCE
from volforecast.config import CONFIG_DIR, Config, Sweep, expand_sweep, get_paths, load_base_config, load_sweep, window_max
from volforecast.figures import (
    pnl_figure,
    regimes_figure,
    sweep_figures,
    two_by_two_figure,
    two_by_two_table,
    val_test_figure,
    years_figure,
)
from volforecast.selection import FINAL_CONFIG_FILE, SelectionError, hp_table, read_final_config, run_groups, summarize
from volforecast.train import RUNS_FILE, read_runs
from volforecast.utils import code_hash

FIGURES_DIR = "figures"        # results/figures/
VALIDATION_DIR = "validation"  # written by 03_run_sweep.py --stage report
TEST_DIR = "test"              # written by 04_final_test.py
MANIFEST_FILE = "manifest.yaml"
DPI = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw every figure from the tables of results/.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "base.yaml")
    parser.add_argument("--synthetic", action="store_true", help="read and write under synthetic_out/")
    return parser.parse_args()


def read_metrics(folder: Path) -> pd.DataFrame:
    """metrics.csv of one split, one row per model."""
    return pd.read_csv(folder / "metrics.csv", index_col="model")


# ------------------------------------------------------------ validation figures


def warn_if_code_changed(runs_code_hash: str) -> None:
    """The figures read the recorded results: a training code that differs from the one of
    the runs (even by a comment) is reported, not refused."""
    if code_hash() != runs_code_hash:
        print(f"WARNING: code_hash is {code_hash()}, the runs were made with {runs_code_hash}: "
              "the figures show the recorded results of those runs")


def sweep_tables(cfg: Config, sweep: Sweep, results: Path, final_config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """The decision rule for each hyperparameter (selection.hp_table), from runs.csv. The
    run_ids are recomputed with the fingerprints of final_config.yaml: neither the panel nor
    the training code is needed."""
    fingerprints = final_config["fingerprints"]
    warn_if_code_changed(fingerprints["code_hash"])
    groups = run_groups(expand_sweep(cfg, sweep), cfg["train"]["seeds"], fingerprints, window_max(sweep))
    summary = summarize(read_runs(results / RUNS_FILE), groups)
    return {hp: hp_table(summary, sweep, cfg, hp) for hp in sweep}


def validation_figures(cfg: Config, sweep: Sweep, results: Path, final_config: dict[str, Any]) -> dict[str, Figure]:
    """The 6 hyperparameter figures and the 2x2 table, on the validation split."""
    metrics = read_metrics(results / VALIDATION_DIR)
    har_iv = float(metrics.loc[REFERENCE, "mse_log"])
    tables = sweep_tables(cfg, sweep, results, final_config)
    figures = {f"sweep_{hp}": fig for hp, fig in sweep_figures(tables, har_iv).items()}
    figures["two_by_two_val"] = two_by_two_figure(two_by_two_table(metrics),
                                                  "Question 1, validation 2016–2019: MSE in log")
    return figures


# ------------------------------------------------------------ test figures


def period_of_test(folder: Path) -> tuple[str, str]:
    """("test 2020–2026", last forecast date) from the manifest of the test run."""
    with open(folder / MANIFEST_FILE, encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    first, last = manifest["test_first_date"], manifest["test_last_date"]
    return f"test {first[:4]}–{last[:4]}", last


def figures_of_test(results: Path, final_config: dict[str, Any]) -> dict[str, Figure]:
    """The figures of the test run (results/test/)."""
    folder = results / TEST_DIR
    period, last_date = period_of_test(folder)
    metrics = read_metrics(folder)
    har_iv = (float(read_metrics(results / VALIDATION_DIR).loc[REFERENCE, "mse_log"]),
              float(metrics.loc[REFERENCE, "mse_log"]))
    ranking = pd.read_csv(folder / "spearman.csv", dtype={"hp": str, "value": str}).set_index(["hp", "value"])
    summary = pd.read_csv(folder / "spearman_summary.csv", index_col="subset")
    final = (final_config["final"]["hp"], str(final_config["final"]["value"]))
    return {
        "two_by_two_test": two_by_two_figure(two_by_two_table(metrics), f"Question 1, {period}: MSE in log"),
        "val_vs_test": val_test_figure(ranking, summary, har_iv, final,
                                       f"Sweep configurations: validation 2016–2019 vs {period}"),
        "test_years": years_figure(pd.read_csv(folder / "years.csv", dtype={"subset": str}),
                                   f"R² against HAR-IV by year, {period}", last_date=last_date),
        "test_regimes": regimes_figure(pd.read_csv(folder / "regimes.csv"),
                                       f"R² against HAR-IV in and out of the top 10 % of days, {period}"),
        "test_strategy_pnl": pnl_figure(pd.read_csv(folder / "strategy_monthly.csv", index_col="month"),
                                        f"Variance premium strategy, cumulative P&L, {period}"),
    }


# ------------------------------------------------------------ main


def save(figures: dict[str, Figure], folder: Path) -> None:
    """One PNG per figure, on a white background."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(folder / f"{name}.png", dpi=DPI, facecolor="white")
        print(f"  {folder / name}.png")


def main() -> None:
    args = parse_args()
    cfg = load_base_config(args.config)
    sweep = load_sweep(cfg, args.config.parent / "sweep.yaml")
    results = get_paths(cfg, synthetic=args.synthetic).results
    try:
        final_config = read_final_config(results / FINAL_CONFIG_FILE)
    except SelectionError as err:
        raise SystemExit(str(err)) from None
    figures = validation_figures(cfg, sweep, results, final_config)
    if (results / TEST_DIR).exists():
        figures.update(figures_of_test(results, final_config))
    else:
        print(f"{results / TEST_DIR} not found: validation figures only (run 04_final_test.py first)")
    save(figures, results / FIGURES_DIR)
    print(f"{len(figures)} figures written to {results / FIGURES_DIR}")


if __name__ == "__main__":
    main()
