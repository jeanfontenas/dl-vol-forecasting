"""One-at-a-time sweep, then the decisions that lead to the final configuration, resumable.

    python scripts/03_run_sweep.py                         # the sweep: 17 configurations x 3 seeds
    python scripts/03_run_sweep.py --only reference        # the reference GRU only
    python scripts/03_run_sweep.py --benchmark             # seconds per epoch of each configuration
    python scripts/03_run_sweep.py --stage combination     # decision rule, combination if >= 2 winners
    python scripts/03_run_sweep.py --stage prices_only     # prices-only and same-information networks, final_config.yaml
    python scripts/03_run_sweep.py --stage report          # the 6 metrics on validation, results/validation/
    python scripts/03_run_sweep.py --stage ... --dry-run   # print the decisions, train nothing
    python scripts/03_run_sweep.py --synthetic ...         # demo: outputs under synthetic_out/

A run whose run_id is already in runs.csv is skipped, so an interrupted stage
resumes where it stopped, and a configuration already trained by the sweep is
reused by the later stages. The decisions come from selection.py. Validation
only: runs.csv has no test column. Prints aggregates only, never Bloomberg rows.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from volforecast.baselines import REFERENCE, baseline_forecasts, fit_baselines, validation_sigma2
from volforecast.config import (
    CONFIG_DIR,
    Config,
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
    baseline_split_forecasts,
    evaluate,
    evaluated_networks,
    network_forecasts,
    print_evaluation,
    write_tables,
)
from volforecast.metrics import SCALE_OF_LOSS, Forecast, make_forecast, point_metrics
from volforecast.selection import (
    FINAL_CONFIG_FILE,
    REFERENCE_KEY,
    Choice,
    Groups,
    Key,
    SelectionError,
    combination_spec,
    final_choice,
    final_config_record,
    group_row,
    prices_only_specs,
    prices_only_window,
    read_final_config,
    require_usable,
    same_info_spec,
    summarize,
    winners,
    write_final_config,
)
from volforecast.train import (
    RUNS_FILE,
    RunContext,
    make_run_id,
    predict_saved,
    read_runs,
    run_one,
    train_model,
)
from volforecast.strategy import overlap_summary
from volforecast.utils import code_hash, data_hash, git_commit, git_dirty

STAGES = ("sweep", "combination", "prices_only", "report")
VALIDATION_DIR = "validation"  # results/validation/: the tables of --stage report

pd.set_option("display.width", 160)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the sweep configurations (validation only).")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "base.yaml")
    parser.add_argument("--synthetic", action="store_true",
                        help="use the synthetic panel (run 01_build_dataset.py --synthetic first)")
    parser.add_argument("--only", nargs="+", metavar="HP",
                        help="keep these hyperparameters; 'reference' is the reference configuration")
    parser.add_argument("--benchmark", action="store_true",
                        help="train each configuration a few epochs and print the seconds per epoch "
                             "(nothing written to runs.csv)")
    parser.add_argument("--benchmark-epochs", type=int, default=2)
    parser.add_argument("--stage", choices=STAGES, default="sweep",
                        help="sweep (default), combination (decision rule, then combination), prices_only "
                             "(prices-only and same-information networks), "
                             "report (the 6 metrics on the validation split)")
    parser.add_argument("--dry-run", action="store_true",
                        help="with --stage combination or prices_only: print the decisions, train nothing")
    return parser.parse_args()


def check_options(args: argparse.Namespace) -> None:
    """--only and --benchmark belong to the sweep stage, --dry-run to the later stages."""
    if args.stage != "sweep" and (args.only or args.benchmark):
        raise SystemExit("--only and --benchmark apply to --stage sweep only")
    if args.dry_run and args.stage in ("sweep", "report"):
        raise SystemExit("--dry-run applies to --stage combination and prices_only only")


def select_specs(specs: list[RunSpec], only: list[str] | None) -> list[RunSpec]:
    """The configurations of the hyperparameters named in --only (all without it)."""
    if not only:
        return specs
    known = {s.hp for s in specs}
    if set(only) - known:
        raise SystemExit(f"--only: unknown {sorted(set(only) - known)}; choose among {sorted(known)}")
    return [s for s in specs if s.hp in only]


# ------------------------------------------------------------ benchmark (compute budget)


def run_benchmark(ds: PanelDataset, specs: list[RunSpec], epochs: int, results: Path) -> None:
    """Seconds per epoch of each configuration (all its networks), seed 0; nothing logged."""
    warm_up = copy.deepcopy(specs[0].config)
    warm_up["train"]["max_epochs"] = 1
    train_model(ds, warm_up, seed=0)  # untimed: the first epoch of a session pays PyTorch's start-up
    rows = []
    for spec in specs:
        cfg = copy.deepcopy(spec.config)
        cfg["train"]["max_epochs"] = epochs  # patience 10 > epochs: exactly `epochs` epochs
        run = train_model(ds, cfg, seed=0)
        per_epoch = sum(np.mean([e["seconds"] for e in c]) for c in run.curves.values())
        rows.append({"hp": spec.hp, "value": spec.value, "networks": len(run.curves),
                     "seconds_per_epoch": per_epoch})
        print(f"  {spec.hp:>14s} = {spec.value:<12s} {per_epoch:7.1f} s/epoch", flush=True)
    table = pd.DataFrame(rows)
    table["vs_reference"] = table["seconds_per_epoch"] / table["seconds_per_epoch"].iloc[0]
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "benchmark.csv", index=False)
    print(f"\n{table.to_string(index=False, float_format=lambda x: f'{x:.2f}')}")
    print(f"\nWritten to {results / 'benchmark.csv'}")


# ------------------------------------------------------------ sweep


def run_all(ctx: RunContext, specs: list[RunSpec], seeds: list[int]) -> list[str]:
    """Every (configuration, seed), skipping those already done; returns their run_ids."""
    run_ids = []
    for i, spec in enumerate(specs, start=1):
        for seed in seeds:
            run_id, row = run_one(ctx, spec, seed)
            run_ids.append(run_id)
            head = f"[{i}/{len(specs)}] {spec.hp}={spec.value} seed {seed}:"
            if row is None:
                print(f"{head} already in {RUNS_FILE}, skipped", flush=True)
            elif row["status"] == "failed":
                print(f"{head} FAILED ({row['error']})", flush=True)
            else:
                print(f"{head} val MSE log {row['val_mse_log']:.4f}, best epoch "
                      f"{row['best_epoch']:.0f}/{row['epochs_run']:.0f}, "
                      f"{row['seconds'] / 60:.1f} min", flush=True)
    return run_ids


# ------------------------------------------------------------ report (validation only)


def har_iv_validation(ds: PanelDataset, horizon: int) -> tuple[dict[str, float], Forecast]:
    """Metrics 1-3 of HAR-IV on the validation split, refitted on this dataset's train split."""
    rows = ds.splits["val"]
    coefs = fit_baselines(ds.meta, ds.splits["train"])
    f = baseline_forecasts(ds.meta, rows, coefs, validation_sigma2(ds.meta, rows, coefs))[REFERENCE]
    return point_metrics(ds.meta["y"].to_numpy()[rows], f, horizon), f


def summary_table(runs: pd.DataFrame, har_iv: dict[str, float]) -> pd.DataFrame:
    """Per configuration: mean and std over the seeds of the validation metrics, R2 vs HAR-IV."""
    ok = runs[runs["status"] == "ok"]
    table = ok.groupby(["hp", "value"], sort=False).agg(
        seeds=("seed", "count"), val_mse_log=("val_mse_log", "mean"), std=("val_mse_log", "std"),
        val_qlike=("val_qlike", "mean"), val_mae_vol=("val_mae_vol", "mean"),
        best_epoch=("best_epoch", "mean"), epochs_run=("epochs_run", "mean"),
        minutes=("seconds", lambda s: s.mean() / 60))
    table["r2_oos_mse_log"] = 1 - table["val_mse_log"] / har_iv["mse_log"]
    table["r2_oos_qlike"] = 1 - table["val_qlike"] / har_iv["qlike"]
    return table


def reference_correlation(ctx: RunContext, runs: pd.DataFrame, har: Forecast) -> pd.Series:
    """Correlation, on the validation split, of each reference seed's forecast with HAR-IV's."""
    ref = runs[(runs["hp"] == "reference") & (runs["status"] == "ok")]
    corr = {}
    for _, r in ref.iterrows():
        yhat = predict_saved(ctx.ds, ctx.models / f"{r['run_id']}.pt", "val")
        med = make_forecast("ref", yhat, SCALE_OF_LOSS[r["loss"]], r["sigma2_val"]).med
        corr[int(r["seed"])] = float(np.corrcoef(med, har.med)[0, 1])
    return pd.Series(corr, name="corr_with_har_iv").rename_axis("seed")


def report(ctx: RunContext, run_ids: list[str], horizon: int) -> None:
    """Validation table of this sweep's runs against HAR-IV; failed runs listed."""
    runs = read_runs(ctx.results / RUNS_FILE)
    runs = runs[runs["run_id"].isin(run_ids)]
    har_metrics, har = har_iv_validation(ctx.ds, horizon)
    print(f"\nValidation (mean over seeds; std = between seeds). HAR-IV: MSE log "
          f"{har_metrics['mse_log']:.4f}, QLIKE {har_metrics['qlike']:.4f}, "
          f"MAE vol {har_metrics['mae_vol']:.3f}")
    print(summary_table(runs, har_metrics).to_string(float_format=lambda x: f"{x:.4f}"))
    failed = runs[runs["status"] == "failed"]
    for _, r in failed.iterrows():
        print(f"FAILED: {r['hp']}={r['value']} seed {r['seed']}: {r['error']}")
    if (runs["hp"] == "reference").any():
        corr = reference_correlation(ctx, runs, har)
        print(f"\nReference GRU vs HAR-IV, correlation of the validation forecasts: "
              f"{', '.join(f'seed {s}: {c:.4f}' for s, c in corr.items())}")


# ------------------------------------------------------------ decision rule, combination, prices-only network


def group_ids(ctx: RunContext, specs: list[RunSpec], seeds: list[int]) -> Groups:
    """run_id of every (configuration, seed), recomputed from the configuration: a run already
    trained by the sweep is found again whatever its hp and value labels."""
    return {(s.hp, s.value): {seed: make_run_id(s.config, seed, ctx.data_hash, ctx.code_hash, ctx.ds.w_max)
                              for seed in seeds} for s in specs}


def summarize_specs(ctx: RunContext, specs: list[RunSpec], seeds: list[int]) -> tuple[pd.DataFrame, Groups]:
    """Validation summary of these configurations, read from runs.csv."""
    groups = group_ids(ctx, specs, seeds)
    return summarize(read_runs(ctx.results / RUNS_FILE), groups), groups


def print_summary(title: str, table: pd.DataFrame) -> None:
    """Seeds ok, failed and missing; mean and std (ddof=1) of the validation MSE log."""
    print(f"\n{title}")
    columns = ["ok", "failed", "missing", "mean", "std"]
    print(table[columns].to_string(float_format=lambda x: f"{x:.4f}") if len(table) else "  (none)")


@dataclass(frozen=True)
class Decision:
    """Decision rule and combination, read from runs.csv: the reference, the final configuration,
    the tables."""

    reference: Choice
    final: Choice
    reason: str
    tables: dict[str, pd.DataFrame]


def decide_final(ctx: RunContext, cfg: Config, sweep: Sweep, seeds: list[int]) -> Decision:
    """Decision rule and combination; with at least 2 winning values, the combination must be
    trained already."""
    specs = {(s.hp, s.value): s for s in expand_sweep(cfg, sweep)}
    summary, groups = summarize_specs(ctx, list(specs.values()), seeds)
    tables = {"sweep": summary, "winners": winners(summary)}
    combination = None
    if len(tables["winners"]) >= 2:
        spec = combination_spec(cfg, sweep, tables["winners"])
        tables["combination"], more = summarize_specs(ctx, [spec], seeds)
        specs[(spec.hp, spec.value)] = spec
        groups.update(more)
        combination = tables["combination"].iloc[0]
    key, reason = final_choice(summary, tables["winners"], combination)
    every = pd.concat([t for name, t in tables.items() if name != "winners"])

    def choice(k: Key) -> Choice:  # a function defined inside another one, to share its variables
        return Choice(specs[k], groups[k], group_row(every, k))

    return Decision(choice(REFERENCE_KEY), choice(key), reason, tables)


def print_decision(d: Decision) -> None:
    """The final configuration, why it was chosen, and its validation MSE log."""
    s = d.final.summary
    print(f"\nFinal configuration: {d.final.spec.hp}={d.final.spec.value} ({d.reason}); "
          f"val MSE log {s['mean']:.4f} +/- {s['std']:.4f}", flush=True)


def stage_combination(ctx: RunContext, cfg: Config, sweep: Sweep, seeds: list[int], dry_run: bool) -> None:
    """Winning values of the decision rule, then their combination if at least 2 values win."""
    summary, _ = summarize_specs(ctx, expand_sweep(cfg, sweep), seeds)
    print_summary("Sweep, validation MSE log over the seeds", summary)
    win = winners(summary)
    print_summary("Winning values (decision rule), best first", win)
    if len(win) < 2:
        print("\nFewer than 2 winning values: no combination to train.")
    else:
        spec = combination_spec(cfg, sweep, win)
        print(f"\nCombination of the winning values: {spec.value}", flush=True)
        if dry_run:
            return
        run_all(ctx, [spec], seeds)
    print_decision(decide_final(ctx, cfg, sweep, seeds))


def stage_prices_only(ctx: RunContext, cfg: Config, sweep: Sweep, seeds: list[int], dry_run: bool) -> None:
    """The final configuration with info=prices at every window (prices-only network), and with
    HAR-IV's information (info=prices_iv1m, same-information network); then writes
    final_config.yaml."""
    decision = decide_final(ctx, cfg, sweep, seeds)
    print_decision(decision)
    prices = {(s.hp, s.value): s for s in prices_only_specs(decision.final.spec, sweep)}
    same = same_info_spec(decision.final.spec)
    if not dry_run:
        run_all(ctx, [*prices.values(), same], seeds)  # runs already in runs.csv are skipped
    table, groups = summarize_specs(ctx, list(prices.values()), seeds)
    print_summary("Prices-only windows (missing = still to train)", table)
    same_table, same_groups = summarize_specs(ctx, [same], seeds)
    print_summary("Same information as HAR-IV, info=prices_iv1m", same_table)
    if dry_run:
        return
    key, same_key = prices_only_window(table), (same.hp, same.value)
    require_usable(group_row(same_table, same_key), "same-information network")
    networks = {"reference": decision.reference,
                "prices_only": Choice(prices[key], groups[key], group_row(table, key)),
                "same_info": Choice(same, same_groups[same_key], group_row(same_table, same_key))}
    fingerprints = {"code_hash": ctx.code_hash, "data_hash": ctx.data_hash, "git_commit": ctx.git_commit}
    record = final_config_record(decision.final, decision.reason, networks,
                                 {**decision.tables, "prices_only": table, "same_info": same_table},
                                 fingerprints)
    write_final_config(ctx.results / FINAL_CONFIG_FILE, record)
    print(f"\nPrices-only window: {key[1]}. Written to {ctx.results / FINAL_CONFIG_FILE}")


# ------------------------------------------------------------ report on the validation split


def stage_report(ctx: RunContext, cfg: Config) -> None:
    """The 6 metrics on the validation split for the models of the test, each network being the
    ensemble of its seeds; writes results/validation/*.csv. Validation only."""
    final_config = read_final_config(ctx.results / FINAL_CONFIG_FILE)
    kept = evaluated_networks(final_config)
    for name in NETWORKS:
        if name not in kept:
            twin = next(k for k, r in kept.items() if r["run_ids"] == final_config[NETWORKS[name]]["run_ids"])
            print(f"{name}: same runs as {twin}, shown once")
    baselines = baseline_split_forecasts(ctx.ds, fit_baselines(ctx.ds.meta, ctx.ds.splits["train"]), "val")
    networks, seeds = network_forecasts(ctx.ds, ctx.models, final_config, "val")
    tables, always = evaluate(ctx.ds, "val", {**baselines, **networks}, cfg)
    tables["seeds"] = seeds
    write_tables(ctx.results / VALIDATION_DIR, tables)
    print_evaluation("Validation", tables, overlap_summary(always))
    print(f"\nWritten to {ctx.results / VALIDATION_DIR}")


# ------------------------------------------------------------ main


def run_stage(ctx: RunContext, args: argparse.Namespace, cfg: Config, sweep: Sweep,
              specs: list[RunSpec]) -> None:
    """Run the chosen stage; a decision the rule cannot take stops with a plain message."""
    seeds = cfg["train"]["seeds"]
    try:
        if args.stage == "sweep":
            report(ctx, run_all(ctx, specs, seeds), cfg["horizon"])
        elif args.stage == "combination":
            stage_combination(ctx, cfg, sweep, seeds, args.dry_run)
        elif args.stage == "prices_only":
            stage_prices_only(ctx, cfg, sweep, seeds, args.dry_run)
        else:
            stage_report(ctx, cfg)
    except SelectionError as err:
        raise SystemExit(f"\nCannot decide: {err}") from None


def main() -> None:
    args = parse_args()
    check_options(args)
    cfg = load_base_config(args.config)
    sweep = load_sweep(cfg, args.config.parent / "sweep.yaml")
    paths = get_paths(cfg, synthetic=args.synthetic)
    panel = load_panel(paths.processed)
    ds = build_dataset(panel, cfg, window_max(sweep))
    specs = select_specs(expand_sweep(cfg, sweep), args.only)
    if git_dirty():
        print("WARNING: uncommitted changes in src/, configs/ or scripts/ (git_commit will end with -dirty)")
    if args.benchmark:
        run_benchmark(ds, specs, args.benchmark_epochs, paths.results)
        return
    ctx = RunContext(ds, data_hash(panel), code_hash(), git_commit(), paths.results, paths.models)
    what = (f"{len(specs)} configurations x {len(cfg['train']['seeds'])} seeds" if args.stage == "sweep"
            else f"stage {args.stage}" + (" (dry run)" if args.dry_run else ""))
    print(f"{what} | train_stride {cfg['train']['train_stride']} | code {ctx.code_hash} | data {ctx.data_hash}")
    # reproducibility check: same torch and same number of threads give the same runs
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads | git {ctx.git_commit}", flush=True)
    run_stage(ctx, args, cfg, sweep, specs)


if __name__ == "__main__":
    main()
