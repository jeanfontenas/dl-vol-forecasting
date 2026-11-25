"""One-at-a-time sweep: 17 configurations x 3 seeds, resumable (CLAUDE.md section 7).

    python scripts/03_run_sweep.py --only reference   # phase 3: the reference GRU, 3 seeds
    python scripts/03_run_sweep.py                    # phase 4: the whole sweep (one night)
    python scripts/03_run_sweep.py --benchmark        # seconds per epoch of each configuration
    python scripts/03_run_sweep.py --synthetic ...    # demo: outputs under synthetic_out/

A run whose run_id is already in runs.csv is skipped, so an interrupted sweep
resumes where it stopped. Validation only: runs.csv has no test column.
Prints aggregates only, never Bloomberg rows.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from volforecast.baselines import REFERENCE, baseline_forecasts, fit_baselines, validation_sigma2
from volforecast.config import (
    CONFIG_DIR,
    RunSpec,
    expand_sweep,
    get_paths,
    load_base_config,
    load_sweep,
    window_max,
)
from volforecast.dataset import PanelDataset, build_dataset, load_panel
from volforecast.metrics import SCALE_OF_LOSS, Forecast, make_forecast, point_metrics
from volforecast.train import RUNS_FILE, RunContext, predict_saved, read_runs, run_one, train_model
from volforecast.utils import code_hash, data_hash, git_commit, git_dirty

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
    return parser.parse_args()


def select_specs(specs: list[RunSpec], only: list[str] | None) -> list[RunSpec]:
    """The configurations of the hyperparameters named in --only (all without it)."""
    if not only:
        return specs
    known = {s.hp for s in specs}
    if set(only) - known:
        raise SystemExit(f"--only: unknown {sorted(set(only) - known)}; choose among {sorted(known)}")
    return [s for s in specs if s.hp in only]


# ------------------------------------------------------------ benchmark (decision D5)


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


def main() -> None:
    args = parse_args()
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
    print(f"{len(specs)} configurations x {len(cfg['train']['seeds'])} seeds | "
          f"train_stride {cfg['train']['train_stride']} | code {ctx.code_hash} | data {ctx.data_hash}")
    # reproducibility check: same torch and same number of threads give the same runs
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads | git {ctx.git_commit}", flush=True)
    run_ids = run_all(ctx, specs, cfg["train"]["seeds"])
    report(ctx, run_ids, cfg["horizon"])


if __name__ == "__main__":
    main()
