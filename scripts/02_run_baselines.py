"""Baselines on the validation split: HAR-RV, HAR-IV and raw IV.

CLAUDE.md section 7, step 1. Prints aggregates only, never Bloomberg rows.
The test split is only counted: no test forecast before the FREEZE commit.

    python scripts/02_run_baselines.py              # Bloomberg data
    python scripts/02_run_baselines.py --synthetic  # demo: outputs under synthetic_out/

Outputs in <results>/: split_sizes.csv, baselines_val.csv, dm_val.csv,
har_coefficients.csv.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.baselines import (
    HAR_IV_COLUMNS,
    REFERENCE,
    baseline_forecasts,
    fit_baselines,
    validation_sigma2,
)
from volforecast.config import CONFIG_DIR, Config, get_paths, load_base_config, load_sweep, window_max
from volforecast.dataset import PanelDataset, build_dataset, load_panel, split_summary
from volforecast.metrics import Forecast, dm_vs_reference, point_metrics, r2_vs_reference
from volforecast.strategy import overlap_summary, strategy_positions, strategy_summary

pd.set_option("display.width", 160)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and evaluate the baselines on the validation split.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "base.yaml")
    parser.add_argument("--synthetic", action="store_true",
                        help="use the synthetic panel (run 01_build_dataset.py --synthetic first)")
    return parser.parse_args()


# ------------------------------------------------------------ evaluation


def validation_forecasts(ds: PanelDataset, coefs: dict[str, pd.DataFrame]) -> dict[str, Forecast]:
    """Forecasts of the 3 baselines on the validation split, on both scales."""
    rows = ds.splits["val"]
    sigma2 = validation_sigma2(ds.meta, rows, coefs)
    return baseline_forecasts(ds.meta, rows, coefs, sigma2)


def metrics_table(ds: PanelDataset, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Metrics 1 to 4 per baseline, with sigma2_val (needed later to convert test forecasts)."""
    y = ds.meta["y"].to_numpy()[ds.splits["val"]]
    ref = forecasts[REFERENCE]
    rows = {name: {"sigma2_val": f.sigma2, **point_metrics(y, f, cfg["horizon"]),
                   **r2_vs_reference(y, f, ref)}
            for name, f in forecasts.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def dm_table(ds: PanelDataset, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Metric 5: each baseline against HAR-IV."""
    rows = ds.splits["val"]
    meta, y = ds.meta.iloc[rows], ds.meta["y"].to_numpy()[rows]
    tables = [dm_vs_reference(meta, y, f, forecasts[REFERENCE], cfg["evaluation"])
              for name, f in forecasts.items() if name != REFERENCE]
    return pd.concat(tables, ignore_index=True)


def strategy_table(ds: PanelDataset, forecasts: dict[str, Forecast],
                   cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metric 6 per baseline (raw IV excluded, decision B5) plus "always short"."""
    s, rows = cfg["strategy"], ds.splits["val"]
    results = {}
    for name, f in forecasts.items():
        if name == "raw_iv":
            continue  # its yhat_mean is liv1: the signal is never true
        positions = strategy_positions(ds.meta, rows, f.mean, s["holding_days"])
        results[name] = strategy_summary(positions, s["periods_per_year"])
    always = strategy_positions(ds.meta, rows, None, s["holding_days"])
    results["always_short"] = strategy_summary(always, s["periods_per_year"])
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("model"), always


# ------------------------------------------------------------ outputs


def write_outputs(results: Path, sizes: pd.DataFrame, metrics: pd.DataFrame,
                  dm: pd.DataFrame, coefs: dict[str, pd.DataFrame]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    dates = ["first_date", "last_date", "last_target_end"]
    sizes.assign(**{c: sizes[c].dt.strftime("%Y-%m-%d") for c in dates}).to_csv(results / "split_sizes.csv")
    metrics.to_csv(results / "baselines_val.csv")
    dm.to_csv(results / "dm_val.csv", index=False)
    coef_table = pd.concat({name: c for name, c in coefs.items()}, names=["model"])
    coef_table.to_csv(results / "har_coefficients.csv")


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def print_tables(sizes: pd.DataFrame, metrics: pd.DataFrame, dm: pd.DataFrame,
                 coefs: dict[str, pd.DataFrame], overlap: dict[str, float]) -> None:
    print("Split sizes (test: counts only, no forecast before FREEZE)")
    print(sizes.to_string())
    forecast_cols = [c for c in metrics.columns if not c.startswith("strat_")]
    print("\nValidation, metrics 1-4 (r2_oos: against HAR-IV)")
    print(metrics[forecast_cols].dropna(how="all").to_string(float_format=_fmt))
    print("\nValidation, metric 6: variance premium strategy (raw IV excluded, decision B5)")
    strat = metrics.filter(like="strat_").dropna(how="all")
    print(strat.rename(columns=lambda c: c.removeprefix("strat_")).to_string(float_format=_fmt))
    print(f"\nDiebold-Mariano against {REFERENCE} (stat > 0: model better; "
          f"main test: {dm['lags'].iloc[0]} lags; per asset: Holm)")
    print(dm.drop(columns="reference").to_string(index=False, float_format=_fmt))
    print("\nHAR coefficients, median over assets")
    medians = pd.DataFrame({name: c.median() for name, c in coefs.items()})
    print(medians.reindex(["const", *HAR_IV_COLUMNS]).to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nPositions vs next position (decision B6): "
          f"overlap {overlap['share_overlap']:.1%}, exact {overlap['share_exact']:.1%}, "
          f"gap {overlap['share_gap']:.1%}; max overlap {overlap['max_overlap_days']} days, "
          f"max gap {overlap['max_gap_days']} days")


def print_stride_check(panel: pd.DataFrame, cfg: Config, w_max: int) -> None:
    """Decision B4: with train_stride > 1, HAR-IV val MSE without stride, for information only."""
    if cfg["train"]["train_stride"] == 1:
        return
    full_cfg = copy.deepcopy(cfg)
    full_cfg["train"]["train_stride"] = 1
    ds = build_dataset(panel, full_cfg, w_max)
    f = validation_forecasts(ds, fit_baselines(ds.meta, ds.splits["train"]))[REFERENCE]
    y = ds.meta["y"].to_numpy()[ds.splits["val"]]
    print(f"\n(info) HAR-IV val MSE without stride: {np.mean((y - f.med) ** 2):.4f}")


def main() -> None:
    args = parse_args()
    cfg = load_base_config(args.config)
    w_max = window_max(load_sweep(cfg, args.config.parent / "sweep.yaml"))
    paths = get_paths(cfg, synthetic=args.synthetic)
    panel = load_panel(paths.processed)
    ds = build_dataset(panel, cfg, w_max)
    coefs = fit_baselines(ds.meta, ds.splits["train"])
    forecasts = validation_forecasts(ds, coefs)  # validation only
    strategy, always_short = strategy_table(ds, forecasts, cfg)
    metrics = (metrics_table(ds, forecasts, cfg)
               .join(strategy.add_prefix("strat_"), how="outer")
               .reindex([*forecasts, "always_short"])
               .astype({"n": "Int64", "strat_months": "Int64", "strat_positions": "Int64"}))
    dm = dm_table(ds, forecasts, cfg)
    sizes = split_summary(ds)
    write_outputs(paths.results, sizes, metrics, dm, coefs)
    print_tables(sizes, metrics, dm, coefs, overlap_summary(always_short))
    print_stride_check(panel, cfg, w_max)
    print(f"\nOutputs written to {paths.results}")


if __name__ == "__main__":
    main()
