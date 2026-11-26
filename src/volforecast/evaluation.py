"""The 6 metrics of a set of forecasts on one split (CLAUDE.md sections 7 and 8).

The same code evaluates the validation split (03_run_sweep.py --stage report)
and, once, the test split (04_final_test.py). It trains nothing, so it is left
out of code_hash (decision E5). Every table holds aggregates only.

- Networks (decision F1): each one is the ensemble of its seeds, i.e. the mean
  of their forecasts; a line per network also gives the MSE of each seed.
- Regimes (decision C5): per asset, the 10 % of days with the highest y (main
  table) or the highest IV of the day, liv1 (complement, known at t).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volforecast.baselines import REFERENCE, baseline_forecasts, validation_sigma2
from volforecast.config import Config
from volforecast.dataset import PanelDataset
from volforecast.metrics import (
    SCALE_OF_LOSS,
    Forecast,
    dm_vs_reference,
    make_forecast,
    point_metrics,
    r2_vs_reference,
    residual_variance,
    se_log,
)
from volforecast.strategy import strategy_positions, strategy_summary
from volforecast.train import predict_saved

NO_STRATEGY = ("raw_iv",)  # decision B5: its yhat_mean is liv1, the signal is never true
REGIME_SHARE = 0.10        # decision C5: the 10 % of days with the highest value, per asset
REGIME_COLUMNS = ("y", "liv1")  # sorted on the outcome (main), on the IV of the day (complement)
# Networks of final_config.yaml, under their name in the tables (section 7, step 9, decision B7)
NETWORKS = {"gru_reference": "reference", "final": "final", "prices_only": "prices_only",
            "same_info": "same_info"}


# ------------------------------------------------------------ forecasts


def split_target(ds: PanelDataset, split: str) -> np.ndarray:
    """y of the examples of one split, in the order of ds.splits[split]."""
    return ds.meta["y"].to_numpy()[ds.splits[split]]


def baseline_split_forecasts(ds: PanelDataset, coefs: dict[str, pd.DataFrame],
                             split: str) -> dict[str, Forecast]:
    """HAR-RV, HAR-IV and raw IV on one split: fitted on train, sigma2 from the validation split."""
    sigma2 = validation_sigma2(ds.meta, ds.splits["val"], coefs)
    return baseline_forecasts(ds.meta, ds.splits[split], coefs, sigma2)


def seed_predictions(ds: PanelDataset, models: Path, run_ids: dict[int, str],
                     split: str) -> np.ndarray:
    """y_hat of each seed on one split, from its saved weights: shape (seeds, examples)."""
    return np.stack([predict_saved(ds, models / f"{run_id}.pt", split) for run_id in run_ids.values()])


def ensemble_forecast(name: str, loss: str, y_val: np.ndarray, val_preds: np.ndarray,
                      preds: np.ndarray) -> Forecast:
    """Decision F1: the mean y_hat of the seeds, on the scale of the training loss; its sigma2
    is the variance of the ensemble's residuals on the validation split (section 8)."""
    sigma2 = residual_variance(y_val, val_preds.mean(axis=0))
    return make_forecast(name, preds.mean(axis=0), SCALE_OF_LOSS[loss], sigma2)


def seed_mse(name: str, loss: str, y_val: np.ndarray, y: np.ndarray, val_preds: np.ndarray,
             preds: np.ndarray) -> dict[str, Any]:
    """Robustness line of decision F1: MSE in log of each seed alone, mean and std (ddof=1)."""
    scale = SCALE_OF_LOSS[loss]
    mse = [float(np.mean(se_log(y, make_forecast(name, p, scale, residual_variance(y_val, v)).med)))
           for v, p in zip(val_preds, preds)]
    return {"model": name, "seeds": len(mse), "mse_log_mean": float(np.mean(mse)),
            "mse_log_std": float(np.std(mse, ddof=1)), "mse_log_min": min(mse), "mse_log_max": max(mse)}


def evaluated_networks(final_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The networks of final_config.yaml under their table name; a network whose runs are
    those of an earlier one is not repeated (e.g. same_info = final, decision B7)."""
    kept: dict[str, dict[str, Any]] = {}
    for name, key in NETWORKS.items():
        record = final_config[key]
        if all(record["run_ids"] != other["run_ids"] for other in kept.values()):
            kept[name] = record
    return kept


def network_forecasts(ds: PanelDataset, models: Path, final_config: dict[str, Any],
                      split: str) -> tuple[dict[str, Forecast], pd.DataFrame]:
    """Ensemble forecasts of the evaluated networks on one split, and their per-seed MSE."""
    y_val, y = split_target(ds, "val"), split_target(ds, split)
    forecasts, seeds = {}, []
    for name, record in evaluated_networks(final_config).items():
        loss = record["model"]["loss"]
        val_preds = seed_predictions(ds, models, record["run_ids"], "val")
        preds = val_preds if split == "val" else seed_predictions(ds, models, record["run_ids"], split)
        forecasts[name] = ensemble_forecast(name, loss, y_val, val_preds, preds)
        seeds.append(seed_mse(name, loss, y_val, y, val_preds, preds))
    return forecasts, pd.DataFrame(seeds).set_index("model")


# ------------------------------------------------------------ metrics 1 to 6


def metrics_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Metrics 1 to 4 per model, with sigma2_val (needed to convert the test forecasts)."""
    y, ref = split_target(ds, split), forecasts[REFERENCE]
    rows = {name: {"sigma2_val": f.sigma2, **point_metrics(y, f, cfg["horizon"]),
                   **r2_vs_reference(y, f, ref)}
            for name, f in forecasts.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def dm_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Metric 5: each model against HAR-IV."""
    rows = ds.splits[split]
    meta, y = ds.meta.iloc[rows], split_target(ds, split)
    tables = [dm_vs_reference(meta, y, f, forecasts[REFERENCE], cfg["evaluation"])
              for name, f in forecasts.items() if name != REFERENCE]
    return pd.concat(tables, ignore_index=True)


def strategy_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast],
                   cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metric 6 per model (raw IV excluded, decision B5) plus "always short", and the
    positions of "always short" (for the overlap diagnostic of decision B6)."""
    s, rows = cfg["strategy"], ds.splits[split]
    results = {}
    for name, f in forecasts.items():
        if name not in NO_STRATEGY:
            positions = strategy_positions(ds.meta, rows, f.mean, s["holding_days"])
            results[name] = strategy_summary(positions, s["periods_per_year"])
    always = strategy_positions(ds.meta, rows, None, s["holding_days"])
    results["always_short"] = strategy_summary(always, s["periods_per_year"])
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("model"), always


def summary_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast],
                  cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics 1 to 4 and 6 in one table (strategy columns prefixed strat_), one row per
    model plus "always short"; and the positions of "always short"."""
    strategy, always = strategy_table(ds, split, forecasts, cfg)
    table = (metrics_table(ds, split, forecasts, cfg)
             .join(strategy.add_prefix("strat_"), how="outer")
             .reindex([*forecasts, "always_short"])
             .astype({"n": "Int64", "strat_months": "Int64", "strat_positions": "Int64"}))
    return table, always


# ------------------------------------------------------------ regimes and years (step 10)


def regime_mask(meta: pd.DataFrame, column: str, share: float = REGIME_SHARE) -> np.ndarray:
    """Decision C5: True where `column` reaches its asset's (1 - share) quantile on these
    examples, i.e. about `share` of the days of every asset (not a common threshold)."""
    values = meta[column]
    threshold = values.groupby(meta["ticker"]).transform(lambda s: s.quantile(1 - share))
    return (values >= threshold).to_numpy()


def subset_table(y: np.ndarray, forecasts: dict[str, Forecast], masks: dict[str, np.ndarray],
                 horizon: int) -> pd.DataFrame:
    """Metrics 1 to 4 of every model on each subset of the examples (a regime, a year)."""
    rows = []
    for label, mask in masks.items():
        ref = replace(forecasts[REFERENCE], med=forecasts[REFERENCE].med[mask],
                      mean=forecasts[REFERENCE].mean[mask])
        for name, f in forecasts.items():
            part = replace(f, med=f.med[mask], mean=f.mean[mask])  # same forecast, fewer examples
            rows.append({"subset": label, "model": name, **point_metrics(y[mask], part, horizon),
                         **r2_vs_reference(y[mask], part, ref)})
    return pd.DataFrame(rows)


def regime_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Step 10 (decision C5): in and out of the 10 % regime, sorted on y, then on liv1."""
    meta = ds.meta.iloc[ds.splits[split]]
    masks = {}
    for column in REGIME_COLUMNS:
        high = regime_mask(meta, column)
        masks[f"high_{column}"], masks[f"other_{column}"] = high, ~high
    return subset_table(split_target(ds, split), forecasts, masks, cfg["horizon"])


def year_table(ds: PanelDataset, split: str, forecasts: dict[str, Forecast], cfg: Config) -> pd.DataFrame:
    """Step 10: metrics 1 to 4 per calendar year of the forecast date."""
    years = ds.meta["date"].dt.year.to_numpy()[ds.splits[split]]
    masks = {str(year): years == year for year in np.unique(years)}
    return subset_table(split_target(ds, split), forecasts, masks, cfg["horizon"])


# ------------------------------------------------------------ everything at once


def evaluate(ds: PanelDataset, split: str, forecasts: dict[str, Forecast],
             cfg: Config) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Every table of one split, and the positions of "always short" (decision B6)."""
    summary, always = summary_table(ds, split, forecasts, cfg)
    tables = {"metrics": summary, "dm": dm_table(ds, split, forecasts, cfg),
              "regimes": regime_table(ds, split, forecasts, cfg),
              "years": year_table(ds, split, forecasts, cfg)}
    return tables, always


def write_tables(folder: Path, tables: dict[str, pd.DataFrame]) -> None:
    """One CSV per table (aggregates only): metrics.csv, dm.csv, regimes.csv..."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=table.index.name is not None)


# ------------------------------------------------------------ printing (aggregates only)


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _print_subsets(split: str, table: pd.DataFrame, title: str, values: list[str]) -> None:
    """One model x subset table per metric, models and subsets in their original order."""
    models, subsets = pd.unique(table["model"]), pd.unique(table["subset"])
    for value in values:
        wide = table.pivot(index="model", columns="subset", values=value).reindex(models)[subsets]
        print(f"\n{split}, {value} by {title}")
        print(wide.to_string(float_format=_fmt))


def print_evaluation(split: str, tables: dict[str, pd.DataFrame], overlap: dict[str, float]) -> None:
    """The tables of evaluate() (and the per-seed table, if present) in the terminal."""
    metrics = tables["metrics"]
    point = [c for c in metrics.columns if not c.startswith("strat_")]
    print(f"\n{split}, metrics 1-4 (r2_oos: against {REFERENCE}; networks: ensemble of the seeds, F1)")
    print(metrics[point].dropna(how="all").to_string(float_format=_fmt))
    if "seeds" in tables:
        print(f"\n{split}, MSE in log of each seed alone (decision F1, robustness)")
        print(tables["seeds"].to_string(float_format=_fmt))
    print(f"\n{split}, metric 6: variance premium strategy (raw IV excluded, decision B5)")
    strat = metrics.filter(like="strat_").dropna(how="all")
    print(strat.rename(columns=lambda c: c.removeprefix("strat_")).to_string(float_format=_fmt))
    print(f"\n{split}, Diebold-Mariano against {REFERENCE} (stat > 0: model better; per asset: Holm)")
    print(tables["dm"].drop(columns="reference").to_string(index=False, float_format=_fmt))
    _print_subsets(split, tables["regimes"], "regime (decision C5: top 10 % per asset)",
                   ["mse_log", "r2_oos_mse_log"])
    _print_subsets(split, tables["years"], "year", ["mse_log"])
    print(f"\nPositions vs next position (decision B6): overlap {overlap['share_overlap']:.1%}, "
          f"exact {overlap['share_exact']:.1%}, gap {overlap['share_gap']:.1%}; "
          f"max overlap {overlap['max_overlap_days']} days, max gap {overlap['max_gap_days']} days")
