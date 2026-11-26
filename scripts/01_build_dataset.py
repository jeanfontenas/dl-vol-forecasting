"""Raw data -> cleaned panel with features, QC report and universe.

Universe, the six cleaning rules, then the features and the target. Prints aggregates
only, never Bloomberg rows.

    python scripts/01_build_dataset.py              # Bloomberg data
    python scripts/01_build_dataset.py --synthetic  # demo: outputs under synthetic_out/

Outputs: <processed>/panel.parquet and iv_spikes.parquet (ignored by git),
<results>/data_qc.csv and universe.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from volforecast.config import CONFIG_DIR, Config, Paths, get_paths, load_base_config
from volforecast.data import (
    CRISIS_WINDOWS,
    KNOWN_SPIKE_CASES,
    CleanResult,
    clean_panel,
    load_raw,
    spike_diagnostics,
)
from volforecast.features import add_features
from volforecast.synthetic import make_synthetic_raw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the cleaned panel and the QC report.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "base.yaml")
    parser.add_argument("--synthetic", action="store_true",
                        help="use the synthetic panel instead of Bloomberg data")
    return parser.parse_args()


def load_input(cfg: Config, paths: Paths, synthetic: bool) -> pd.DataFrame:
    """Raw long table: synthetic, or Bloomberg (cached in the processed folder)."""
    if synthetic:
        raw, _ = make_synthetic_raw(cfg["synthetic"]["n_assets"], cfg["synthetic"]["seed"])
        return raw
    return load_raw(paths.raw_xlsx, paths.processed)


def write_outputs(result: CleanResult, panel: pd.DataFrame, paths: Paths) -> None:
    paths.processed.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(paths.processed / "panel.parquet", index=False)
    result.jumps.to_parquet(paths.processed / "iv_spikes.parquet", index=False)
    result.qc.to_csv(paths.results / "data_qc.csv")
    universe = result.universe.assign(iv_start=result.universe["iv_start"].dt.strftime("%Y-%m-%d"))
    universe.to_csv(paths.results / "universe.csv", index=False)


def print_universe(result: CleanResult) -> None:
    u = result.universe
    print(f"Universe: {len(u)} assets loaded, {int(u['kept'].sum())} kept")
    for row in u[~u["kept"]].itertuples():
        start = "never" if pd.isna(row.iv_start) else f"{row.iv_start:%Y-%m-%d}"
        print(f"  excluded {row.ticker:<6} first date with the 4 IV fields: {start}")


def print_qc(result: CleanResult, panel: pd.DataFrame) -> None:
    qc = result.qc
    print("\nCleaning, totals over kept assets (max: asset with the most cases)")
    for col in qc.columns:
        print(f"  {col:<28} {qc[col].sum():>9,}   max {qc[col].max():>7,} ({qc[col].idxmax()})")
    print(f"\nPanel: {len(panel):,} rows, {panel['date'].min():%Y-%m-%d} -> {panel['date'].max():%Y-%m-%d}")
    print(f"  rows with a target y: {panel['y'].notna().sum():,}")


def print_spike_check(result: CleanResult) -> None:
    """Rule 4 (IV spikes): aggregates for the known artefacts and for the crisis windows."""
    for title, windows in (("Known artefacts", KNOWN_SPIKE_CASES), ("Crisis windows", CRISIS_WINDOWS)):
        print(f"\nRule 4 check - {title}")
        print(spike_diagnostics(result.jumps, windows).to_string())


def main() -> None:
    args = parse_args()
    cfg = load_base_config(args.config)
    paths = get_paths(cfg, synthetic=args.synthetic)
    t0 = time.perf_counter()
    raw = load_input(cfg, paths, args.synthetic)
    print(f"Loaded {raw['ticker'].nunique()} assets in {time.perf_counter() - t0:.0f} s")
    result = clean_panel(raw, cfg["universe"]["iv_start_before"])
    panel = add_features(result.panel, horizon=cfg["horizon"])
    write_outputs(result, panel, paths)
    print_universe(result)
    print_qc(result, panel)
    print_spike_check(result)
    print(f"\nOutputs written to {paths.processed} and {paths.results}")


if __name__ == "__main__":
    main()
