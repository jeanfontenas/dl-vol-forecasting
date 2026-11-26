"""Demo: the whole pipeline on synthetic data, in one command (under 2 minutes).

    python scripts/run_demo.py

Runs scripts 01 to 05 with --synthetic and the demo configuration (demo/base.yaml): the
protocol of the study (17 configurations x 3 seeds, the same decision rules, the single
test with its guards), with a shortened training (2 epochs, one training example in 5)
on 4 synthetic assets. No Bloomberg data is needed. Every output goes under
synthetic_out/, and the outputs of a previous demo are deleted first. The numbers mean
nothing: the demo shows that the pipeline runs from end to end.

The 8 steps run inside this Python process (runpy): torch, pandas and matplotlib are
imported once instead of 8 times (about 7 seconds each on a laptop).
"""

from __future__ import annotations

import argparse
import runpy
import shutil
import sys
import time
from pathlib import Path

from volforecast.config import REPO_ROOT, Paths, get_paths, load_base_config

SCRIPTS_DIR = REPO_ROOT / "scripts"
DEMO_CONFIG = REPO_ROOT / "demo" / "base.yaml"
TARGET_SECONDS = 120

# (script, extra arguments), in the order of the protocol
STEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("01_build_dataset.py", ()),
    ("02_run_baselines.py", ()),
    ("03_run_sweep.py", ()),                          # the 17 configurations x 3 seeds
    ("03_run_sweep.py", ("--stage", "combination")),
    ("03_run_sweep.py", ("--stage", "prices_only")),
    ("03_run_sweep.py", ("--stage", "report")),
    ("04_final_test.py", ()),
    ("05_make_figures.py", ()),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the whole pipeline on synthetic data.")
    parser.add_argument("--config", type=Path, default=DEMO_CONFIG)
    return parser.parse_args()


def step_argv(script: str, extra: tuple[str, ...], config: Path) -> list[str]:
    """The command line of one step, as sys.argv: always --synthetic."""
    return [str(SCRIPTS_DIR / script), "--config", str(config), "--synthetic", *extra]


def clear_outputs(paths: Paths) -> None:
    """Delete the outputs of a previous demo: only the three synthetic folders given by
    get_paths, which refuses any synthetic folder that overlaps a real one."""
    for folder in (paths.processed, paths.results, paths.models):
        if folder.exists():
            shutil.rmtree(folder)


def run_step(argv: list[str]) -> float:
    """Run one script as if from the command line; returns its duration in seconds."""
    start = time.perf_counter()
    saved = sys.argv
    sys.argv = argv  # the script's argparse reads sys.argv
    try:
        runpy.run_path(argv[0], run_name="__main__")  # executes the script's `if __name__ == "__main__"`
    finally:
        sys.argv = saved
    return time.perf_counter() - start


def print_timings(timings: list[tuple[str, float]], total: float) -> None:
    """Seconds per step and in total, against the 2-minute target."""
    print("\nDemo timings")
    for label, seconds in timings:
        print(f"  {label:<45s} {seconds:6.1f} s")
    print(f"  {'total (imports included)':<45s} {total:6.1f} s (target: under {TARGET_SECONDS} s)")


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    paths = get_paths(load_base_config(args.config), synthetic=True)
    clear_outputs(paths)
    timings = []
    for script, extra in STEPS:
        label = " ".join([script, *extra])
        print(f"\n{'=' * 20} {label} --synthetic\n", flush=True)
        try:
            timings.append((label, run_step(step_argv(script, extra, args.config))))
        except SystemExit as stop:
            raise SystemExit(f"\nDemo stopped at {label}: {stop}") from None
    print_timings(timings, time.perf_counter() - start)
    print(f"Outputs under {paths.results.parent}")


if __name__ == "__main__":
    main()
