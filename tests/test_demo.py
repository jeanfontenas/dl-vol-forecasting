"""The synthetic demo: scripts/run_demo.py and its configuration in demo/.

The demo itself takes about a minute, so pytest does not run it: these tests check
which configuration it uses, which steps it runs, and what it deletes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from volforecast.config import CONFIG_DIR, REPO_ROOT, get_paths, load_base_config, load_sweep

DEMO_DIR = REPO_ROOT / "demo"
# The only values of demo/base.yaml that differ from configs/base.yaml: a shorter training
DEMO_CHANGES = {("train", "max_epochs"), ("train", "train_stride"), ("synthetic", "n_assets")}


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """scripts/run_demo.py as a module (its main() does not run: __name__ is not __main__)."""
    spec = importlib.util.spec_from_file_location("run_demo", REPO_ROOT / "scripts" / "run_demo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def flatten(cfg: dict[str, Any]) -> dict[tuple[str, ...], Any]:
    """{section: {key: value}} -> {(section, key): value}; top-level values keep a 1-tuple key."""
    flat = {}
    for section, content in cfg.items():
        if isinstance(content, dict):
            flat.update({(section, key): value for key, value in content.items()})
        else:
            flat[(section,)] = content
    return flat


def test_demo_config_differs_from_the_study_only_by_the_training_budget() -> None:
    study = flatten(load_base_config(CONFIG_DIR / "base.yaml"))
    demo_cfg = flatten(load_base_config(DEMO_DIR / "base.yaml"))  # also validates the demo config
    assert demo_cfg.keys() == study.keys()
    assert {key for key in study if demo_cfg[key] != study[key]} == DEMO_CHANGES


def test_demo_sweep_is_the_sweep_of_the_study() -> None:
    base = load_base_config()
    assert load_sweep(base, DEMO_DIR / "sweep.yaml") == load_sweep(base, CONFIG_DIR / "sweep.yaml")


def test_steps_run_the_whole_pipeline_in_order(demo: ModuleType) -> None:
    argvs = [demo.step_argv(script, extra, demo.DEMO_CONFIG) for script, extra in demo.STEPS]
    assert [Path(a[0]).name for a in argvs] == [
        "01_build_dataset.py", "02_run_baselines.py", *["03_run_sweep.py"] * 4,
        "04_final_test.py", "05_make_figures.py"]
    stages = [a[a.index("--stage") + 1] if "--stage" in a else "sweep" for a in argvs[2:6]]
    assert stages == ["sweep", "combination", "prices_only", "report"]
    for argv in argvs:
        assert Path(argv[0]).exists()
        assert "--synthetic" in argv and argv[argv.index("--config") + 1] == str(demo.DEMO_CONFIG)


def test_clear_outputs_deletes_only_the_synthetic_folders(demo: ModuleType, tmp_path: Path) -> None:
    cfg = load_base_config(DEMO_DIR / "base.yaml")
    fake = get_paths(cfg, synthetic=True, root=tmp_path)
    real = get_paths(cfg, synthetic=False, root=tmp_path)
    folders = (fake.processed, fake.results, fake.models, real.processed, real.results, real.models)
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "file.txt").write_text("x")
    other = tmp_path / cfg["synthetic"]["root"] / "notes.txt"
    other.write_text("kept")
    demo.clear_outputs(fake)
    assert not any(f.exists() for f in (fake.processed, fake.results, fake.models))
    assert all((f / "file.txt").exists() for f in (real.processed, real.results, real.models))
    assert other.exists()
