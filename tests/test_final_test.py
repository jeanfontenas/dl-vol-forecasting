"""Guards of scripts/04_final_test.py, the single test run.

The script is loaded from its file with importlib: its name starts with a digit, so
`import` cannot read it. Every git guard runs on a small repository created in a
temporary folder, never on the project's own repository. Nothing is forecast.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch
import yaml

from volforecast.config import REPO_ROOT, get_paths, load_base_config
from volforecast.utils import code_hash

SCRIPT = REPO_ROOT / "scripts" / "04_final_test.py"


@pytest.fixture(scope="module")
def ft() -> ModuleType:
    """scripts/04_final_test.py as a module (its main() does not run: __name__ is not __main__)."""
    spec = importlib.util.spec_from_file_location("final_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # registered first, as importlib's documentation asks (dataclasses need it)
    spec.loader.exec_module(module)
    return module


def git(root: Path, *args: str) -> str:
    """git in a test repository, with a throwaway identity (the global one is not touched)."""
    done = subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                          cwd=root, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with a frozen config: a FREEZE commit, then a commit that changes another file."""
    git(tmp_path, "init", "-q")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text("a: 1\n")
    (tmp_path / "notes.txt").write_text("x\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "Phase 4 FREEZE: frozen")
    (tmp_path / "notes.txt").write_text("y\n")
    git(tmp_path, "commit", "-q", "-am", "Phase 5: script")
    return tmp_path


# ------------------------------------------------------------ uncommitted changes


def test_a_clean_repository_passes(ft: ModuleType, repo: Path) -> None:
    assert ft.uncommitted(repo) == []
    ft.require_clean_repo(repo, synthetic=False)


def test_a_modified_or_untracked_file_is_refused(ft: ModuleType, repo: Path) -> None:
    (repo / "notes.txt").write_text("z\n")
    with pytest.raises(ft.GuardError, match="notes.txt"):
        ft.require_clean_repo(repo, synthetic=False)
    git(repo, "checkout", "--", "notes.txt")
    (repo / "configs" / "new.yaml").write_text("b: 2\n")  # untracked, inside a folder
    with pytest.raises(ft.GuardError, match="configs/new.yaml"):
        ft.require_clean_repo(repo, synthetic=False)


def test_excluded_files_are_not_changes(ft: ModuleType, repo: Path) -> None:
    exclude = repo / ".git" / "info" / "exclude"
    exclude.write_text(exclude.read_text() + "\nguide/\n")  # a personal folder, excluded locally
    (repo / "guide").mkdir()
    (repo / "guide" / "notes.typ").write_text("personal\n")
    ft.require_clean_repo(repo, synthetic=False)


def test_with_synthetic_a_change_is_only_a_warning(ft: ModuleType, repo: Path,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    (repo / "notes.txt").write_text("z\n")
    ft.require_clean_repo(repo, synthetic=True)
    assert "WARNING" in capsys.readouterr().out


# ------------------------------------------------------------ the FREEZE commit


def test_the_freeze_commit_is_the_first_one_that_mentions_freeze(ft: ModuleType, repo: Path) -> None:
    first = git(repo, "rev-parse", "HEAD~1")
    (repo / "notes.txt").write_text("w\n")
    git(repo, "commit", "-q", "-am", "Phase 5: a later message that says FREEZE")
    assert ft.freeze_commit(repo) == first


def test_no_freeze_commit_is_refused(ft: ModuleType, tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first commit")
    with pytest.raises(ft.GuardError, match="no FREEZE commit"):
        ft.freeze_commit(tmp_path)


def test_a_frozen_file_changed_after_the_freeze_is_refused(ft: ModuleType, repo: Path) -> None:
    freeze = ft.freeze_commit(repo)
    ft.require_frozen(repo, freeze)  # notes.txt changed after the freeze, but it is not frozen
    (repo / "configs" / "base.yaml").write_text("a: 2\n")
    git(repo, "commit", "-q", "-am", "Phase 5: change the config")
    with pytest.raises(ft.GuardError, match="configs/base.yaml"):
        ft.require_frozen(repo, freeze)


def test_check_freeze_is_strict_for_the_test(ft: ModuleType, repo: Path) -> None:
    assert ft.check_freeze(repo, synthetic=False) == git(repo, "rev-parse", "HEAD~1")
    (repo / "configs" / "base.yaml").write_text("a: 2\n")
    git(repo, "commit", "-q", "-am", "Phase 6: change the config")
    with pytest.raises(ft.GuardError, match="configs/base.yaml"):
        ft.check_freeze(repo, synthetic=False)


def test_check_freeze_only_warns_for_the_demo(ft: ModuleType, repo: Path, tmp_path_factory: pytest.TempPathFactory,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    (repo / "configs" / "base.yaml").write_text("a: 2\n")  # a frozen file changed after the freeze
    git(repo, "commit", "-q", "-am", "Phase 6: change the config")
    assert ft.check_freeze(repo, synthetic=True) == "none"
    assert "WARNING" in capsys.readouterr().out
    bare = tmp_path_factory.mktemp("no_freeze")  # a history without any FREEZE commit
    git(bare, "init", "-q")
    (bare / "a.txt").write_text("a\n")
    git(bare, "add", ".")
    git(bare, "commit", "-q", "-m", "first commit")
    assert ft.check_freeze(bare, synthetic=True) == "none"
    assert "no FREEZE commit" in capsys.readouterr().out


# ------------------------------------------------------------ results/test/ and --force


def test_the_test_runs_once_unless_forced_with_a_reason(ft: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "test"
    ft.require_new_output(folder, None)  # absent: the first run
    folder.mkdir()
    with pytest.raises(ft.GuardError, match="runs once"):
        ft.require_new_output(folder, None)
    for empty in ("", "   "):
        with pytest.raises(ft.GuardError, match="needs a reason"):
            ft.require_new_output(folder, empty)
    ft.require_new_output(folder, "bug in the P&L table, fixed in commit abc")


def test_force_takes_a_reason(ft: ModuleType) -> None:
    assert ft.parse_args(["--force", "a reason"]).force == "a reason"
    assert ft.parse_args([]).force is None
    with pytest.raises(SystemExit):  # --force alone: argparse asks for its value
        ft.parse_args(["--force"])


def test_write_outputs_replaces_the_whole_folder(ft: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "test"
    folder.mkdir()
    (folder / "old.csv").write_text("stale\n")
    table = pd.DataFrame({"mse_log": [0.38]}, index=pd.Index(["har_iv"], name="model"))
    ft.write_outputs(folder, {"metrics": table}, {"force_reason": "a reason", "torch": str(torch.__version__)})
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.yaml", "metrics.csv"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["test"]  # test.partial/ was renamed


def test_a_failed_write_leaves_no_results(ft: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "test"
    table = pd.DataFrame({"mse_log": [0.38]}, index=pd.Index(["har_iv"], name="model"))
    with pytest.raises(yaml.YAMLError):  # a value YAML cannot write, as torch.__version__ was
        ft.write_outputs(folder, {"metrics": table}, {"torch": torch.__version__})
    assert not folder.exists() and list(tmp_path.iterdir()) == []


def test_synthetic_outputs_stay_under_synthetic_out(ft: ModuleType) -> None:
    cfg = load_base_config()
    fake, real = get_paths(cfg, synthetic=True), get_paths(cfg, synthetic=False)
    assert (fake.results / ft.TEST_DIR).is_relative_to(REPO_ROOT / cfg["synthetic"]["root"])
    assert not (fake.results / ft.TEST_DIR).is_relative_to(real.results)


# ------------------------------------------------------------ fingerprints and runs


def test_fingerprints_must_be_those_of_final_config(ft: ModuleType) -> None:
    final_config = {"fingerprints": {"code_hash": code_hash(), "data_hash": "abc"}}
    ft.require_fingerprints(final_config, "abc")
    with pytest.raises(ft.GuardError, match="data_hash"):
        ft.require_fingerprints(final_config, "xyz")
    with pytest.raises(ft.GuardError, match="code_hash"):
        ft.require_fingerprints({"fingerprints": {"code_hash": "0" * 16, "data_hash": "abc"}}, "abc")


def test_every_run_used_is_ok_and_has_its_weights(ft: ModuleType, tmp_path: Path) -> None:
    runs = pd.DataFrame({"run_id": ["a", "b", "c"], "status": ["ok", "failed", "ok"]})
    for run_id in ("a", "b"):
        (tmp_path / f"{run_id}.pt").write_bytes(b"")
    ft.require_runs(runs, ["a"], tmp_path)
    for bad in (["b"], ["c"], ["d"]):  # failed, no weights, not in runs.csv
        with pytest.raises(ft.GuardError):
            ft.require_runs(runs, bad, tmp_path)
    with pytest.raises(ft.GuardError, match="twice"):
        ft.require_runs(pd.concat([runs, runs.iloc[:1]]), ["a"], tmp_path)


def test_used_run_ids_lists_each_run_once(ft: ModuleType) -> None:
    def record(*ids: str) -> dict:
        return {"run_ids": dict(enumerate(ids))}

    final_config = {"reference": record("r0", "r1"), "final": record("f0", "f1"),
                    "prices_only": record("p0", "p1"), "same_info": record("f0", "f1")}
    groups = {("reference", "reference"): {0: "r0", 1: "r1"}, ("arch", "mlp"): {0: "m0", 1: "m1"}}
    assert ft.used_run_ids(final_config, groups) == ["r0", "r1", "f0", "f1", "p0", "p1", "m0", "m1"]
