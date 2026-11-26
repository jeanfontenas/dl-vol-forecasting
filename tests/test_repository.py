"""Nothing from Bloomberg is tracked by git: no data file, no notebook output, no daily series.

These tests read the git index (the files that the next commit would contain). They are
skipped outside a git repository, e.g. in a copy downloaded as an archive.
"""

from __future__ import annotations

import fnmatch
import io
import json
import subprocess

import pandas as pd
import pytest

from volforecast.config import REPO_ROOT

# Data files and folders that must never be tracked (the licence of the data)
FORBIDDEN = ("*.xlsx", "*.ods", "*.parquet", "*.pkl", "*.pt", "data/*", "models/*", "cache/*",
             "synthetic_out/*", "results/test/predictions*")
GITIGNORE_LINES = ("data/", "models/", "cache/", "*.xlsx", "*.ods", "*.parquet", "*.pkl", "*.pt",
                   "synthetic_out/", "results/test/predictions*")
# A daily series: a date column next to one of these (har_coefficients.csv has a liv1 column,
# the coefficient of each asset, but no date: an aggregate)
DAILY_COLUMNS = {"PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST", "iv1m", "iv3m", "iv90", "iv110",
                 "liv1", "liv3", "lgk", "ret", "y", "yhat"}


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return done.stdout


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    """Every file of the git index; the module's tests are skipped without git."""
    try:
        return git("ls-files").splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git repository")


def test_no_data_file_is_tracked(tracked: list[str]) -> None:
    found = [f for f in tracked if any(fnmatch.fnmatch(f, pattern) for pattern in FORBIDDEN)]
    assert found == []


def test_gitignore_keeps_the_data_out() -> None:
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert set(GITIGNORE_LINES) <= set(lines)


def test_tracked_notebooks_have_no_output(tracked: list[str]) -> None:
    for path in (f for f in tracked if f.endswith(".ipynb")):
        notebook = json.loads(git("show", f":{path}"))  # ":path": the version in the index
        for cell in (c for c in notebook["cells"] if c["cell_type"] == "code"):
            assert cell.get("outputs", []) == [] and cell.get("execution_count") is None, path


def test_no_tracked_table_holds_a_daily_series(tracked: list[str]) -> None:
    for path in (f for f in tracked if f.endswith(".csv")):
        header = set(pd.read_csv(io.StringIO(git("show", f":{path}")), nrows=0).columns)
        assert not ("date" in header and DAILY_COLUMNS & header), path
