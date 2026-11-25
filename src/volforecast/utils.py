"""Seeds, hashes and git information (CLAUDE.md sections 6 and 9, decisions D1 and E4).

A hash turns any content into a short fixed-length fingerprint: the same
content always gives the same hash, and a tiny change gives a different one.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from volforecast.config import REPO_ROOT

PACKAGE_DIR = Path(__file__).resolve().parent
HASH_LENGTH = 16  # hexadecimal characters kept: 64 bits, collisions are not a concern here

# Modules that cannot change a run (decisions D1 and E5), by path inside the package:
# - baselines, strategy, and the post-training modules evaluation, figures and
#   selection never train (selection reads runs.csv and decides);
# - data and synthetic act only through the panel, hence through data_hash.
# features.py is hashed: dataset.py and models.py import its constants (INFO_SETS...).
# Every other module, including a future one or one in a sub-folder, is part of code_hash.
# A hashed module must never import an excluded one (tests/test_train.py checks it).
CODE_HASH_EXCLUDED = (
    "baselines.py", "data.py", "evaluation.py", "figures.py", "selection.py",
    "strategy.py", "synthetic.py",
)
WATCHED_DIRS = ("src", "configs", "scripts")  # decision E4: changes here make a run "dirty"


# ------------------------------------------------------------ seeds


def set_seed(seed: int) -> None:
    """Fix the random draws of random, numpy and torch (weights, dropout)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------ hashes


def stable_hash(obj: Any) -> str:
    """Hash of a JSON-like object; keys are sorted, dates written as text."""
    text = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def _column_bytes(column: pd.Series) -> bytes:
    """Bytes of a column's values: dates as YYYY-MM-DD, numbers as float64, the rest as text."""
    if pd.api.types.is_datetime64_any_dtype(column):
        text = column.dt.strftime("%Y-%m-%d").fillna("NaT")
        return "\n".join(text).encode("utf-8")
    if pd.api.types.is_numeric_dtype(column):
        return np.ascontiguousarray(column.to_numpy(dtype=np.float64, na_value=np.nan)).tobytes()
    return "\n".join(column.astype(str)).encode("utf-8")


def data_hash(panel: pd.DataFrame) -> str:
    """Hash of the panel's values (decision D1).

    Not the bytes of the parquet file, and not the internal storage of the
    dates (nanoseconds or microseconds in pandas 3): only what they mean.
    """
    h = hashlib.sha256()
    for name in sorted(panel.columns):
        h.update(name.encode("utf-8"))
        h.update(_column_bytes(panel[name]))
    return h.hexdigest()[:HASH_LENGTH]


def hashed_modules(package_dir: Path = PACKAGE_DIR) -> dict[str, Path]:
    """Source files that can change a run, sub-folders included, keyed by path inside the package."""
    found = {p.relative_to(package_dir).as_posix(): p for p in package_dir.rglob("*.py")}
    return {name: found[name] for name in sorted(found) if name not in CODE_HASH_EXCLUDED}


def code_hash(package_dir: Path = PACKAGE_DIR) -> str:
    """Hash of the source files that can change a run (all but CODE_HASH_EXCLUDED)."""
    h = hashlib.sha256()
    for name, path in hashed_modules(package_dir).items():
        h.update(name.encode("utf-8"))
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))  # same hash whatever the line endings
    return h.hexdigest()[:HASH_LENGTH]


# ------------------------------------------------------------ git


def _git(args: list[str], root: Path) -> str:
    """Run a git command in `root` and return its output."""
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def git_dirty(root: Path = REPO_ROOT) -> bool:
    """True if src/, configs/ or scripts/ hold uncommitted changes (decision E4)."""
    return bool(_git(["status", "--porcelain", "--", *WATCHED_DIRS], root))


def git_commit(root: Path = REPO_ROOT) -> str:
    """Current commit, '-dirty' appended if the watched folders changed; 'unknown' without git."""
    try:
        sha = _git(["rev-parse", "--short=12", "HEAD"], root)
        return sha + ("-dirty" if git_dirty(root) else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
