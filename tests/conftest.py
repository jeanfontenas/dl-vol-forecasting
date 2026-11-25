"""Shared pytest fixtures.

A fixture is a function that pytest calls automatically to hand a ready-made
object to every test that names it as an argument.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from volforecast.config import Config, Sweep, load_base_config, load_sweep, window_max
from volforecast.data import clean_panel
from volforecast.dataset import PanelDataset, build_dataset
from volforecast.features import add_features
from volforecast.synthetic import make_synthetic_raw


def build_pipeline_panel(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Raw table -> cleaned panel with features (scripts/01_build_dataset.py without I/O)."""
    result = clean_panel(raw, cfg["universe"]["iv_start_before"])
    return add_features(result.panel, horizon=cfg["horizon"])


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Print the compute environment at the top of every pytest run."""
    return [
        f"torch {torch.__version__} | CPU threads: {torch.get_num_threads()}"
        f" | CUDA available: {torch.cuda.is_available()}"
    ]


@pytest.fixture(scope="session")
def synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic (raw, anomalies), generated once for the whole test session.

    Shared between tests: a test that modifies the panel must work on a copy.
    """
    synthetic = load_base_config()["synthetic"]
    return make_synthetic_raw(n_assets=synthetic["n_assets"], seed=synthetic["seed"])


@pytest.fixture(scope="session")
def synthetic_raw(synthetic_data: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    """Raw synthetic panel, same columns as load_bloomberg's output."""
    return synthetic_data[0]


@pytest.fixture(scope="session")
def synthetic_anomalies(synthetic_data: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    """Log of the injected anomalies: (ticker, date, kind)."""
    return synthetic_data[1]


@pytest.fixture(scope="session")
def synthetic_panel(synthetic_raw: pd.DataFrame) -> pd.DataFrame:
    """Cleaned synthetic panel with features, target and HAR regressors."""
    return build_pipeline_panel(synthetic_raw, load_base_config())


@pytest.fixture(scope="session")
def synthetic_dataset(synthetic_panel: pd.DataFrame) -> PanelDataset:
    """Common sample, splits and normalisation of the synthetic panel (base config)."""
    cfg = load_base_config()
    return build_dataset(synthetic_panel, cfg, window_max(load_sweep(cfg)))


@pytest.fixture
def base_config() -> Config:
    """configs/base.yaml, re-read for each test so that a test may modify it."""
    return load_base_config()


@pytest.fixture
def sweep_config(base_config: Config) -> Sweep:
    """configs/sweep.yaml, validated against the base configuration."""
    return load_sweep(base_config)
