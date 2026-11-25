"""The synthetic panel looks like load_bloomberg's output, with known anomalies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volforecast.synthetic import (
    ANOMALY_COUNTS,
    IV_FIELDS,
    PRICE_FIELDS,
    RAW_COLUMNS,
    make_synthetic_raw,
)


def _clean_rows(raw: pd.DataFrame, anomalies: pd.DataFrame) -> pd.DataFrame:
    """Rows of the panel that carry no injected anomaly."""
    flagged = pd.MultiIndex.from_frame(anomalies[["ticker", "date"]])
    keys = pd.MultiIndex.from_frame(raw[["ticker", "date"]])
    return raw[~keys.isin(flagged)]


def test_same_columns_as_load_bloomberg(synthetic_raw: pd.DataFrame) -> None:
    assert list(synthetic_raw.columns) == RAW_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(synthetic_raw["date"])
    assert all(pd.api.types.is_float_dtype(synthetic_raw[c]) for c in PRICE_FIELDS + IV_FIELDS)


def test_six_assets_from_2005_to_2026(synthetic_raw: pd.DataFrame) -> None:
    assert synthetic_raw["ticker"].nunique() == 6
    assert synthetic_raw["date"].min().year == 2005
    assert synthetic_raw["date"].max().year == 2026
    assert not synthetic_raw.duplicated(["ticker", "date"]).any()


def test_same_seed_same_panel_other_seed_other_panel(synthetic_raw: pd.DataFrame) -> None:
    again, _ = make_synthetic_raw(n_assets=6, seed=0)
    other, _ = make_synthetic_raw(n_assets=6, seed=1)
    pd.testing.assert_frame_equal(synthetic_raw, again)
    assert not synthetic_raw["close"].equals(other["close"])


def test_each_asset_has_its_own_calendar(synthetic_raw: pd.DataFrame) -> None:
    dates = synthetic_raw.groupby("ticker")["date"].apply(set)
    assert dates["SYN1"] != dates["SYN2"]


def test_late_entrants_and_universe_rule(synthetic_raw: pd.DataFrame) -> None:
    """One asset starts in 2008 (kept); one has IVs only from 2013 (excluded)."""
    first_price = synthetic_raw.dropna(subset=["close"]).groupby("ticker")["date"].min()
    first_iv = synthetic_raw.dropna(subset=IV_FIELDS).groupby("ticker")["date"].min()
    assert (first_price >= "2008-01-01").sum() == 1
    assert (first_iv < "2010-01-01").sum() == 5
    assert (first_iv >= "2013-01-01").sum() == 1


def test_every_anomaly_kind_is_injected(synthetic_anomalies: pd.DataFrame) -> None:
    assert set(synthetic_anomalies["kind"]) == set(ANOMALY_COUNTS)
    assert (synthetic_anomalies["kind"] == "iv_gap_long").sum() == 8


def test_clean_rows_have_consistent_prices_and_ivs(
        synthetic_raw: pd.DataFrame, synthetic_anomalies: pd.DataFrame) -> None:
    clean = _clean_rows(synthetic_raw, synthetic_anomalies)
    assert clean[PRICE_FIELDS].notna().all().all()
    assert (clean["low"] < clean["high"]).all()
    assert clean["open"].between(clean["low"], clean["high"]).all()
    assert clean["close"].between(clean["low"], clean["high"]).all()
    ivs = clean[IV_FIELDS]
    assert (ivs.isna() | (ivs.ge(5) & ivs.le(300))).all().all()  # NaN = IV not started yet
    with_iv = clean.dropna(subset=IV_FIELDS)
    assert (with_iv["iv90"] > with_iv["iv110"]).all()


def test_iv_predicts_future_realized_variance(synthetic_raw: pd.DataFrame) -> None:
    """ln of the 21-day implied variance is correlated with ln RV over t+1..t+21."""
    df = synthetic_raw.sort_values(["ticker", "date"]).copy()
    r = np.log(df["close"]).groupby(df["ticker"]).diff()
    # rolling(21) at row t+21 sums r^2 over t+1..t+21; shift(-21) brings it back to t
    df["y"] = np.log((r**2).groupby(df["ticker"]).transform(lambda s: s.rolling(21).sum().shift(-21)))
    df["liv1"] = np.log((df["iv1m"] / 100) ** 2 * 21 / 252)
    assert df[["liv1", "y"]].dropna().corr().iloc[0, 1] > 0.5
