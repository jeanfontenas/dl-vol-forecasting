"""Features, target and HAR regressors match their definitions (CLAUDE.md section 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volforecast.features import (
    add_features,
    garman_klass,
    iv_to_log_variance,
)


def _toy_panel(n: int = 60, tickers: tuple[str, ...] = ("AAA", "BBB"), seed: int = 0) -> pd.DataFrame:
    """Small clean panel: random-walk closes, consistent OHLC, constant IVs."""
    rng = np.random.default_rng(seed)
    frames = []
    for ticker in tickers:
        close = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(n)))
        open_ = close * np.exp(0.005 * rng.standard_normal(n))
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2020-01-01", periods=n),
            "open": open_,
            "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99,
            "close": close,
            "iv1m": 20.0, "iv3m": 22.0, "iv90": 23.0, "iv110": 18.0,
            "ticker": ticker,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def toy() -> pd.DataFrame:
    return add_features(_toy_panel())


def test_garman_klass_on_a_hand_computed_example() -> None:
    # O=100, H=110, L=95, C=105:
    # 0.5 * ln(110/95)^2 - (2 ln 2 - 1) * ln(105/100)^2, computed with 30 digits
    v = garman_klass(pd.Series([100.0]), pd.Series([110.0]), pd.Series([95.0]), pd.Series([105.0]))
    assert v.iat[0] == pytest.approx(0.009826723275573502, rel=1e-12)


def test_iv_conversion() -> None:
    # IV = 20 vol points: (0.20)^2 * 21/252 = 0.04 / 12 = 1/300
    liv = iv_to_log_variance(pd.Series([20.0]), horizon=21)
    assert liv.iat[0] == pytest.approx(-np.log(300.0), abs=1e-12)


def test_target_is_the_sum_of_squared_returns_from_t_plus_1(toy: pd.DataFrame) -> None:
    for _, g in toy.groupby("ticker"):
        r = np.log(g["close"].to_numpy())
        r = np.diff(r, prepend=np.nan)  # r[t] = ln(C_t / C_{t-1})
        y = g["y"].to_numpy()
        n = len(g)
        for t in range(n - 21):
            expected = np.log(sum(r[t + k] ** 2 for k in range(1, 22)))
            assert y[t] == pytest.approx(expected, abs=1e-12)
        assert np.isnan(y[n - 21:]).all()  # no target without 21 future returns


def test_target_end_is_the_date_of_t_plus_21(toy: pd.DataFrame) -> None:
    g = toy[toy["ticker"] == "AAA"].reset_index(drop=True)
    assert g.loc[0, "target_end"] == g.loc[21, "date"]
    assert g["target_end"].iloc[-21:].isna().all()


def test_har_regressors_use_5_and_22_rows(toy: pd.DataFrame) -> None:
    g = toy[toy["ticker"] == "AAA"].reset_index(drop=True)
    v = np.exp(g["lgk"].to_numpy())
    t = 30
    assert g.loc[t, "har_d"] == pytest.approx(np.log(v[t]), abs=1e-12)
    assert g.loc[t, "har_w"] == pytest.approx(np.log(v[t - 4:t + 1].mean()), abs=1e-12)
    assert g.loc[t, "har_m"] == pytest.approx(np.log(v[t - 21:t + 1].mean()), abs=1e-12)
    assert g["har_m"].iloc[:21].isna().all() and g["har_m"].iloc[21:].notna().all()


def test_skew_is_in_vol_points(toy: pd.DataFrame) -> None:
    assert (toy["skew"] == 5.0).all()  # 23 - 18


def test_no_computation_crosses_two_assets(toy: pd.DataFrame) -> None:
    first_rows = toy.groupby("ticker").head(1)
    assert first_rows["ret"].isna().all()  # no return across the AAA -> BBB boundary
    last_rows = toy.groupby("ticker").tail(21)
    assert last_rows["y"].isna().all()     # no target built from the next asset's returns
    alone = add_features(_toy_panel(tickers=("AAA",)))
    pd.testing.assert_frame_equal(alone, toy[toy["ticker"] == "AAA"])


def test_unsorted_dates_are_refused() -> None:
    panel = _toy_panel(tickers=("AAA",)).iloc[::-1]
    with pytest.raises(ValueError):
        add_features(panel)
