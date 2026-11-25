"""Metrics 1 to 6 match their definitions (CLAUDE.md section 8)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from volforecast.metrics import (
    dm_by_asset,
    dm_global,
    dm_test,
    holm,
    loss_terms,
    mae_vol,
    make_forecast,
    newey_west_variance,
    oos_r2,
    point_metrics,
    qlike_terms,
    r2_vs_reference,
    residual_variance,
    two_scales,
)
from volforecast.strategy import (
    max_drawdown,
    monthly_pnl,
    overlap_summary,
    sharpe,
    strategy_positions,
    strategy_summary,
)

# ------------------------------------------------------------ metrics 1-4


def test_oos_r2_of_the_reference_against_itself_is_zero() -> None:
    rng = np.random.default_rng(0)
    y = rng.standard_normal(500)
    ref = make_forecast("har_iv", y + 0.3 * rng.standard_normal(500), "median", 0.09)
    assert r2_vs_reference(y, ref, ref) == {"r2_oos_mse_log": 0.0, "r2_oos_qlike": 0.0}
    assert oos_r2(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)


def test_mae_vol_on_a_hand_example() -> None:
    # ln of 21-day variances whose annualised vols are 20 and 30 points: (0.2)^2 / 12, (0.3)^2 / 12
    y, yhat = np.log([0.04 / 12]), np.log([0.09 / 12])
    assert mae_vol(y, yhat) == pytest.approx(10.0, abs=1e-12)


def test_qlike_on_a_hand_example_and_zero_when_exact() -> None:
    # y - yhat = ln 2: RV / h = 2, QLIKE = 2 - ln 2 - 1
    assert qlike_terms(np.array([np.log(2.0)]), np.array([0.0]))[0] == pytest.approx(1 - np.log(2))
    assert qlike_terms(np.array([0.7]), np.array([0.7]))[0] == 0.0


def test_two_scales_of_each_kind_of_model() -> None:
    yhat = np.array([-6.0, -5.0])
    assert np.allclose(two_scales(yhat, "median", 0.4), (yhat, yhat + 0.2))
    assert np.allclose(two_scales(yhat, "mean", 0.4), (yhat - 0.2, yhat))
    assert np.allclose(two_scales(yhat, "raw", 0.4), (yhat, yhat))
    with pytest.raises(ValueError):
        two_scales(yhat, "log", 0.4)


def test_jensen_correction_on_lognormal_draws() -> None:
    """If ln RV ~ N(m, s2): E[ln RV] = m but ln E[RV] = m + s2 / 2."""
    rng = np.random.default_rng(0)
    n, s2 = 1_000_000, 0.4
    m = rng.normal(-6.0, 0.5, n)                 # forecastable part, known to the model
    y = m + np.sqrt(s2) * rng.standard_normal(n)  # ln RV
    sigma2 = residual_variance(y, m)
    assert sigma2 == pytest.approx(s2, rel=1e-2)
    f = make_forecast("model", m, "median", sigma2)
    assert np.mean(np.exp(y - f.mean)) == pytest.approx(1.0, abs=5e-3)  # unbiased for RV on the mean scale
    assert np.mean(np.exp(y - f.med)) == pytest.approx(np.exp(s2 / 2), rel=1e-2)  # median scale: biased
    assert np.mean(qlike_terms(y, f.mean)) < np.mean(qlike_terms(y, f.med))
    # a model whose output is f.mean (mean scale) gets back exactly the same median forecast,
    # because the centred residual variance does not change when y_hat is shifted
    g = make_forecast("qlike_model", f.mean, "mean", residual_variance(y, f.mean))
    assert g.sigma2 == pytest.approx(sigma2, rel=1e-12)
    assert np.allclose(g.med, f.med, atol=1e-9)


def test_point_metrics_use_the_right_scale() -> None:
    y = np.array([-6.0, -5.0, -5.5])
    f = make_forecast("m", np.array([-6.1, -5.2, -5.4]), "median", 0.2)
    out = point_metrics(y, f)
    assert out["mse_log"] == pytest.approx(np.mean((y - f.med) ** 2))
    assert out["qlike"] == pytest.approx(np.mean(qlike_terms(y, f.med + 0.1)))
    assert np.array_equal(loss_terms("qlike", y, f), qlike_terms(y, f.mean))


# ------------------------------------------------------------ metric 5


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = np.zeros(n)
    for t in range(1, n):
        d[t] = phi * d[t - 1] + rng.standard_normal()
    return d


@pytest.mark.parametrize("lags", [0, 21, 42, 63])
def test_newey_west_matches_statsmodels(lags: int) -> None:
    d = _ar1(2000, 0.8, seed=lags) + 0.1
    fit = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
    assert newey_west_variance(d, lags) / len(d) == pytest.approx(fit.cov_params()[0, 0], rel=1e-10)


def test_dm_statistic_without_lags_is_a_t_statistic() -> None:
    d = np.array([0.5, -0.1, 0.3, 0.2, 0.1, 0.4])
    stat, p = dm_test(d, lags=0)
    assert stat == pytest.approx(d.mean() / (d.std() / np.sqrt(len(d))))  # std with ddof=0
    normal_cdf = 0.5 * (1 + math.erf(abs(stat) / math.sqrt(2)))
    assert p == pytest.approx(2 * (1 - normal_cdf))
    assert np.isnan(dm_test(np.zeros(10), lags=2)[0])  # identical forecasts: no test


def test_holm_on_a_known_example() -> None:
    # sorted p: 0.005 <= 0.05/4 yes; 0.01 <= 0.05/3 yes; 0.03 <= 0.05/2 no -> stop
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert holm(p, 0.05).tolist() == [True, False, False, True]
    p_random = np.random.default_rng(0).uniform(0, 0.05, 40)
    assert np.array_equal(holm(p_random, 0.05), multipletests(p_random, 0.05, method="holm")[0])


def _dm_frame() -> pd.DataFrame:
    """4 assets: model clearly better, clearly worse, no difference, too short to test."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2016-01-01", periods=300)
    parts = []
    for ticker, shift, n in (("BET", 0.5, 300), ("WOR", -0.5, 300), ("SAM", 0.0, 300), ("SHO", 1.0, 50)):
        parts.append(pd.DataFrame({"ticker": ticker, "date": dates[:n], "d": shift + rng.standard_normal(n)}))
    return pd.concat(parts, ignore_index=True)


def test_dm_by_asset_counts_with_holm() -> None:
    counts = dm_by_asset(_dm_frame(), lags=5, min_obs=100, alpha=0.05)
    assert counts == {"assets_tested": 3, "model_better": 1, "reference_better": 1, "no_difference": 1}


def test_global_dm_averages_d_date_by_date() -> None:
    frame = _dm_frame()
    daily = frame.groupby("date")["d"].mean().sort_index().to_numpy()
    assert dm_global(frame, lags=5) == dm_test(daily, lags=5)


# ------------------------------------------------------------ metric 6


def _strategy_meta() -> pd.DataFrame:
    """Two assets over January-March 2016; BBB does not trade on 1 February."""
    days = pd.bdate_range("2016-01-04", "2016-03-31")
    aaa = pd.DataFrame({"ticker": "AAA", "date": days})
    bbb = pd.DataFrame({"ticker": "BBB", "date": days[days != "2016-02-01"]})
    meta = pd.concat([aaa, bbb], ignore_index=True)
    meta["liv1"] = np.log(0.01)
    meta["y"] = np.log(0.01) + np.where(meta["ticker"] == "AAA", np.log(0.5), np.log(1.5))  # RV = IV2/2, 1.5 IV2
    return meta


def test_positions_signal_and_pnl() -> None:
    meta = _strategy_meta()
    rows = np.arange(len(meta))
    yhat_mean = np.full(len(rows), np.log(0.008))  # forecast below IV2 -> sell everywhere...
    yhat_mean[meta["date"].dt.month.to_numpy() == 3] = np.log(0.02)  # ...except in March
    pos = strategy_positions(meta, rows, yhat_mean)
    assert pos.groupby("ticker")["month"].count().to_dict() == {"AAA": 3, "BBB": 3}
    assert pos.loc[pos["ticker"] == "AAA", "date"].tolist() == [
        pd.Timestamp("2016-01-04"), pd.Timestamp("2016-02-01"), pd.Timestamp("2016-03-01")]
    assert pos.loc[pos["ticker"] == "BBB", "date"].iloc[1] == pd.Timestamp("2016-02-02")  # its first day of February
    assert pos["short"].tolist() == [True, True, False, True, True, False]
    assert np.allclose(pos["pnl"], [0.5, 0.5, 0.0, -0.5, -0.5, 0.0])  # 1 - RV / IV2
    assert np.allclose(monthly_pnl(pos), [0.0, 0.0, 0.0])  # mean over assets, flat counts 0


def test_raw_iv_never_sells_and_always_short_always_does() -> None:
    meta = _strategy_meta()
    rows = np.arange(len(meta))
    raw = strategy_positions(meta, rows, meta["liv1"].to_numpy())  # decision B5
    assert not raw["short"].any()
    assert np.isnan(sharpe(monthly_pnl(raw)))
    assert strategy_positions(meta, rows, None)["short"].all()


def test_slack_days_measure_overlaps_and_gaps() -> None:
    meta = _strategy_meta()
    pos = strategy_positions(meta, np.arange(len(meta)), None, holding_days=21)
    # January 2016: 20 business days from the 4th; February: 21 (AAA) or 20 (BBB); March: 23
    assert pos["slack_days"].tolist() == [-1, 0, 2, -1, -1, 2]
    summary = overlap_summary(pos)
    assert summary["max_overlap_days"] == 1 and summary["max_gap_days"] == 2


def test_sharpe_on_a_toy_pnl() -> None:
    monthly = pd.Series([0.1, -0.05, 0.2, 0.0])
    # mean 0.0625; squared deviations sum to 0.036875; std (ddof=1) = sqrt(0.036875 / 3)
    assert sharpe(monthly) == pytest.approx(0.0625 / np.sqrt(0.036875 / 3) * np.sqrt(12))


def test_max_drawdown_is_measured_from_zero_on_the_summed_pnl() -> None:
    assert max_drawdown(pd.Series([0.1, -0.3, 0.1, -0.1, 0.4])) == pytest.approx(0.3)
    assert max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(0.2)
    assert max_drawdown(pd.Series([0.1, 0.2])) == 0.0


def test_strategy_summary_reports_the_share_of_short_positions() -> None:
    meta = _strategy_meta()
    yhat_mean = np.where(meta["ticker"] == "AAA", np.log(0.008), np.log(0.02))
    summary = strategy_summary(strategy_positions(meta, np.arange(len(meta)), yhat_mean))
    assert summary["share_short"] == pytest.approx(0.5)
    assert summary["months"] == 3 and summary["positions"] == 6
