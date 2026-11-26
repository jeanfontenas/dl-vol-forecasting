"""Variance risk premium strategy and its Sharpe ratio (metric 6).

On the first trading day of each month, for each asset, sell variance if the
21-day implied variance IV2 = exp(liv1) exceeds the forecast of E[RV]
(mean scale: exp(yhat_mean)); otherwise stay flat. The position is held 21
trading days; its P&L per unit of premium is (IV2 - RV) / IV2 = 1 - exp(y - liv1).

Raw IV is excluded: its yhat_mean is liv1, so it never sells (its Sharpe ratio would be 0/0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def first_trading_days(meta: pd.DataFrame) -> np.ndarray:
    """True on the first row of each (asset, calendar month), in the asset's full calendar."""
    month = meta["date"].dt.to_period("M")
    new_asset = meta["ticker"].ne(meta["ticker"].shift())
    return (new_asset | month.ne(month.shift())).to_numpy()


def month_lengths(meta: pd.DataFrame) -> np.ndarray:
    """Number of trading days in each row's (asset, calendar month)."""
    month = meta["date"].dt.to_period("M")
    return meta.groupby([meta["ticker"], month])["date"].transform("size").to_numpy()


def strategy_positions(meta: pd.DataFrame, rows: np.ndarray, yhat_mean: np.ndarray | None = None,
                       holding_days: int = 21) -> pd.DataFrame:
    """One row per position: the examples of `rows` that fall on a month's first trading day.

    `yhat_mean` is aligned with `rows`; None gives the "always short" reference.
    Columns: ticker, date, month, short, pnl, slack_days. slack_days = trading
    days of the month - holding_days: < 0 means the position overlaps the next
    one, > 0 leaves a gap (a calendar month is not exactly 21 trading days).
    """
    rows = np.asarray(rows)
    is_position = first_trading_days(meta)[rows]
    positions = rows[is_position]
    m = meta.iloc[positions]
    liv1, y = m["liv1"].to_numpy(), m["y"].to_numpy()
    if yhat_mean is None:
        short = np.ones(len(positions), dtype=bool)
    else:
        short = liv1 > np.asarray(yhat_mean)[is_position]  # IV2 > exp(yhat_mean)
    return pd.DataFrame({
        "ticker": m["ticker"].to_numpy(),
        "date": m["date"].to_numpy(),
        "month": m["date"].dt.to_period("M").to_numpy(),
        "short": short,
        "pnl": np.where(short, 1 - np.exp(y - liv1), 0.0),
        "slack_days": month_lengths(meta)[positions] - holding_days,
    })


def monthly_pnl(positions: pd.DataFrame) -> pd.Series:
    """Portfolio P&L per month: mean over the assets present, a flat position counting 0."""
    return positions.groupby("month")["pnl"].mean().sort_index()


def sharpe(monthly: pd.Series, periods_per_year: int = 12) -> float:
    """mean / std (ddof=1) of the monthly P&L x sqrt(12); NaN if the std is 0 (no position)."""
    std = monthly.std(ddof=1)
    if not std > 0:
        return float("nan")
    return float(monthly.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(monthly: pd.Series) -> float:
    """Largest fall of the cumulative P&L from its running peak, starting from 0.

    The cumulative P&L is a sum, not a product: a P&L per unit of premium can be below -1.
    """
    cumulative = np.r_[0.0, np.cumsum(monthly.to_numpy())]
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def strategy_summary(positions: pd.DataFrame, periods_per_year: int = 12) -> dict[str, float]:
    """Metric 6 and the figures reported with it."""
    monthly = monthly_pnl(positions)
    return {
        "months": len(monthly),
        "positions": len(positions),
        "share_short": float(positions["short"].mean()),
        "pnl_mean": float(monthly.mean()),
        "pnl_std": float(monthly.std(ddof=1)),
        "sharpe": sharpe(monthly, periods_per_year),
        "max_drawdown": max_drawdown(monthly),
    }


def overlap_summary(positions: pd.DataFrame) -> dict[str, float]:
    """How often a position overlaps the next one, or leaves a gap."""
    slack = positions["slack_days"]
    return {
        "positions": len(slack),
        "share_overlap": float((slack < 0).mean()),
        "share_exact": float((slack == 0).mean()),
        "share_gap": float((slack > 0).mean()),
        "max_overlap_days": int(max(0, -slack.min())),
        "max_gap_days": int(max(0, slack.max())),
    }
