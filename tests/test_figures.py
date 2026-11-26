"""Figures of the sweep and the 2x2 table (CLAUDE.md section 13; decision of 26/11/2026 on the scale).

Toy tables only: no data, no training. The figures are drawn into memory to make
sure they render, never shown.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from volforecast.figures import common_ylim, hyperparameter_figure, sweep_figures, two_by_two_figure, two_by_two_table
from volforecast.selection import VERDICT_NO, VERDICT_REFERENCE, VERDICT_RETAINED

HAR_IV = 0.381


def _hp(rows: dict[str, tuple[float, float, str]]) -> pd.DataFrame:
    """A toy hp_table: value -> (mean, std, verdict)."""
    table = pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "std", "verdict"])
    return table.rename_axis("value")


TABLES = {
    "arch": _hp({"gru": (0.383, 0.001, VERDICT_REFERENCE), "cnn": (0.404, 0.004, VERDICT_NO)}),
    "info": _hp({"prices": (0.4606, 0.0004, VERDICT_NO), "prices_iv1m": (0.380, 0.001, VERDICT_RETAINED),
                 "full": (0.383, 0.001, VERDICT_REFERENCE)}),
}


def _render(fig: Figure) -> None:
    """Draw the figure into memory: layout and text must work, nothing is shown."""
    fig.savefig(io.BytesIO(), format="png")


def test_common_scale_leaves_out_info_prices_and_covers_everything_else() -> None:
    lo, hi = common_ylim(TABLES, HAR_IV, pad=0.0)
    assert (lo, hi) == pytest.approx((0.379, 0.408))  # prices_iv1m - std, cnn + std
    assert hi < 0.4606  # info=prices is off the scale
    lo, hi = common_ylim(TABLES, HAR_IV, exclude=())
    assert hi > 0.4606 + 0.0004
    lo, hi = common_ylim({"arch": TABLES["arch"]}, 0.370, pad=0.0)
    assert lo == pytest.approx(0.370)  # HAR-IV is always inside the scale


def test_the_off_scale_value_is_an_arrow_with_its_value_written() -> None:
    ylim = common_ylim(TABLES, HAR_IV)
    fig = hyperparameter_figure("info", TABLES["info"], ylim, HAR_IV)
    _render(fig)
    ax = fig.axes[0]
    assert ax.get_ylim() == pytest.approx(ylim)
    assert "0.4606 ± 0.0004" in [t.get_text() for t in ax.texts]  # written beside the arrow
    assert len(ax.containers) == 2  # error bars of prices_iv1m and full only
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["prices", "prices_iv1m\nretained", "full\n(reference)"]  # roles written, not colour alone
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert f"HAR-IV ({HAR_IV:.4f})" in legend and "off the common scale" in legend


def test_every_sweep_figure_has_the_same_scale() -> None:
    figures = sweep_figures(TABLES, HAR_IV)
    assert list(figures) == ["arch", "info"]
    for fig in figures.values():
        _render(fig)
    assert figures["arch"].axes[0].get_ylim() == figures["info"].axes[0].get_ylim()
    assert "off the common scale" not in [t.get_text() for t in figures["arch"].legends[0].get_texts()]


def test_two_by_two_table_and_figure() -> None:
    metrics = pd.DataFrame({"mse_log": [0.50, 0.40, 0.45, 0.36, 9.9]},
                           index=pd.Index(["har_rv", "har_iv", "prices_only", "final", "raw_iv"], name="model"))
    table = two_by_two_table(metrics)
    assert list(table.index) == ["HAR", "network", "network effect (%)"]
    assert list(table.columns) == ["without IV", "with IV", "IV effect (%)"]
    assert table.loc["HAR", "with IV"] == 0.40 and table.loc["network", "without IV"] == 0.45
    assert table.loc["HAR", "IV effect (%)"] == pytest.approx(-20.0)
    assert table.loc["network", "IV effect (%)"] == pytest.approx(-20.0)
    assert table.loc["network effect (%)", "without IV"] == pytest.approx(-10.0)
    assert table.loc["network effect (%)", "with IV"] == pytest.approx(-10.0)
    assert np.isnan(table.loc["network effect (%)", "IV effect (%)"])
    fig = two_by_two_figure(table, "toy")
    _render(fig)
    assert "IV: −20.0 %" in [t.get_text() for t in fig.axes[0].texts]
