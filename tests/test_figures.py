"""Figures of the sweep, the 2x2 table and the test (CLAUDE.md section 13; decision of 26/11/2026 on the scale).

Toy tables only: no data, no training. The figures are drawn into memory to make
sure they render, never shown.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from volforecast.figures import (
    MODEL_LABELS,
    common_ylim,
    config_label,
    hyperparameter_figure,
    pnl_figure,
    regimes_figure,
    scatter_limits,
    spread_labels,
    sweep_figures,
    two_by_two_figure,
    two_by_two_table,
    val_test_figure,
    year_labels,
    years_figure,
)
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


# ------------------------------------------------------------ phase 5: the test figures


def _toy_ranking() -> pd.DataFrame:
    """A toy spearman.csv: three configurations on the scale, info=prices off it."""
    keys = [("reference", "reference"), ("info", "prices"), ("info", "prices_iv1m"), ("window", "66")]
    index = pd.MultiIndex.from_tuples(keys, names=["hp", "value"])
    return pd.DataFrame({"val_mean": [0.383, 0.4606, 0.380, 0.3836], "val_std": [0.001, 0.0004, 0.001, 0.001],
                         "test_mean": [0.420, 0.5100, 0.418, 0.4230], "test_std": [0.002, 0.0010, 0.002, 0.002]},
                        index=index)


SUMMARY = pd.DataFrame({"configurations": [4, 3], "rho": [0.8, -0.5]},
                       index=pd.Index(["all", "without info=prices"], name="subset"))


def test_spread_labels_moves_close_labels_apart_symmetrically() -> None:
    heights = spread_labels([0.50, 0.51, 0.90], 0.05)
    assert heights == pytest.approx([0.48, 0.53, 0.90])  # 0.05 apart, centred on 0.505; 0.90 untouched
    far = spread_labels([0.50, 0.51], 0.05, x=[0.1, 0.9], near=0.2)  # far apart in x: not moved
    assert list(far) == [0.50, 0.51]
    # (0.7 + 0.1) - 0.7 < 0.1 in floating point: a first version looped for ever on this case
    assert spread_labels([0.7, 0.7, 0.7], 0.1) == pytest.approx([0.6, 0.7, 0.8])
    assert spread_labels([0.2, 0.98, 0.98], 0.1, bounds=(0.0, 1.0)) == pytest.approx([0.2, 0.9, 1.0])
    rng = np.random.default_rng(7)  # any input: the order is kept and every gap is at least min_gap
    y = rng.uniform(size=30)
    gaps = np.diff(np.sort(spread_labels(y, 0.05)))
    assert (gaps >= 0.05 - 1e-12).all() and (np.argsort(spread_labels(y, 0.05)) == np.argsort(y)).all()


def test_config_labels_are_short() -> None:
    assert config_label(("reference", "reference")) == "reference"
    assert config_label(("window", "66")) == "window 66"
    assert config_label(("regularization", "none")) == "no regularization"
    assert config_label(("regularization", "wd_1e-3")) == "wd 1e-3"
    assert config_label(("arch", "lstm")) == "lstm"


def test_scatter_limits_leave_out_info_prices() -> None:
    (x0, x1), (y0, y1) = scatter_limits(_toy_ranking(), (0.381, 0.419), pad=0.0)
    assert x0 == pytest.approx(0.379) and y0 == pytest.approx(0.416)  # prices_iv1m - std
    assert x1 == pytest.approx(0.3846 + 0.25 * (0.3846 - 0.379))  # room for the labels
    assert x1 < 0.4606 and y1 < 0.51  # info=prices is off the scale


def test_val_test_figure_draws_an_arrow_for_info_prices_and_writes_rho() -> None:
    fig = val_test_figure(_toy_ranking(), SUMMARY, (0.381, 0.419), ("info", "prices_iv1m"), "toy")
    _render(fig)
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    assert {"reference", "prices_iv1m (final)", "window 66"} <= set(texts)  # every point on the scale is named
    assert any(t.startswith("prices (off the scale)") and "0.4606" in t and "0.5100" in t for t in texts)
    rho = ax.get_title(loc="left")  # under the title, where it hides no point
    assert "ρ = +0.80 (all: 4 configurations)" in rho and "ρ = −0.50 (without info=prices" in rho
    assert len(ax.containers) == 3  # error bars of the 3 configurations on the scale only
    assert "off the scale" in [t.get_text() for t in fig.legends[0].get_texts()]


def _subsets(subsets: list[str], models: list[str]) -> pd.DataFrame:
    """A toy years.csv / regimes.csv: the R2 of model j on subset i is (i + 1) * (j + 1) / 100."""
    return pd.DataFrame([{"subset": s, "model": m, "r2_oos_mse_log": (i + 1) * (j + 1) / 100}
                         for i, s in enumerate(subsets) for j, m in enumerate(models)])


def test_years_figure_has_one_line_per_model_and_says_when_the_last_year_ends() -> None:
    years = ["2020", "2021", "2022"]
    models = ["raw_iv", "gru_reference", "final"]
    fig = years_figure(_subsets(years, models + ["har_iv"]), "toy", last_date="2022-10-15")
    _render(fig)
    ax = fig.axes[0]
    lines = [line for line in ax.lines if len(line.get_xdata()) == len(years)]
    assert len(lines) == 3  # har_iv is the dashed zero line, not a series
    np.testing.assert_allclose(lines[2].get_ydata(), [3.0, 6.0, 9.0])  # final, in %
    assert [t.get_text() for t in ax.get_xticklabels()][-1] == "2022\n(to Oct)"
    assert {MODEL_LABELS[m] for m in models} <= {t.get_text() for t in ax.texts}
    assert year_labels(["2020", "2021"], "2021-12-31") == ["2020", "2021"]  # a complete year


def test_regimes_figure_has_one_bar_per_model_and_subset() -> None:
    subsets = ["high_y", "other_y", "high_liv1", "other_liv1"]
    fig = regimes_figure(_subsets(subsets, ["raw_iv", "gru_reference", "final"]), "toy")
    _render(fig)
    left, right = fig.axes[:2]
    assert len(left.patches) == 6 and len(right.patches) == 6  # 3 models x (top 10 %, others)
    assert sorted(p.get_height() for p in left.patches) == pytest.approx([1, 2, 2, 3, 4, 6])
    assert "+6.0" in [t.get_text() for t in left.texts]  # final, other days: 2 x 3 / 100, in %
    assert "HAR-IV (R² = 0)" in [t.get_text() for t in fig.legends[0].get_texts()]


def test_pnl_figure_draws_the_running_sum_of_the_monthly_pnl() -> None:
    monthly = pd.DataFrame({"har_iv": [0.1, -0.2, 0.3], "final": [0.2, 0.1, -0.4], "always_short": [0.0, 0.5, 0.1]},
                           index=pd.Index(["2020-01", "2020-02", "2020-03"], name="month"))
    fig = pnl_figure(monthly, "toy")
    _render(fig)
    ax = fig.axes[0]
    lines = [line for line in ax.lines if len(line.get_xdata()) == 3]
    assert [line.get_ydata()[-1] for line in lines] == pytest.approx([0.2, -0.1, 0.6])  # a sum, not a product
    assert {"HAR-IV (+0.20)", "final network (−0.10)", "always short (+0.60)"} <= {t.get_text() for t in ax.texts}
