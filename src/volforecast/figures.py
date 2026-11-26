"""Figures shared by notebook 02 and scripts/05_make_figures.py (CLAUDE.md section 13).

- One figure per hyperparameter of the sweep: validation MSE in log of each value
  (mean +/- std over the seeds), HAR-IV dashed, the same vertical scale for the 6.
  The scale leaves out info=prices, drawn as an arrow on the top edge with its
  value written (decision of 26/11/2026).
- The 2x2 table of question 1 (HAR / network, without / with IV), as a table and
  as a dumbbell chart.
- Phase 5, from the tables of results/test/: the validation-vs-test scatter of the
  sweep with Spearman's rho (decision D4), the test R2 against HAR-IV by year and
  by regime (decision C5), and the cumulative P&L of the strategy (metric 6).

Every function returns a matplotlib Figure built without pyplot (no global state,
nothing to close); the caller shows it or saves it. Aggregates only. Trains
nothing: left out of code_hash (decision E5).

Colours (emphasis form): one accent for the retained values, the primary ink for
the reference, a grey for the other values; the role is also written under each
tick, so identity never rests on colour alone. The phase 5 figures give each model
one colour, the same in every figure (MODEL_COLOURS: the final network in the accent,
the reference GRU in ink, then the categorical slots 2 to 4 of the dataviz palette,
validated for colour-blind readers), always with a legend and direct labels.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy

from volforecast.selection import REFERENCE_KEY, VERDICT_REFERENCE, VERDICT_RETAINED, Key

ACCENT = "#257de0"     # retained values; "with IV"
INK = "#191919"        # the reference; titles
SECONDARY = "#666666"  # axis text, HAR-IV line, value labels
OTHER = "#8f8f8f"      # values not retained; "without IV"
GRID = "#e7e7e7"       # hairline grid
AXIS = "#c2c2c2"       # axis lines, dumbbell segments
DASH = (0, (4, 3))     # HAR-IV: dashed, a reference level

OFF_SCALE: tuple[Key, ...] = (("info", "prices"),)  # left out of the common scale (section 13)
SCALE_PAD = 0.08  # share of the range added below and above the common scale
HP_TITLES = {"arch": "Architecture", "info": "Information set", "loss": "Training loss",
             "scheme": "Scheme", "window": "Window (trading days)",
             "regularization": "Regularization (wd: weight decay, without dropout)"}
# Question 1: (row, column) of the 2x2 table -> model name in metrics.csv
TWO_BY_TWO = {("HAR", "without IV"): "har_rv", ("HAR", "with IV"): "har_iv",
              ("network", "without IV"): "prices_only", ("network", "with IV"): "final"}
TWO_BY_TWO_LABELS = {"HAR": "HAR-RV / HAR-IV", "network": "network: prices only / final"}

# Phase 5: one colour and one name per model, the same in every figure
MODEL_COLOURS = {"final": ACCENT, "gru_reference": INK, "raw_iv": "#f47230", "har_rv": "#00b894",
                 "prices_only": "#f2a600", "same_info": "#ee7fac", "har_iv": SECONDARY, "always_short": OTHER}
MODEL_LABELS = {"final": "final network", "gru_reference": "reference GRU", "raw_iv": "raw IV",
                "har_rv": "HAR-RV", "har_iv": "HAR-IV", "prices_only": "prices-only network",
                "same_info": "same-information network", "always_short": "always short"}
MODEL_STYLES = {"har_iv": DASH, "always_short": (0, (1, 2))}  # reference levels: dashed or dotted
# Years and regimes: the models with IV only (same_info only when it is not the final network,
# decision B7). HAR-RV and the prices-only network (about -20 to -30 % against HAR-IV) would
# flatten the scale; they stay in the tables (as info=prices, decision of 26/11/2026).
WITH_IV = ("raw_iv", "gru_reference", "final", "same_info")
REGIME_PANELS = {"y": "sorted on y, the realized outcome (C5)", "liv1": "sorted on liv1, the IV known at t"}
LABEL_GAP = 0.05  # minimum vertical distance between two direct labels, as a share of the axis


# ------------------------------------------------------------ common vertical scale


def common_ylim(tables: dict[str, pd.DataFrame], har_iv: float, exclude: Iterable[Key] = OFF_SCALE,
                pad: float = SCALE_PAD) -> tuple[float, float]:
    """One vertical scale for the hyperparameter figures: it covers mean +/- std of every
    value except `exclude`, and the HAR-IV level, plus a margin of `pad` x the range."""
    skip = set(exclude)
    lows, highs = [har_iv], [har_iv]
    for hp, table in tables.items():
        kept = table[[(hp, value) not in skip for value in table.index]]
        std = kept["std"].fillna(0.0)  # a single seed has no std: its mean only
        lows.extend(kept["mean"] - std)
        highs.extend(kept["mean"] + std)
    lo, hi = min(lows), max(highs)
    margin = pad * (hi - lo)
    return lo - margin, hi + margin


# ------------------------------------------------------------ one figure per hyperparameter


def _colour(verdict: str) -> str:
    """Emphasis: ink for the reference, the accent for a retained value, grey otherwise."""
    return {VERDICT_REFERENCE: INK, VERDICT_RETAINED: ACCENT}.get(verdict, OTHER)


def _tick_label(value: str, verdict: str) -> str:
    """The value under its tick, as named in sweep.yaml, and its role on a second line."""
    role = {VERDICT_REFERENCE: "(reference)", VERDICT_RETAINED: "retained"}.get(verdict)
    return f"{value}\n{role}" if role else value


def _style_axes(ax: Axes) -> None:
    """Recessive chrome: horizontal hairline grid, no top or right frame, grey axis text."""
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.tick_params(axis="x", length=0)


def _draw_off_scale(ax: Axes, x: int, row: pd.Series, above: bool) -> None:
    """A value off the common scale: an arrow on the edge, its value written beside it."""
    edge, tail = (1.0, 0.82) if above else (0.0, 0.18)
    on_edge = ax.get_xaxis_transform()  # x in data units, y in axes fraction (0 bottom, 1 top)
    ax.annotate("", xy=(x, edge), xytext=(x, tail), xycoords=on_edge, textcoords=on_edge,
                arrowprops={"arrowstyle": "-|>", "color": _colour(row["verdict"]), "linewidth": 2})
    spread = f" ± {row['std']:.4f}" if np.isfinite(row["std"]) else ""
    ax.text(x, tail - 0.03 if above else tail + 0.03, f"{row['mean']:.4f}{spread}", transform=on_edge,
            ha="center", va="top" if above else "bottom", fontsize=8.5, color=SECONDARY)


def _draw_value(ax: Axes, x: int, row: pd.Series, ylim: tuple[float, float]) -> bool:
    """One value: its mean +/- std, or an arrow if its mean is off the scale (returns True)."""
    lo, hi = ylim
    if not lo <= row["mean"] <= hi:
        _draw_off_scale(ax, x, row, above=row["mean"] > hi)
        return True
    std = row["std"] if np.isfinite(row["std"]) else 0.0
    # small dot and caps: a std of 0.001 is only a few points high on the common scale
    ax.errorbar(x, row["mean"], yerr=std, fmt="o", color=_colour(row["verdict"]), markersize=6,
                markeredgewidth=0, elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)
    return False


def _legend_handles(har_iv: float, off_scale: bool) -> list[Line2D]:
    """The same key under every hyperparameter figure."""
    def dot(colour: str, label: str) -> Line2D:
        return Line2D([], [], marker="o", linestyle="none", markersize=7, color=colour, label=label)

    handles = [dot(INK, "reference"), dot(ACCENT, "retained (step 5)"), dot(OTHER, "not retained"),
               Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=DASH, label=f"HAR-IV ({har_iv:.4f})")]
    if off_scale:
        handles.append(Line2D([], [], marker=r"$\uparrow$", linestyle="none", markersize=9, color=OTHER,
                              label="off the common scale"))
    return handles


def hyperparameter_figure(hp: str, table: pd.DataFrame, ylim: tuple[float, float], har_iv: float) -> Figure:
    """One figure of section 13 from selection.hp_table: validation MSE in log of each value
    (mean +/- std over the seeds) on the common scale `ylim`, HAR-IV dashed."""
    fig = Figure(figsize=(6.4, 3.6), layout="constrained")
    ax = fig.subplots()
    arrows = [_draw_value(ax, x, row, ylim) for x, (_, row) in enumerate(table.iterrows())]
    ax.axhline(har_iv, color=SECONDARY, linewidth=1.2, linestyle=DASH, zorder=2)
    ax.set_xticks(range(len(table)), [_tick_label(v, r) for v, r in zip(table.index, table["verdict"])])
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter("{x:.3f}")
    ax.set_ylabel("validation MSE in log\n(mean ± std over the seeds)", color=SECONDARY, fontsize=9)
    ax.set_title(HP_TITLES.get(hp, hp), loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    fig.legend(handles=_legend_handles(har_iv, any(arrows)), loc="outside lower center", ncol=5,
               frameon=False, fontsize=8.5, handletextpad=0.3, columnspacing=1.0)
    return fig


def sweep_figures(tables: dict[str, pd.DataFrame], har_iv: float) -> dict[str, Figure]:
    """The figures of the sweep, one per hyperparameter, on one common vertical scale."""
    ylim = common_ylim(tables, har_iv)
    return {hp: hyperparameter_figure(hp, table, ylim, har_iv) for hp, table in tables.items()}


# ------------------------------------------------------------ the 2x2 table (question 1)


def two_by_two_table(metrics: pd.DataFrame, column: str = "mse_log") -> pd.DataFrame:
    """Question 1 from metrics.csv (index: model): HAR and the network, without and with IV;
    the change brought by the IV (last column) and by the network (last row), in %."""
    cells = pd.Series({key: float(metrics.loc[model, column]) for key, model in TWO_BY_TWO.items()})
    table = cells.unstack().loc[["HAR", "network"], ["without IV", "with IV"]]
    network_effect = 100 * (table.loc["network"] / table.loc["HAR"] - 1)
    table["IV effect (%)"] = 100 * (table["with IV"] / table["without IV"] - 1)
    table.loc["network effect (%)"] = [*network_effect, np.nan]
    return table


def two_by_two_figure(table: pd.DataFrame, title: str) -> Figure:
    """The 2x2 table as a dumbbell: per row, the metric without IV (grey) and with IV
    (accent), each value written below its dot, the IV effect above the segment."""
    fig = Figure(figsize=(6.4, 2.4), layout="constrained")
    ax = fig.subplots()
    rows = list(TWO_BY_TWO_LABELS)
    for y, row in enumerate(rows):
        without, with_iv = table.loc[row, "without IV"], table.loc[row, "with IV"]
        ax.plot([with_iv, without], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)
        for x, colour in ((without, OTHER), (with_iv, ACCENT)):
            ax.plot(x, y, "o", color=colour, markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.annotate(f"{x:.4f}", (x, y), xytext=(0, -9), textcoords="offset points",
                        ha="center", va="top", fontsize=8.5, color=SECONDARY)
        effect = f"{table.loc[row, 'IV effect (%)']:+.1f}".replace("-", "−")  # a true minus sign
        ax.annotate(f"IV: {effect} %", ((without + with_iv) / 2, y),
                    xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [TWO_BY_TWO_LABELS[r] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)  # first row on top
    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", markersize=7, color=c, label=label)
                        for c, label in ((OTHER, "without IV"), (ACCENT, "with IV"))],
               loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
    return fig


# ------------------------------------------------------------ phase 5: shared helpers


def _pool_adjacent(z: np.ndarray) -> np.ndarray:
    """The non-decreasing sequence closest to z in least squares ("pool adjacent violators":
    two neighbours in the wrong order are replaced by their mean, until none is left)."""
    blocks: list[list[float]] = []  # [mean, size] of each pooled block
    for value in z:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m2, n2), (m1, n1) = blocks.pop(), blocks.pop()
            blocks.append([(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2])
    return np.repeat([b[0] for b in blocks], [int(b[1]) for b in blocks])


def _x_groups(x: np.ndarray, near: float) -> list[np.ndarray]:
    """Indices of the points grouped by x: a new group starts after a gap of at least `near`."""
    order = np.argsort(x, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(x[order]) >= near) + 1)


def _within(h: np.ndarray, gap: float, low: float, high: float) -> np.ndarray:
    """Sorted heights pushed below `high` from the top, then above `low` from the bottom, each
    label moving only if it must, and the gaps kept (the bottom wins if both cannot hold)."""
    h = h.copy()
    h[-1] = min(h[-1], high)
    for i in range(len(h) - 2, -1, -1):
        h[i] = min(h[i], h[i + 1] - gap)
    h[0] = max(h[0], low)
    for i in range(1, len(h)):
        h[i] = max(h[i], h[i - 1] + gap)
    return h


def spread_labels(y: Iterable[float], min_gap: float, x: Iterable[float] | None = None,
                  near: float = np.inf, bounds: tuple[float, float] | None = None) -> np.ndarray:
    """Heights for direct labels, in the order of their points: the closest to the points (least
    squares) that keep labels `min_gap` apart when their points are less than `near` apart in x.
    With h_i - i * min_gap non-decreasing, this is an isotonic regression. The labels are then
    kept inside `bounds` (low, high) if given."""
    y = np.asarray(list(y), dtype=float)
    x = np.zeros_like(y) if x is None else np.asarray(list(x), dtype=float)
    heights = y.copy()
    for group in _x_groups(x, near):
        order = group[np.argsort(y[group], kind="stable")]  # lowest point first
        steps = min_gap * np.arange(len(order))
        h = _pool_adjacent(y[order] - steps) + steps
        heights[order] = h if bounds is None else _within(h, min_gap, *bounds)
    return heights


def _present(models: Iterable[str], table: pd.DataFrame) -> list[str]:
    """The models of `models` that the table has, in the order of `models`."""
    found = set(table["model"])
    return [m for m in models if m in found]


def _model_handles(models: Iterable[str], line: bool = True) -> list[Line2D]:
    """Legend entries: the colour (and dash) of each model, with its name."""
    return [Line2D([], [], color=MODEL_COLOURS[m], linewidth=2 if line else 0, marker="o",
                   markersize=6, linestyle=MODEL_STYLES.get(m, "-") if line else "none", label=MODEL_LABELS[m])
            for m in models]


def _har_iv_zero(ax: Axes) -> None:
    """HAR-IV, the reference of R2: the dashed zero line (named in the legend, _har_iv_handle)."""
    ax.axhline(0, color=SECONDARY, linewidth=1.2, linestyle=DASH, zorder=2)


def _har_iv_handle() -> Line2D:
    """The legend entry of the dashed zero line."""
    return Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=DASH, label="HAR-IV (R² = 0)")


# ------------------------------------------------------------ validation vs test (decision D4)


def config_label(key: Key) -> str:
    """Short name of a sweep configuration on the scatter, e.g. ("window", "66") -> "window 66"."""
    hp, value = key
    if key == REFERENCE_KEY:
        return "reference"
    if hp == "window":
        return f"window {value}"
    if hp == "regularization":
        return "no regularization" if value == "none" else value.replace("_", " ")
    return value


def _span(mean: pd.Series, std: pd.Series, level: float, pad: float) -> tuple[float, float]:
    """Limits covering mean +/- std and a reference level, plus a margin of `pad` x the range."""
    lo = min((mean - std.fillna(0.0)).min(), level)
    hi = max((mean + std.fillna(0.0)).max(), level)
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def scatter_limits(ranking: pd.DataFrame, har_iv: tuple[float, float], exclude: Iterable[Key] = OFF_SCALE,
                   pad: float = SCALE_PAD) -> tuple[tuple[float, float], tuple[float, float]]:
    """x (validation) and y (test) limits of the scatter: every configuration but `exclude`,
    and the HAR-IV levels; the x axis gets 25 % more room on the right for the labels."""
    skip = set(exclude)
    kept = ranking[[key not in skip for key in ranking.index]]
    x0, x1 = _span(kept["val_mean"], kept["val_std"], har_iv[0], pad)
    return (x0, x1 + 0.25 * (x1 - x0)), _span(kept["test_mean"], kept["test_std"], har_iv[1], pad)


def _scatter_colour(key: Key, final: Key) -> str:
    """The final configuration in the accent, the reference in ink, the others in grey."""
    return ACCENT if key == final else INK if key == REFERENCE_KEY else OTHER


def _draw_corner_arrow(ax: Axes, key: Key, row: pd.Series, u: float, v: float, colour: str) -> None:
    """A configuration off the scale: an arrow towards it on the edge, its values written."""
    head = np.clip([u, v], 0.0, 1.0)
    direction = np.array([u, v]) - 0.5
    tail = head - 0.12 * direction / np.linalg.norm(direction)
    ax.annotate("", xy=tuple(head), xytext=tuple(tail), xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 2})
    ax.text(tail[0] - 0.01, tail[1], f"{config_label(key)} (off the scale)\nval {row['val_mean']:.4f}, "
            f"test {row['test_mean']:.4f}", transform=ax.transAxes, ha="right", va="center",
            fontsize=7.5, color=SECONDARY)


def _draw_config(ax: Axes, key: Key, row: pd.Series, final: Key, xlim: tuple[float, float],
                 ylim: tuple[float, float]) -> tuple[float, float] | None:
    """One configuration: mean +/- std on both splits, or an arrow if it is off the scale.
    Returns its position in axes fraction (0 to 1), None when drawn as an arrow."""
    u = (row["val_mean"] - xlim[0]) / (xlim[1] - xlim[0])
    v = (row["test_mean"] - ylim[0]) / (ylim[1] - ylim[0])
    colour = _scatter_colour(key, final)
    if not (0 <= u <= 1 and 0 <= v <= 1):
        _draw_corner_arrow(ax, key, row, u, v, colour)
        return None
    bars = ax.errorbar(row["val_mean"], row["test_mean"], xerr=row["val_std"], yerr=row["test_std"], fmt="o",
                       color=colour, markersize=6, markeredgewidth=0, elinewidth=0.8, capsize=0, zorder=4)
    for line in bars.lines[2]:  # the error bars, lighter than their dot: labels stay readable over them
        line.set_alpha(0.45)
    return u, v


def _label_points(ax: Axes, points: dict[Key, tuple[float, float]], final: Key) -> None:
    """A name beside every point, spread so that labels never overlap (a hairline joins a
    label pushed away from its point); the final and reference configurations in bold ink."""
    keys = list(points)
    u, v = (np.array([points[k][i] for k in keys]) for i in (0, 1))
    heights = spread_labels(v, 0.75 * LABEL_GAP, x=u, near=0.2, bounds=(0.02, 0.98))
    for key, x, y, h in zip(keys, u, v, heights):
        if abs(h - y) > 1e-3:
            ax.plot([x, x + 0.012], [y, h], transform=ax.transAxes, color=AXIS, linewidth=0.6, zorder=2)
        strong = key in (final, REFERENCE_KEY)
        label = config_label(key) + (" (final)" if key == final and key != REFERENCE_KEY else "")
        ax.text(x + 0.015, h, label, transform=ax.transAxes, va="center", fontsize=7.5,
                color=INK if strong else SECONDARY, weight="bold" if strong else "normal", zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.3})


def _rho_text(summary: pd.DataFrame) -> str:
    """Spearman's rho of decision D4, one part per subset of configurations, on two lines."""
    parts = []
    for subset, row in summary.iterrows():
        rho = f"{row['rho']:+.2f}".replace("-", "−")  # a true minus sign
        parts.append(f"ρ = {rho} ({subset}: {int(row['configurations'])} configurations)")
    return "Spearman, validation vs test ranks:\n" + "; ".join(parts)


def _scatter_legend(fig: Figure, off_scale: bool) -> None:
    """The key under the scatter."""
    def dot(colour: str, label: str) -> Line2D:
        return Line2D([], [], marker="o", linestyle="none", markersize=7, color=colour, label=label)

    handles = [dot(ACCENT, "final"), dot(INK, "reference"), dot(OTHER, "other configurations"),
               Line2D([], [], color=SECONDARY, linewidth=1.2, linestyle=DASH, label="HAR-IV (val | test)")]
    if off_scale:
        handles.append(Line2D([], [], marker=r"$\nearrow$", linestyle="none", markersize=9, color=OTHER,
                              label="off the scale"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.0)


def val_test_figure(ranking: pd.DataFrame, summary: pd.DataFrame, har_iv: tuple[float, float],
                    final: Key, title: str) -> Figure:
    """Decision D4: every sweep configuration at (validation, test) mean MSE in log, +/- std
    over the seeds; HAR-IV's two levels dashed; Spearman's rho written. `ranking` and `summary`
    come from evaluation.sweep_ranking and spearman_summary (results/test/spearman*.csv)."""
    fig = Figure(figsize=(7.2, 6.4), layout="constrained")
    ax = fig.subplots()
    xlim, ylim = scatter_limits(ranking, har_iv)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    drawn = {key: _draw_config(ax, key, row, final, xlim, ylim) for key, row in ranking.iterrows()}
    _label_points(ax, {k: p for k, p in drawn.items() if p is not None}, final)
    ax.axvline(har_iv[0], color=SECONDARY, linewidth=1.2, linestyle=DASH, zorder=2)
    ax.axhline(har_iv[1], color=SECONDARY, linewidth=1.2, linestyle=DASH, zorder=2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter("{x:.3f}")
    ax.set_xlabel("validation MSE in log (mean ± std over the seeds)", color=SECONDARY, fontsize=9)
    ax.set_ylabel("test MSE in log (mean ± std over the seeds)", color=SECONDARY, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    ax.set_title(_rho_text(summary), loc="left", fontsize=8.5, color=INK)  # under the title, over no point
    _style_axes(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(axis="x", length=3)
    _scatter_legend(fig, any(p is None for p in drawn.values()))
    return fig


# ------------------------------------------------------------ test by year and by regime (step 10)


def _end_labels(ax: Axes, x_last: float, values: dict[str, float], with_value: str | None = None) -> None:
    """Direct labels at the right end of the lines, spread so that they never overlap;
    `with_value` (a format such as "{:+.2f}") adds the last value to each name."""
    lo, hi = ax.get_ylim()
    margin = 0.02 * (hi - lo)
    heights = spread_labels(values.values(), LABEL_GAP * (hi - lo), bounds=(lo + margin, hi - margin))
    beside = offset_copy(ax.transData, fig=ax.figure, x=6, units="points")  # 6 points right of the end
    for (model, value), h in zip(values.items(), heights):
        text = MODEL_LABELS[model]
        if with_value:
            text += " (" + with_value.format(value).replace("-", "−") + ")"
        ax.text(x_last, h, text, transform=beside, va="center", fontsize=8, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})  # over a crossing line


def year_labels(years: list[str], last_date: str | None = None) -> list[str]:
    """Tick labels of the years; a last year that ends before December says up to when."""
    labels = list(years)
    if last_date is not None and labels:
        end = pd.Timestamp(last_date)
        if str(end.year) == labels[-1] and end.month < 12:
            labels[-1] = f"{labels[-1]}\n(to {end:%b})"
    return labels


def years_figure(years: pd.DataFrame, title: str, models: Iterable[str] = WITH_IV,
                 last_date: str | None = None, metric: str = "r2_oos_mse_log") -> Figure:
    """Step 10: R2 against HAR-IV (the dashed zero line) of each model, year by year, from
    years.csv (columns subset, model, metric)."""
    models = _present(models, years)
    wide = years.pivot(index="subset", columns="model", values=metric)
    order = sorted(wide.index, key=str)
    x = np.arange(len(order))
    fig = Figure(figsize=(6.4, 3.8), layout="constrained")
    ax = fig.subplots()
    _har_iv_zero(ax)
    for m in models:
        ax.plot(x, 100 * wide.loc[order, m].to_numpy(), color=MODEL_COLOURS[m], linewidth=2, marker="o",
                markersize=5, linestyle=MODEL_STYLES.get(m, "-"), zorder=3)
    ax.set_xlim(-0.4, len(order) + 0.9)  # room on the right for the labels
    _end_labels(ax, x[-1], {m: 100 * float(wide.loc[order[-1], m]) for m in models})
    ax.set_xticks(x, year_labels([str(y) for y in order], last_date))
    ax.yaxis.set_major_formatter("{x:+.0f} %")
    ax.set_ylabel("R² against HAR-IV, MSE in log", color=SECONDARY, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    fig.legend(handles=[*_model_handles(models), _har_iv_handle()], loc="outside lower center",
               ncol=min(4, len(models) + 1), frameon=False, fontsize=8.5)
    return fig


def _regime_bars(ax: Axes, regimes: pd.DataFrame, column: str, models: list[str], metric: str) -> None:
    """One panel: for the top 10 % of days and the other days, one bar per model, its value
    written (in %, the unit of the axis)."""
    values = regimes.set_index(["subset", "model"])[metric]
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        xs = np.arange(2) + (i - (len(models) - 1) / 2) * width
        heights = [100 * float(values[(f"{kind}_{column}", m)]) for kind in ("high", "other")]
        ax.bar(xs, heights, width=width, color=MODEL_COLOURS[m], edgecolor="white", linewidth=1, zorder=3)
        for xx, h in zip(xs, heights):
            ax.annotate(f"{h:+.1f}".replace("-", "−"), (xx, h), xytext=(0, 2 if h >= 0 else -2),
                        textcoords="offset points", ha="center", va="bottom" if h >= 0 else "top",
                        fontsize=7, color=SECONDARY)
    ax.set_xticks(range(2), ["top 10 % of days\n(per asset)", "other 90 %"])


def regimes_figure(regimes: pd.DataFrame, title: str, models: Iterable[str] = WITH_IV,
                   metric: str = "r2_oos_mse_log") -> Figure:
    """Step 10 (decision C5): R2 against HAR-IV in and out of the top 10 % of days of every
    asset, sorted on y (left) and on liv1 (right), from regimes.csv."""
    models = _present(models, regimes)
    fig = Figure(figsize=(6.8, 3.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (column, panel) in zip(axes, REGIME_PANELS.items()):
        _har_iv_zero(ax)
        _regime_bars(ax, regimes, column, models, metric)
        ax.set_title(panel, loc="left", fontsize=9, color=INK)
        _style_axes(ax)
    axes[0].yaxis.set_major_formatter("{x:+.0f} %")
    axes[0].set_ylabel("R² against HAR-IV, MSE in log", color=SECONDARY, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    handles = [Patch(facecolor=MODEL_COLOURS[m], label=MODEL_LABELS[m]) for m in models]
    fig.legend(handles=[*handles, _har_iv_handle()], loc="outside lower center",
               ncol=min(4, len(models) + 1), frameon=False, fontsize=8.5)
    return fig


# ------------------------------------------------------------ the strategy (metric 6)


def pnl_figure(monthly: pd.DataFrame, title: str) -> Figure:
    """Metric 6: the cumulative P&L of each strategy, the running sum of its monthly portfolio
    P&L (per unit of premium: a sum, not a product, section 8), from strategy_monthly.csv
    (index: month such as "2020-01", one column per strategy)."""
    cumulative = monthly.cumsum()
    months = pd.PeriodIndex(monthly.index, freq="M").to_timestamp()  # the month the position opens
    fig = Figure(figsize=(6.4, 4.0), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    for m in cumulative.columns:
        ax.plot(months, cumulative[m].to_numpy(), color=MODEL_COLOURS.get(m, OTHER),
                linewidth=2, linestyle=MODEL_STYLES.get(m, "-"), zorder=3)
    first, last = months[0], months[-1]
    ax.set_xlim(first, last + (last - first) * 0.32)  # room on the right for the labels...
    years = range(first.year, last.year + 1)
    ax.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in years], [str(y) for y in years])  # ...no year after
    _end_labels(ax, ax.xaxis.convert_units(last), cumulative.iloc[-1].to_dict(), with_value="{:+.2f}")
    ax.yaxis.set_major_formatter("{x:+.1f}")
    ax.set_ylabel("cumulative P&L\n(sum of monthly P&L, per unit of premium)", color=SECONDARY, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style_axes(ax)
    ax.tick_params(axis="x", length=3)
    fig.legend(handles=_model_handles(cumulative.columns), loc="outside lower center", ncol=3,
               frameon=False, fontsize=8.5)
    return fig
