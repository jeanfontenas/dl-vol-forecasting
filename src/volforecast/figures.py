"""Figures shared by notebook 02 and scripts/05_make_figures.py (CLAUDE.md section 13).

- One figure per hyperparameter of the sweep: validation MSE in log of each value
  (mean +/- std over the seeds), HAR-IV dashed, the same vertical scale for the 6.
  The scale leaves out info=prices, drawn as an arrow on the top edge with its
  value written (decision of 26/11/2026).
- The 2x2 table of question 1 (HAR / network, without / with IV), as a table and
  as a dumbbell chart.

Every function returns a matplotlib Figure built without pyplot (no global state,
nothing to close); the caller shows it or saves it. Aggregates only. Trains
nothing: left out of code_hash (decision E5).

Colours (emphasis form): one accent for the retained values, the primary ink for
the reference, a grey for the other values; the role is also written under each
tick, so identity never rests on colour alone.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from volforecast.selection import VERDICT_REFERENCE, VERDICT_RETAINED, Key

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
