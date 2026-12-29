"""Plots used by the notebooks. All colours come from one validated palette."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def supply_curve(demands, lams, title="System lambda vs. demand"):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(demands, lams, color=SERIES[0], linewidth=2)
    _style(ax, title, "Demand (MW)", "Lambda ($/MWh)")
    fig.tight_layout()
    return fig


def cost_bracket(points, chord, tangent, true_cost):
    """Model cost of the chord and tangent approximations, relative to the true optimum."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(points, [c - true_cost for c in chord], color=SERIES[0], linewidth=2, marker="o", label="Chords (book's LP)")
    ax.plot(points, [c - true_cost for c in tangent], color=SERIES[1], linewidth=2, marker="o", label="Tangents")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1)
    _style(ax, "Model cost minus true optimum: the two approximations bracket it",
           "Number of segments or tangent points", "$/h (symlog scale)")
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    return fig


def schedule(sched, title="Commitment", hour_labels=None):
    """`sched` maps a unit to an on/off string, one character per hour."""
    units = list(sched)
    grid = np.array([[int(c) for c in sched[u]] for u in units])
    fig, ax = plt.subplots(figsize=(max(5, 0.32 * grid.shape[1] + 1.5), 0.42 * len(units) + 1.2))
    cmap = LinearSegmentedColormap.from_list("onoff", ["#f0efec", SERIES[0]])
    ax.pcolormesh(grid, cmap=cmap, vmin=0, vmax=1, edgecolors="#fcfcfb", linewidth=2)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(units)) + 0.5, [f"Unit {u}" for u in units])
    hours = hour_labels or list(range(1, grid.shape[1] + 1))
    ax.set_xticks(np.arange(grid.shape[1]) + 0.5, hours, fontsize=8)
    ax.set_title(f"{title}  (blue = on, grey = off)", loc="left", color=INK, fontsize=12)
    ax.set_xlabel("Hour", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    return fig


def lmp_heatmap(lmp, buses, hours, title="LMP by bus and hour"):
    """`lmp` maps (bus, hour) to $/MWh. Hour labels on the chart count from 1."""
    data = np.array([[float(lmp[b, t]) for t in hours] for b in buses])
    fig, ax = plt.subplots(figsize=(max(6, 0.34 * len(hours) + 2), 0.42 * len(buses) + 1.5))
    mesh = ax.pcolormesh(data, cmap=BLUES, edgecolors="#fcfcfb", linewidth=2)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(buses)) + 0.5, [f"Bus {b}" for b in buses])
    ax.set_xticks(np.arange(len(hours)) + 0.5, [t + 1 for t in hours], fontsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel("Hour", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("$/MWh", color=MUTED)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    return fig
