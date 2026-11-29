"""Static figures of the motivation report (matplotlib, light surface, for slides).

Colour does one job per figure: a diverging blue/red scale around the default budget
for the sweep heat maps, one hue for single-series marks, a one-hue ordinal ramp for
ordered classes, and the first categorical slots (fixed order) for datasets or kinds.
Every figure has a table twin (CSV) written by report.py.
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDINAL5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # one hue, light -> dark
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#e34948", NEUTRAL, "#2a78d6"])
DPI = 160

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "legend.frameon": False,
})


# --------------------------------------------------------------------------- helpers
def _axes(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)


def _ink_on(color):
    """Near-black or white text for a label inside a fill."""
    r, g, b = to_rgb(color)
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "#ffffff"


def _px(ax):
    """(data units per pixel along x, along y) for a 100-dpi pixel. Layout must be final."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    scale = ax.figure.dpi / 100
    return scale / abs(x1 - x0), scale / abs(y1 - y0)


_ROUNDED = {"all": {"sw", "se", "ne", "nw"}, "right": {"se", "ne"}, "left": {"sw", "nw"},
            "top": {"nw", "ne"}, "none": set()}


def _block(ax, x0, x1, y0, y1, color, corners="all", radius_px=4):
    """Filled rectangle whose chosen corners are rounded by ``radius_px`` pixels.

    Bars are rounded at the data end and square at the baseline. Call after
    ``fig.canvas.draw()`` so that the data-to-pixel scale is final.
    """
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    ux, uy = _px(ax)
    rx, ry = min(radius_px * ux, (x1 - x0) / 2), min(radius_px * uy, (y1 - y0) / 2)
    k = 1 - 0.5523  # distance of a Bezier control point from the corner, in radii
    rounded = _ROUNDED[corners]
    # corner -> (sharp point, curve start, control 1, control 2, curve end), counter-clockwise
    spec = {
        "se": ((x1, y0), (x1 - rx, y0), (x1 - rx * k, y0), (x1, y0 + ry * k), (x1, y0 + ry)),
        "ne": ((x1, y1), (x1, y1 - ry), (x1, y1 - ry * k), (x1 - rx * k, y1), (x1 - rx, y1)),
        "nw": ((x0, y1), (x0 + rx, y1), (x0 + rx * k, y1), (x0, y1 - ry * k), (x0, y1 - ry)),
        "sw": ((x0, y0), (x0, y0 + ry), (x0, y0 + ry * k), (x0 + rx * k, y0), (x0 + rx, y0)),
    }
    start = spec["sw"][4] if "sw" in rounded else spec["sw"][0]
    verts, codes = [start], [Path.MOVETO]
    for name in ("se", "ne", "nw", "sw"):
        sharp, a, c1, c2, b = spec[name]
        if name in rounded:
            verts += [a, c1, c2, b]
            codes += [Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        else:
            verts.append(sharp)
            codes.append(Path.LINETO)
    verts.append(start)
    codes.append(Path.CLOSEPOLY)
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def _swatches(colors):
    return [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]


def _grid_shape(n):
    cols = n if n <= 3 else 2 if n == 4 else 3
    return math.ceil(n / cols), cols


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# --------------------------------------------------------------------------- 1. sweep heat maps
def sweep_heatmaps(path, panels, title):
    """panels: [{"name", "subtitle", "depths", "sizes", "gain": [depths, sizes] in % vs default,
                 "default": (depth, size), "best": (depth, size)}]"""
    rows, cols = _grid_shape(len(panels))
    lim = max(2.0, max(float(np.nanmax(np.abs(np.asarray(p["gain"], dtype=float)))) for p in panels))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols + 0.9, 3.6 * rows + 0.9), squeeze=False,
                             constrained_layout=True)
    mesh = None
    for ax, p in zip(axes.ravel(), panels):
        gain = np.asarray(p["gain"], dtype=float)
        mesh = ax.pcolormesh(gain, cmap=DIVERGING, vmin=-lim, vmax=lim, edgecolors=SURFACE, linewidth=2)
        ax.set_xticks(np.arange(len(p["sizes"])) + 0.5, p["sizes"])
        ax.set_yticks(np.arange(len(p["depths"])) + 0.5, p["depths"])
        ax.set_xlabel("verified candidates (--total-token)")
        ax.set_ylabel("draft depth (--depth)")
        ax.set_title(p["name"], pad=18 if p.get("subtitle") else 6)
        if p.get("subtitle"):
            ax.text(0, 1.02, p["subtitle"], transform=ax.transAxes, color=INK2, fontsize=8, va="bottom")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        for i, d in enumerate(p["depths"]):
            for j, n in enumerate(p["sizes"]):
                if np.isnan(gain[i, j]):
                    continue
                ink = _ink_on(DIVERGING((gain[i, j] + lim) / (2 * lim)))
                tag = "default" if (d, n) == tuple(p["default"]) else "best" if (d, n) == tuple(p["best"]) else ""
                ax.text(j + 0.5, i + 0.5 + (0.12 if tag else 0), f"{gain[i, j]:+.1f}", ha="center",
                        va="center", color=ink, fontsize=8, fontweight="bold" if tag else "normal")
                if tag:
                    ax.text(j + 0.5, i + 0.24, tag, ha="center", va="center", color=ink, fontsize=6.5)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    bar = fig.colorbar(mesh, ax=axes, shrink=0.7, pad=0.02)
    bar.set_label("throughput vs default budget (%)", color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    _save(fig, path)


# --------------------------------------------------------------------------- 2. curves
def budget_curves(path, depth_curves, size_curves, default, noise_pct=None):
    """Gain vs default along the depth axis (default size) and the size axis (default depth).

    depth_curves / size_curves: {dataset: (x values, gain %)}; one line per dataset
    (at most four datasets keep the palette's adjacent-pair guarantees).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True, sharey=True)
    specs = [(axes[0], depth_curves, "draft depth (--depth)", f"Depth, at {default[1]} verified candidates"),
             (axes[1], size_curves, "verified candidates (--total-token)", f"Size, at depth {default[0]}")]
    for ax, curves, xlabel, title in specs:
        _axes(ax)
        if noise_pct:
            ax.axhspan(-noise_pct, noise_pct, color=GRID, zorder=0, linewidth=0)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for k, (name, (xs, ys)) in enumerate(curves.items()):
            ax.plot(xs, ys, color=SERIES[k % len(SERIES)], linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, solid_capstyle="round", zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_xticks(sorted({x for xs, _ in curves.values() for x in xs}))
    axes[0].set_ylabel("throughput vs default budget (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if noise_pct:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=GRID))
        labels.append(f"timing noise (A/A, ±{noise_pct:.1f}%)")
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5))
    _save(fig, path)


# --------------------------------------------------------------------------- 3. stacked shares
def stacked_shares(path, names, shares, class_labels, title, xlabel):
    """One horizontal bar per dataset, split into at most five ordered classes (one-hue ramp)."""
    n_class = len(class_labels)
    if n_class > len(ORDINAL5):
        raise ValueError("at most five ordered classes; fold the tail into one class")
    colors = ORDINAL5[:n_class] if n_class > 3 else ORDINAL5[::2][:n_class]
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(names) + 1.7), constrained_layout=True)
    _axes(ax, grid=None)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.spines["left"].set_visible(False)
    fig.legend(_swatches(colors), class_labels, loc="outside lower center", ncol=n_class)
    fig.canvas.draw()
    ux, uy = _px(ax)
    h, gap = min(24 * uy, 0.7), 2 * ux
    for i, row in enumerate(shares):
        left = 0.0
        for k, share in enumerate(row):
            width = 100 * share
            if width > gap * 1.5:
                _block(ax, left + gap / 2, left + width - gap / 2, i - h / 2, i + h / 2, colors[k])
                if width >= 6:
                    ax.text(left + width / 2, i, f"{width:.0f}%", ha="center", va="center",
                            color=_ink_on(colors[k]), fontsize=8, zorder=4)
            left += width
    _save(fig, path)


# --------------------------------------------------------------------------- 4. ladder
LADDER_KINDS = [("fixed", "one fixed budget", SERIES[0]), ("causal", "rule on draft confidence", SERIES[1]),
                ("oracle", "hindsight oracle (upper bound, not achievable)", SERIES[2])]


def headroom_ladder(path, panels, title):
    """panels: [{"name", "rows": [{"label", "kind", "gain"}]}]; gain in % vs default (simulated)."""
    color = {k: c for k, _, c in LADDER_KINDS}
    rows, cols = _grid_shape(len(panels))
    n_bars = max(len(p["rows"]) for p in panels)
    hi = max(1.0, max(r["gain"] for p in panels for r in p["rows"]))
    lo = min(0.0, min(r["gain"] for p in panels for r in p["rows"]))
    span = hi - lo
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, (0.34 * n_bars + 1.1) * rows + 0.9),
                             squeeze=False, constrained_layout=True)
    for ax, p in zip(axes.ravel(), panels):
        _axes(ax, grid="x")
        labels = [r["label"] for r in p["rows"]]
        ax.set_ylim(len(labels) - 0.4, -0.6)
        ax.set_xlim(lo - span * 0.12, hi + span * 0.18)
        ax.set_yticks(range(len(labels)), labels, color=INK2)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.spines["left"].set_visible(False)
        ax.set_title(p["name"])
        ax.set_xlabel("simulated throughput vs default budget (%)")
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.legend(_swatches([c for _, _, c in LADDER_KINDS]), [n for _, n, _ in LADDER_KINDS],
               loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.canvas.draw()
    for ax, p in zip(axes.ravel(), panels):
        h = min(16 * _px(ax)[1], 0.7)
        for i, r in enumerate(p["rows"]):
            g = r["gain"]
            if abs(g) > 1e-9:
                _block(ax, 0, g, i - h / 2, i + h / 2, color[r["kind"]], "right" if g > 0 else "left")
            ax.text(g + span * 0.012 * (1 if g >= 0 else -1), i, f"{g:+.1f}%",
                    ha="left" if g >= 0 else "right", va="center", color=INK, fontsize=8)
    _save(fig, path)


# --------------------------------------------------------------------------- 5. small-multiple columns
def share_columns(path, panels, title, xlabel, ylabel="share of cycles (%)"):
    """panels: [{"name", "x": [...], "share": [...]}]. One hue; the value sits on every cap."""
    cols = len(panels)
    top = max(100 * max(p["share"]) for p in panels)
    fig, axes = plt.subplots(1, cols, figsize=(2.9 * cols + 0.6, 3.3), squeeze=False, sharey=True,
                             constrained_layout=True)
    for ax, p in zip(axes[0], panels):
        _axes(ax)
        ax.set_xlim(-0.6, len(p["x"]) - 0.4)
        ax.set_ylim(0, top * 1.18)
        ax.set_xticks(range(len(p["x"])), p["x"])
        ax.set_title(p["name"])
        ax.set_xlabel(xlabel)
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.canvas.draw()
    for ax, p in zip(axes[0], panels):
        w = min(22 * _px(ax)[0], 0.7)
        for x, share in enumerate(p["share"]):
            v = 100 * share
            if v > 0:
                _block(ax, x - w / 2, x + w / 2, 0, v, SERIES[0], "top")
            ax.text(x, v + top * 0.02, f"{v:.0f}", ha="center", va="bottom", color=INK, fontsize=8)
    _save(fig, path)


# --------------------------------------------------------------------------- 6. simulator check
def sim_vs_measured(path, panels):
    """panels: [{"name", "sim": [...], "measured": [...]}]; gain vs default in %, one dot per budget."""
    cols = len(panels)
    lim = 1.1 * max(2.0, max(float(np.max(np.abs(np.concatenate([p["sim"], p["measured"]])))) for p in panels))
    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols + 0.5, 3.7), squeeze=False, sharex=True,
                             sharey=True, constrained_layout=True)
    for ax, p in zip(axes[0], panels):
        _axes(ax, grid="both")
        ax.plot([-lim, lim], [-lim, lim], color=AXIS, linewidth=1, zorder=1)
        ax.scatter(p["measured"], p["sim"], s=42, color=SERIES[0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_title(p["name"])
        ax.set_xlabel("measured gain vs default (%)")
    axes[0][0].set_ylabel("simulated gain vs default (%)")
    fig.suptitle("Simulator check: one dot per fixed budget (on the diagonal = exact)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    _save(fig, path)


# --------------------------------------------------------------------------- 7. time breakdown
def time_breakdown(path, names, draft_ms, verify_ms):
    """Mean draft / verification time per cycle at the default budget."""
    colors = [SERIES[0], SERIES[1]]
    total = [d + v for d, v in zip(draft_ms, verify_ms)]
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(names) + 1.7), constrained_layout=True)
    _axes(ax, grid="x")
    ax.set_xlim(0, max(total) * 1.2)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_yticks(range(len(names)), names)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time per draft-and-verify cycle (ms)")
    ax.set_title("Where a cycle spends its time (default budget)")
    fig.legend(_swatches(colors), ["draft tree", "target verification + commit"],
               loc="outside lower center", ncol=2)
    fig.canvas.draw()
    ux, uy = _px(ax)
    h, gap = min(20 * uy, 0.7), 2 * ux
    for i, (d, v) in enumerate(zip(draft_ms, verify_ms)):
        _block(ax, 0, d - gap / 2, i - h / 2, i + h / 2, colors[0], "none")
        _block(ax, d + gap / 2, d + v, i - h / 2, i + h / 2, colors[1], "right")
        ax.text(d / 2, i, f"{d:.1f}", ha="center", va="center", color=_ink_on(colors[0]), fontsize=8, zorder=4)
        ax.text(d + v / 2, i, f"{v:.1f}", ha="center", va="center", color=_ink_on(colors[1]), fontsize=8, zorder=4)
        ax.text(d + v + max(total) * 0.012, i, f"{100 * d / (d + v):.0f}% draft", ha="left", va="center",
                color=INK2, fontsize=8)
    _save(fig, path)


# --------------------------------------------------------------------------- 8. per-prompt spread
def prompt_strip(path, names, values, xlabel, title):
    """One row per dataset; one dot per prompt (jittered) and a tick at the dataset mean."""
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(names) + 1.5), constrained_layout=True)
    _axes(ax, grid="x")
    for i, vals in enumerate(values):
        vals = np.asarray(vals, dtype=float)
        ax.scatter(vals, i + rng.uniform(-0.2, 0.2, len(vals)), s=26, color=SERIES[0], alpha=0.55,
                   edgecolors=SURFACE, linewidths=0.8, zorder=3)
        ax.plot([vals.mean()] * 2, [i - 0.32, i + 0.32], color=INK, linewidth=2, zorder=4)
        ax.text(vals.mean(), i - 0.36, f"mean {vals.mean():.2f}", ha="center", va="bottom", color=INK, fontsize=8)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.45, -0.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save(fig, path)
