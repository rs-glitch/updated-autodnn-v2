"""
Matplotlib drawings of results and of the data as a whole, shared by the window, the PDF report and
the dataset study. Each function draws on axes or a figure it is given, without pyplot.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

# Dark green-grey text, muted ticks and a pale grid; three series colours (teal, orange, purple); and a
# light-to-dark teal ramp for continuous values.
INK, MUTED, GRID = "#17302c", "#4c625b", "#d6dfd7"
S1, S2, S3, GREY = "#009482", "#d4741c", "#5a48a8", "#a9b5ae"
RAMP = ["#cfe6dd", "#a3d1c3", "#70b9a8", "#37a08d", "#00826f", "#006455", "#00463b"]
STYLE = {
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.prop_cycle": __import__("cycler").cycler(color=[S1, S2, S3]),
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "figure.facecolor": "white",
}


# Applied once, here: changing settings later from a background thread would disturb charts being drawn.
__import__("matplotlib").rcParams.update(STYLE)


def cmap():
    """The teal ramp as a colour map, for values that run from low to high."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("teal", RAMP)


def diverging():
    """Orange through pale grey to teal, for values either side of zero such as correlations."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("pair", ["#c2610c", "#eceeea", "#007b6b"])


def fit(ax, r: Dict) -> None:
    """Predicted against actual, with the range that should hold 90% of rows."""
    a, p = np.array(r["fit"]["actual"]), np.array(r["fit"]["predicted"])
    lo, hi = min(a.min(), p.min()), max(a.max(), p.max())
    at, width = np.array(r["band"]).T
    x = np.linspace(lo, hi, 100)
    half = np.interp(x, at, width)
    ax.fill_between(x, x - half, x + half, color=S1, alpha=0.13, linewidth=0, label="Range for 90% of rows")
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1)
    ax.scatter(p, a, s=14, color=S1, alpha=0.6, linewidths=0)
    ax.set(xlabel=f"Predicted {r['target']}", ylabel=f"Actual {r['target']}", xlim=(lo, hi), ylim=(lo, hi),
           title="Rows the models never saw")
    ax.legend(loc="upper left", frameon=False)


def errors(ax, r: Dict) -> None:
    """Actual minus predicted against the prediction, for the rows held back."""
    a, p = np.array(r["fit"]["actual"]), np.array(r["fit"]["predicted"])
    ax.axhline(0, color=INK, linewidth=1)
    ax.scatter(p, a - p, s=14, color=S1, alpha=0.6, linewidths=0)
    ax.set(xlabel=f"Predicted {r['target']}", ylabel="Actual minus predicted", title="Errors")


def confusion(ax, r: Dict) -> None:
    """Counts of each actual class against each predicted one, on the rows held back."""
    m = np.array(r["confusion"])
    ax.imshow(m, cmap=cmap())
    ax.grid(False)
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() * 0.45 else INK)
    ax.set_xticks(range(len(m)), r["classes"], rotation=30, ha="right")
    ax.set_yticks(range(len(m)), r["classes"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Which groups it confuses")


def importance(ax, r: Dict, count: int = 12) -> None:
    """Mean absolute Shapley value of the `count` strongest columns, largest at the top."""
    rows = r["importance"][:count][::-1]
    bars = ax.barh([d["name"] for d in rows], [d["value"] for d in rows], color=S1, height=0.6)
    ax.bar_label(bars, [f"{d['value']:.3g}" for d in rows], padding=3, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Average size of effect on the prediction", title="What moves the prediction")


def swarm(ax, r: Dict, output: int = 0, count: int = 10) -> None:
    """One dot per row: placed by its effect, shaded by the column's value."""
    shap = r["shap"]
    names = shap["names"][:count]
    values = np.array(shap["values"])[:, :count, output]
    rng = np.random.default_rng(0)
    for k, name in enumerate(names):
        row = len(names) - 1 - k
        x = np.array([np.nan if v is None else v for v in shap["data"][k]], dtype=float)
        known = x[~np.isnan(x)]
        # Shade by the 5th to 95th percentile so a few extreme values do not wash out the rest.
        lo, hi = (np.percentile(known, [5, 95]) if len(known) else (0, 1))
        colour = np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(x), 0.5)
        counts, edges = np.histogram(values[:, k], bins=30)
        # Spread dots vertically in proportion to how many share a similar effect, giving a rough beeswarm.
        density = counts[np.clip(np.digitize(values[:, k], edges) - 1, 0, 29)] / max(1, counts.max())
        y = row + rng.uniform(-0.36, 0.36, len(x)) * density
        dots = ax.scatter(values[:, k], y, c=np.nan_to_num(colour, nan=0.5), cmap=cmap(), vmin=0, vmax=1, s=12, linewidths=0)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(range(len(names)), names[::-1])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Effect on the prediction", title="How each column moves it")
    bar = ax.figure.colorbar(dots, ax=ax, ticks=[0, 1], fraction=0.04, pad=0.02)
    bar.ax.set_yticklabels(["Low value", "High value"])
    bar.outline.set_visible(False)


def correlations(fig, d: Dict) -> None:
    """The rank-correlation matrix from `explore.relations`, with the values written in when it is small."""
    ax = fig.add_subplot()
    m = np.array(d["matrix"])
    image = ax.imshow(m, cmap=diverging(), vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(m)), d["names"], rotation=40, ha="right")
    ax.set_yticks(range(len(m)), d["names"])
    if len(m) <= 14:
        for i in range(len(m)):
            for j in range(len(m)):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(m[i, j]) > 0.6 else INK)
    ax.set_title("Rank correlation; related columns sit together")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)


def row_map(fig, d: Dict, colour=None, name: str = "") -> None:
    """Rows on the first two principal components, with arrows for the seven columns that weigh most."""
    ax = fig.add_subplot()
    x, y = np.array(d["x"]), np.array(d["y"])
    if colour is not None:
        dots = ax.scatter(x, y, c=colour, cmap=cmap(), s=14, alpha=0.75, linewidths=0)
        fig.colorbar(dots, ax=ax, fraction=0.04, pad=0.02, label=name).outline.set_visible(False)
    else:
        ax.scatter(x, y, s=14, alpha=0.6, color=S1, linewidths=0)
    reach = min(abs(x).max(), abs(y).max()) * 0.9
    for item in sorted(d["loadings"], key=lambda d: -np.hypot(d["x"], d["y"]))[:7]:
        ax.annotate(item["name"], (0, 0), (item["x"] * reach * 1.4, item["y"] * reach * 1.4), color=INK,
                    arrowprops={"arrowstyle": "<-", "color": INK, "linewidth": 1.2}, ha="center")
    ax.set(xlabel=f"First component, {d['share'][0]:.0%} of the variation",
           ylabel=f"Second, {d['share'][1]:.0%}", title="Rows placed by similarity")


def scan(fig, d: Dict) -> None:
    """
    "What predicts what": one row per column with its score, and how much that score drops without
    each of the others.
    """
    ax = fig.add_subplot()
    rows, names = d["rows"], d["names"]
    m = np.full((len(rows), len(names)), np.nan)
    for i, r in enumerate(rows):
        for j, n in enumerate(names):
            if n in r["drivers"]:
                m[i, j] = r["drivers"][n]
    # The scale reaches at least 0.2, so small drops are not drawn in the darkest colour.
    image = ax.imshow(m, cmap=cmap(), vmin=0, vmax=max(0.2, np.nanmax(m)), aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)), [f"{r['target']}  {max(0, r['score']):.2f}" for r in rows])
    ax.set(title="What predicts what: score out of 1 for each column, and what it relies on")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="Drop in score without it").outline.set_visible(False)


def curves(fig, profile: Dict, controls: List[Dict], values: Dict, number: bool) -> None:
    """One small chart per input: the prediction as that input changes."""
    shown = [c for c in controls if c["name"] in profile["curves"]]
    if not shown:
        return
    cols = min(4, len(shown))
    rows = -(-len(shown) // cols)
    axes = fig.subplots(rows, cols, sharey=True, squeeze=False)
    for ax, c in zip(axes.flat, shown):
        curve = profile["curves"][c["name"]]
        if c["kind"] == "number":
            ax.plot(curve["x"], curve["y"], color=S1, linewidth=2)
            ax.axvline(values[c["name"]], color=S2, linewidth=1.3)
            ax.plot([values[c["name"]]], [profile["value"]], "o", color=S2, markeredgecolor="white", markersize=7)
        else:
            ax.bar([str(v) for v in curve["x"]], curve["y"], color=[S2 if str(v) == str(values[c["name"]]) else "#a3d1c3" for v in curve["x"]])
            ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.set_title(c["name"], fontsize=10)
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    if not number:              # for a category the curves are chances
        axes[0, 0].yaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["x"]).PercentFormatter(1.0))
