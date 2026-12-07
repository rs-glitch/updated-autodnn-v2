"""
The chart panel of the Plot tab and the side-by-side window: plots of any columns, drawn over or
beside each other, and the special charts from the Tools menu.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import figures

PLOT_TYPES = ["Scatter", "Line", "Histogram", "Bar", "Box", "Pie", "Heatmap",
              "3D Scatter", "3D Surface", "3D Wireframe", "3D Bar"]
_NEEDS_Z = {"Heatmap", "3D Scatter", "3D Surface", "3D Wireframe", "3D Bar"}


class Plotter:
    """A figure and its toolbar in a Tk frame, remembering the last plot so it can be redrawn after the data changes."""

    def __init__(self, master):
        self.figure = Figure(figsize=(6, 5), layout="constrained")
        self.colour = None          # column that colours the points, if any
        self.canvas = FigureCanvasTkAgg(self.figure, master=master)
        self.toolbar = NavigationToolbar2Tk(self.canvas, master)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.kind = None
        self.last = None            # arguments of the most recent plot

    def clear(self):
        self.figure.clear()
        self.kind = self.last = None
        self.canvas.draw()

    def refresh(self, df: pd.DataFrame):
        """Redraw the last plot with the current data."""
        if self.last and all(c in df for c in self.last[:3] if c):
            self.plot(df, *self.last)

    def draw(self, painter):
        """Replace the chart with anything `painter(figure)` draws."""
        self.figure.clear()
        try:
            painter(self.figure)
        except Exception:
            self.clear()
            raise
        self.kind, self.last = "special", None
        self.canvas.draw()

    def plot(self, df, x, y, z, kind, overlay=False):
        """Draw a `kind` plot of columns x, y and z, over the current one if `overlay` and the axes allow it."""
        if kind in _NEEDS_Z and not z:
            raise ValueError(f"A {kind} plot needs a Z variable.")
        # Only plots on the same kind of axes can be drawn over each other.
        group = "3d" if kind.startswith("3D") else kind if kind in ("Pie", "Heatmap") else "2d"
        if overlay and self.kind == group and group in ("2d", "3d"):
            ax = self.figure.axes[0]
        else:
            self.figure.clear()
            ax = self.figure.add_subplot(projection="3d" if group == "3d" else None)
        try:
            self._draw(ax, df, x, y, z, kind)
        except Exception:
            self.clear()        # leave an empty chart, not a half-drawn one
            raise
        self.kind, self.last = group, (x, y, z, kind)
        self.canvas.draw()

    def _draw(self, ax, df, x, y, z, kind):
        if kind.startswith("3D") or kind == "Heatmap":
            # Categories become codes.
            df = df.copy()
            for c in {x, y, z} - {None, ""}:
                if kind.startswith("3D") or c == z:
                    if not pd.api.types.is_numeric_dtype(df[c]):
                        df[c] = df[c].astype("category").cat.codes.where(df[c].notna())
        # A text column where numbers are needed: switch to a chart that suits it, or say which ones do.
        # A histogram ignores y, so only x counts there.
        elif kind not in ("Pie", "Box") and any(not pd.api.types.is_numeric_dtype(df[c]) and
                                                   not pd.api.types.is_datetime64_any_dtype(df[c])
                                                   for c in (x, y, z) if c and (c != y or kind != "Histogram")):
            if kind in ("Scatter", "Line", "Bar") and y and pd.api.types.is_numeric_dtype(df[y]):
                kind = "Box"            # a category against a number reads best as boxes
            elif kind != "Histogram" or not pd.api.types.is_numeric_dtype(df[x]):
                if kind == "Histogram":
                    kind = "Pie" if df[x].nunique() <= 12 else "Count"
                else:
                    raise ValueError("This chart needs number columns. Use Box or Pie for categories.")
        if kind == "Count":
            counts = df[x].value_counts().head(20)
            ax.bar(counts.index.astype(str), counts.values, color=figures.S1)
            ax.tick_params(axis="x", rotation=40)
            ax.set(xlabel=x, ylabel="Rows")
        elif kind == "Box":
            group, value = (x, y) if not pd.api.types.is_numeric_dtype(df[x]) or df[x].nunique() <= 12 else (None, y)
            if group is None:
                # A number with many values is cut into eight bands of equal row count.
                cut = pd.qcut(df[x], 8, duplicates="drop")
                parts = [df[y][cut == c].dropna() for c in cut.cat.categories]
                labels = [f"{c.mid:.3g}" for c in cut.cat.categories]
            else:
                levels = df[group].value_counts().index[:14]
                parts, labels = [df[value][df[group] == g].dropna() for g in levels], [str(g) for g in levels]
            ax.boxplot(parts, tick_labels=labels, patch_artist=True, showfliers=False,
                       boxprops={"facecolor": "#a3d1c3", "edgecolor": figures.S1},
                       medianprops={"color": figures.INK, "linewidth": 2}, whiskerprops={"color": figures.S1},
                       capprops={"color": figures.S1})
            ax.tick_params(axis="x", rotation=30 if len(labels) > 6 else 0)
            ax.set(xlabel=x, ylabel=y)
        elif kind == "Histogram":
            ax.hist(df[x], bins=30, alpha=0.7, label=x)
            ax.set(xlabel=x, ylabel="Count")
        elif kind == "Pie":
            parts = df[x].value_counts()
            if len(parts) > 12:
                raise ValueError(f"'{x}' has {len(parts)} different values; "
                                 "a pie chart is readable up to 12.")
            ax.pie(parts, labels=parts.index, autopct="%1.1f%%")
            ax.set_title(x)
        elif kind == "Heatmap":
            bins = [pd.cut(df[c], 20, precision=1) if df[c].nunique() > 20 else df[c]
                    for c in (y, x)]
            table = df[z].groupby(bins, observed=True).mean().unstack()
            sns.heatmap(table, ax=ax, cmap=figures.cmap(), cbar_kws={"label": f"Mean {z}"})
            ax.set(xlabel=x, ylabel=y)
        elif kind == "Line":
            ordered = df.sort_values(x)
            ax.plot(ordered[x], ordered[y], alpha=0.8, label=y)
            ax.set(xlabel=x, ylabel=y)
        elif kind == "Scatter":
            colour = self.colour if self.colour in df and self.colour not in (x, y) else None
            if colour and pd.api.types.is_numeric_dtype(df[colour]):
                dots = ax.scatter(df[x], df[y], c=df[colour], cmap=figures.cmap(), s=14, alpha=0.7, linewidths=0)
                self.figure.colorbar(dots, ax=ax, label=colour, fraction=0.04).outline.set_visible(False)
            elif colour:
                for level in df[colour].value_counts().index[:6]:
                    part = df[df[colour] == level]
                    ax.scatter(part[x], part[y], s=14, alpha=0.6, label=f"{colour} {level}", linewidths=0)
            else:
                ax.scatter(df[x], df[y], s=14, alpha=0.5, label=y, linewidths=0)
            ax.set(xlabel=x, ylabel=y)
        elif kind == "Bar":
            groups = pd.cut(df[x], 20, precision=1) if df[x].nunique() > 20 else df[x]
            means = df[y].groupby(groups, observed=True).mean()
            ax.bar([str(g) for g in means.index], means.values, alpha=0.8, label=y)
            ax.tick_params(axis="x", rotation=90 if len(means) > 8 else 0)
            ax.set(xlabel=x, ylabel=f"Mean {y}")
        else:
            data = df[[x, y, z]].dropna()
            if len({x, y, z}) < 3:
                raise ValueError("Choose three different variables.")
            if len(data) > 2000:            # keeps 3D plots responsive
                data = data.sample(2000, random_state=0)
            a, b, c = (data[k].to_numpy(float) for k in (x, y, z))
            if kind == "3D Scatter":
                ax.scatter(a, b, c, s=10, alpha=0.5)
            elif kind == "3D Surface":
                ax.plot_trisurf(a, b, c, cmap=figures.cmap())
            elif kind == "3D Wireframe":
                ax.plot_trisurf(a, b, c, color=(0, 0, 0, 0), edgecolor=figures.S1, linewidth=0.3)
            else:
                base = min(0.0, c.min())
                ax.bar3d(a, b, np.full_like(c, base), np.ptp(a) / 60, np.ptp(b) / 60, c - base)
            ax.set(xlabel=x, ylabel=y, zlabel=z)
        if len(ax.get_legend_handles_labels()[1]) > 1:
            ax.legend()
