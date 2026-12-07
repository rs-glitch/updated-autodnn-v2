"""
Exploratory statistics saved as PNG figures: PCA, correlation, Q-Q plots,
clustering and mutual information. Each study returns a short text summary.
Used by the Feature Study & Statistics section.
"""

from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import jarque_bera, probplot, shapiro
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler

from . import RANDOM_SEED
from .figures import S1, S2, diverging


def safe_name(name: str) -> str:
    """A column name made safe for use in a file name."""
    return re.sub(r"[^\w.\-]+", "_", name)


def to_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers only: categories become codes, dates become days, and incomplete rows are left out."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = (out[col] - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        elif not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("category").cat.codes.where(out[col].notna())
    out = out.astype(float).replace([np.inf, -np.inf], np.nan)
    return out.dropna().reset_index(drop=True)

DPI = 200


def _save(fig, folder: str, name: str) -> None:
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _varying(df: pd.DataFrame) -> pd.DataFrame:
    """Constant columns have no correlation or variance to study."""
    data = to_numeric_frame(df)
    return data.loc[:, data.nunique() > 1]


def pca(df: pd.DataFrame, folder: str) -> str:
    """Scree plot, loadings and the first two components, on standardised columns."""
    data = _varying(df)
    model = PCA(n_components=min(10, *data.shape))
    scores = model.fit_transform(StandardScaler().fit_transform(data))
    share = model.explained_variance_ratio_
    names = [f"PC{i + 1}" for i in range(len(share))]

    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
    left.bar(names, share, color=S1, label="Each component")
    left.plot(names, np.cumsum(share), "o-", color=S2, label="Cumulative")
    left.set(ylabel="Share of variance", title="PCA scree plot")
    left.legend()
    loadings = pd.DataFrame(model.components_.T, data.columns, names)
    sns.heatmap(loadings, annot=True, fmt=".2f", cmap=diverging(), center=0, ax=right)
    right.set_title("Component loadings")
    _save(fig, folder, "pca_analysis.png")

    if len(share) > 1:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(scores[:, 0], scores[:, 1], s=14, alpha=0.45, color=S1, linewidths=0)
        ax.set(xlabel=f"PC1 ({share[0]:.1%} of variance)",
               ylabel=f"PC2 ({share[1]:.1%} of variance)", title="First two components")
        _save(fig, folder, "pca_scatter.png")
    return f"The first {min(3, len(share))} components explain {share[:3].sum():.1%} of the variance."


def correlation(df: pd.DataFrame, folder: str) -> str:
    corr = _varying(df).corr()
    size = max(8, 0.8 * len(corr))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, bool), k=1), annot=True, fmt=".2f",
                cmap=diverging(), center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation matrix")
    _save(fig, folder, "correlation_matrix.png")
    if len(corr) > 1:
        grid = sns.clustermap(corr, annot=True, fmt=".2f", cmap=diverging(), center=0,
                              vmin=-1, vmax=1, figsize=(size, size))
        _save(grid.figure, folder, "correlation_clustered.png")
    pairs = [(abs(corr.iloc[i, j]), corr.index[i], corr.columns[j], corr.iloc[i, j])
             for i in range(len(corr)) for j in range(i)]
    strong = sorted((p for p in pairs if p[0] > 0.7), reverse=True)
    return "\n".join([f"Strong correlations (|r| > 0.7): {len(strong)}"]
                     + [f"  {a} and {b}: {r:.2f}" for _, a, b, r in strong[:5]])


def qq_plots(df: pd.DataFrame, folder: str) -> str:
    data = _varying(df)
    cols = min(3, data.shape[1])
    rows = -(-data.shape[1] // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False,
                             layout="constrained")
    normal = []
    for ax, name in zip(axes.flat, data.columns):
        probplot(data[name], plot=ax)
        # Shapiro-Wilk is only calibrated up to 5,000 values.
        sample = data[name].sample(min(5000, len(data)), random_state=RANDOM_SEED)
        p_shapiro, p_jb = shapiro(sample).pvalue, jarque_bera(data[name]).pvalue
        ax.set_title(f"{name}\nShapiro p={p_shapiro:.3g}, Jarque-Bera p={p_jb:.3g}", fontsize=9)
        if p_shapiro > 0.05:
            normal.append(name)
    for ax in axes.flat[data.shape[1]:]:
        ax.set_visible(False)
    _save(fig, folder, "qq_plots.png")
    return (f"{len(normal)} of {data.shape[1]} variables are consistent with a normal "
            f"distribution{': ' + ', '.join(normal) if normal else '.'}")


def clustering(df: pd.DataFrame, folder: str) -> str:
    corr = _varying(df).corr()
    if len(corr) < 2:
        raise ValueError("Clustering needs at least two variables.")
    # Rounding can push 1 - |r| slightly below zero, and the diagonal must be exactly 0.
    distance = (1 - corr.abs()).to_numpy().clip(0)
    np.fill_diagonal(distance, 0)
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(linkage(squareform(distance, checks=False), method="average"),
               labels=list(corr.columns), leaf_rotation=45, ax=ax)
    ax.set(ylabel="Distance (1 - |correlation|)", title="Variables grouped by similarity")
    _save(fig, folder, "feature_clustering.png")
    return f"Grouped {len(corr)} variables."


def mutual_information(df: pd.DataFrame, folder: str, target: str) -> str:
    data = to_numeric_frame(df)
    X = data.drop(columns=target)
    # The estimator adds a little random noise to the values, so it is seeded to repeat.
    scores = pd.Series(mutual_info_regression(X, data[target], random_state=RANDOM_SEED),
                       X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(scores) + 1)))
    ax.barh(scores.index[::-1], scores.values[::-1], color=S1)
    ax.set(xlabel="Mutual information", title=f"Mutual information with {target}")
    _save(fig, folder, f"mutual_info_{safe_name(target)}.png")
    return "\n".join([f"Most informative about {target}:"]
                     + [f"  {name}: {value:.3f}" for name, value in scores.head(5).items()])
