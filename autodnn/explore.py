"""Data behind the charts and the Explore tools: samples of columns, correlations, a map of the rows, table pages."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from . import RANDOM_SEED
from .tables import numeric_view

POINTS = 4000      # most rows sent to one plot; larger tables are sampled


def _numbers(project) -> pd.DataFrame:
    """Visible number columns that vary, as plain floats."""
    return pd.DataFrame({i["name"]: numeric_view(project.df[i["name"]], i["kind"]) for i in project.profile()
                         if i["kind"] == "number" and not i["hidden"] and i["distinct"] > 1})


def relations(project) -> Dict:
    """Rank correlations, ordered so that related columns sit together."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    df = _numbers(project)
    if df.shape[1] < 2:
        raise ValueError("This needs at least two number columns.")
    sample = df.sample(min(len(df), 20000), random_state=RANDOM_SEED)
    corr = sample.corr("spearman").fillna(0).to_numpy()
    order = np.arange(len(corr))
    if len(corr) > 2:
        # squareform needs an exactly symmetric matrix with a zero diagonal, which
        # rounding in the correlations does not guarantee.
        gap = np.clip(1 - np.abs(corr), 0, None)
        np.fill_diagonal(gap, 0)
        order = leaves_list(linkage(squareform((gap + gap.T) / 2, checks=False), "average", optimal_ordering=len(corr) < 80))
    return {"names": [df.columns[i] for i in order], "matrix": np.round(corr[np.ix_(order, order)], 3).tolist()}


def row_map(project) -> Dict:
    """Rows placed by their first two principal components."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    df = _numbers(project)
    if df.shape[1] < 2:
        raise ValueError("This needs at least two number columns.")
    # Fitted on every row, with gaps filled by the median; only a sample is plotted.
    scaled = StandardScaler().fit_transform(df.fillna(df.median()).to_numpy())
    model = PCA().fit(scaled)
    sample = df.sample(min(len(df), POINTS), random_state=RANDOM_SEED)
    scores = model.transform(scaled[sample.index])
    return {"x": scores[:, 0].round(4).tolist(), "y": scores[:, 1].round(4).tolist(), "rows": sample.index.tolist(),
            "share": model.explained_variance_ratio_[:10].tolist(),
            "loadings": [{"name": n, "x": float(a), "y": float(b)} for n, a, b in
                         zip(df.columns, model.components_[0], model.components_[1])]}


def columns(project, names: List[str], limit: int = POINTS) -> Dict:
    """The same random rows of several columns, ready to plot."""
    df = project.df
    sample = df[names].sample(min(limit, len(df)), random_state=RANDOM_SEED).sort_index()
    out: Dict = {"rows": sample.index.tolist(), "total": len(df), "columns": {}}
    for name in names:
        kind = project.kinds[name]
        if kind in ("number", "date"):
            v = numeric_view(sample[name], kind)
            values = [None if np.isnan(x) else float(x) for x in v]
        else:
            values = [None if pd.isna(x) else str(x) for x in sample[name]]
        out["columns"][name] = {"kind": kind, "values": values}
    return out


def column_detail(project, name: str) -> Dict:
    """Quantiles against a normal distribution, and the most related columns."""
    from scipy.stats import norm, spearmanr
    out: Dict = {}
    if project.kinds[name] != "number":
        return out
    v = np.sort(project.df[name].dropna().to_numpy())
    if len(v) > 3 and v[0] < v[-1]:
        q = (np.arange(1, 121) - 0.5) / 120
        out["qq"] = {"x": (norm.ppf(q) * v.std() + v.mean()).tolist(), "y": np.quantile(v, q).tolist()}
    names = [i["name"] for i in project.profile() if not i["hidden"] and i["kind"] in ("number", "category")
             and i["name"] != name and i["distinct"] > 1][:60]
    rows = project.df[project.df[name].notna()]
    rows = rows.sample(min(5000, len(rows)), random_state=RANDOM_SEED)
    related = []
    for other in names if len(rows) > 30 else []:
        both = rows[[name, other]].dropna()
        if len(both) < 30 or both[name].nunique() < 2 or both[other].nunique() < 2:
            continue
        # Ranks keep a few extreme values from dominating; number columns are cut
        # into eight equal-count groups.
        y, r = both[name].rank(), 0.0
        groups = both[other]
        if project.kinds[other] == "number":
            r = float(np.nan_to_num(spearmanr(both[other], both[name])[0]))
            groups = pd.qcut(both[other], 8, duplicates="drop")
        # Correlation ratio: how much the average differs between groups. Unlike a
        # correlation, it also notices relationships that rise and then fall. The
        # degrees-of-freedom factor stops many small groups from inflating it.
        means, count = y.groupby(groups, observed=True).transform("mean"), groups.nunique()
        share = 1 - ((y - means) ** 2).sum() / ((y - y.mean()) ** 2).sum() * (len(y) - 1) / max(1, len(y) - count)
        related.append({"name": other, "strength": float(np.sqrt(max(r * r, share, 0))), "r": r})
    out["related"] = sorted(related, key=lambda d: -d["strength"])[:8]
    return out


def page(project, offset: int, limit: int, sort: str = "", down: bool = False, find: str = "") -> Dict:
    """One page of the visible table, optionally filtered by text in any cell and sorted by a column."""
    df = project.df[project.visible]
    if find:
        hit = np.zeros(len(df), bool)
        for c in df.columns:
            hit |= df[c].astype(str).str.contains(find, case=False, regex=False).to_numpy()
        df = df[hit]
    if sort in df.columns:
        # Text columns may hold mixed types, which cannot be compared until made strings.
        df = df.sort_values(sort, ascending=not down, kind="stable", key=lambda s: s.astype(str) if s.dtype == object else s)
    part = df.iloc[offset:offset + limit]
    rows = [[None if pd.isna(v) else v.strftime("%Y-%m-%d %H:%M").replace(" 00:00", "") if isinstance(v, pd.Timestamp)
             else float(v) if isinstance(v, (float, np.floating, int, np.integer)) else str(v) for v in row]
            for row in part.itertuples(index=False, name=None)]
    return {"total": len(df), "columns": list(df.columns), "kinds": [project.kinds[c] for c in df.columns],
            "index": part.index.tolist(), "rows": rows}
