"""
Leakage guard: decides which columns may be used to predict a target.

A column computed from the target (Temperature squared, NO2 + SO2) hands the
model its own answer. Every analysis in the package therefore gets its
predictors from ``FeatureProvenance.select_predictors`` and nowhere else.

Three checks are combined:

1. Registry. Columns created inside the application record their sources.
2. Names. ``Temperature_squared`` or ``NO2_SO2_sum`` in a loaded file are
   recognised from their names.
3. Values. Any remaining column that reproduces the target exactly, alone or
   together with other columns, is found numerically, whatever it is called.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Words that mark a column name as describing a calculation.
_MARKER = re.compile(
    r"_(squared|sq|cubed|log|sqrt|inv|ratio|sum|diff|prod|product|mean|x"
    r"|op(normalize|standardize|subtract_mean|scale|shift|inverse|log|exp"
    r"|sigmoid|moving_average|highpass|lowpass))(_|$)"
)

_EXACT = 0.9999        # rank correlation treated as "the same information"
_NEAR = 0.995          # one column this close to the target is a copy of it, rounded or slightly noisy
_MIN_ROWS = 30         # too few rows make exact matches meaningless
_SAMPLE_ROWS = 1000    # rows compared; the pairwise search grows with rows times columns squared


class FeatureProvenance:
    """Records which columns each engineered column was computed from."""

    def __init__(self):
        self._sources: Dict[str, Set[str]] = {}

    # -- recording -------------------------------------------------------

    def register(self, name: str, sources: Iterable[str]) -> None:
        # A column listed as its own source would make it its own ancestor.
        self._sources[name] = set(sources) - {name}

    def register_from_names(self, columns: Iterable[str]) -> None:
        """Register columns whose names say what they were computed from."""
        cols = list(columns)
        for name in cols:
            if name in self._sources or not _MARKER.search(name):
                continue
            # A source must appear as a whole underscore-separated part, so that
            # "age" is not found inside "page_sum".
            found = {c for c in cols if c != name and
                     re.search(rf"(^|_){re.escape(c)}(_|$)", name)}
            if found:
                self.register(name, found)

    def sources(self, name: str) -> Set[str]:
        return set(self._sources.get(name, ()))

    def is_derived(self, name: str) -> bool:
        return name in self._sources

    def ancestors(self, name: str) -> Set[str]:
        """Every column `name` depends on, directly or through other columns."""
        seen: Set[str] = set()
        stack = list(self._sources.get(name, ()))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(self._sources.get(current, ()))
        return seen

    # -- selection -------------------------------------------------------

    def select_predictors(self, df: pd.DataFrame,
                          target: str) -> Tuple[List[str], Dict[str, str]]:
        """
        Columns of the numeric frame `df` that may be used to predict `target`.

        Returns the predictors and, for each column withheld, the reason.
        """
        if target not in df.columns:
            raise KeyError(target)
        excluded: Dict[str, str] = {}
        # Registry first: its reasons name the exact relation. The value checks
        # then look only at the columns that pass.
        family = self.ancestors(target)
        for col in df.columns:
            if col == target:
                continue
            ancestors = self.ancestors(col)
            if target in ancestors:
                excluded[col] = f"computed from {target}"
            elif col in family:
                excluded[col] = f"{target} was computed from it"
            elif family & ancestors:
                excluded[col] = f"shares a source column with {target}"

        kept = [c for c in df.columns if c != target and c not in excluded]
        for col, reason in _numeric_leaks(df, target, kept).items():
            excluded[col] = reason
        return [c for c in kept if c not in excluded], excluded

    # -- saving ----------------------------------------------------------

    def to_dict(self) -> Dict[str, List[str]]:
        return {name: sorted(src) for name, src in self._sources.items()}


# ---------------------------------------------------------------------------
# Value-based checks
# ---------------------------------------------------------------------------

def _ranks(values: np.ndarray) -> np.ndarray:
    """Centred, unit-length ranks, so a dot product is a Spearman correlation."""
    r = rankdata(values, axis=0).astype(float)
    r -= r.mean(axis=0)
    norm = np.linalg.norm(r, axis=0)
    # A constant column has zero length; dividing by infinity turns it into zeros,
    # which correlate with nothing.
    return r / np.where(norm == 0, np.inf, norm)


def _numeric_leaks(df: pd.DataFrame, target: str,
                   candidates: List[str]) -> Dict[str, str]:
    """
    Columns among `candidates` whose values give `target` away, with the reason.

    `df` holds numbers only; categories arrive as codes. Gaps are allowed: each
    column is compared on the rows where both it and the target are known.
    """
    data = df.loc[df[target].notna(), [target] + candidates]
    if len(data) < _MIN_ROWS or not candidates:
        return {}
    if len(data) > _SAMPLE_ROWS:
        data = data.sample(_SAMPLE_ROWS, random_state=0)
    if np.ptp(data[target].to_numpy(float)) == 0:
        return {}
    leaks: Dict[str, str] = {}

    # One column that is a re-encoding of the target (log, square, scaling), or
    # that names the same groups under other labels.
    for name in candidates:
        both = data[[target, name]].dropna()
        if len(both) < _MIN_ROWS:
            continue
        a, b = both[target].to_numpy(float), both[name].to_numpy(float)
        # Rank correlation catches any transform that keeps the order. Comparing
        # with the square as well catches transforms that fold negative values
        # onto positive ones, which reverse part of the order.
        closeness = max(abs(_ranks(form) @ _ranks(b)) for form in (a, a ** 2))
        if closeness >= _EXACT:
            leaks[name] = f"re-encodes {target}"
            continue
        if closeness >= _NEAR:
            leaks[name] = f"is almost a copy of {target} (rank correlation {closeness:.3f})"
            continue
        # Labels that pair one to one with target values. Requiring about five rows
        # per group keeps a column of near-unique values from matching by chance.
        groups = both[name].nunique()
        if 1 < groups <= len(both) / 5 and both[target].nunique() == groups == len(both.drop_duplicates()):
            leaks[name] = f"names the same groups as {target}"

    # Combinations are judged on complete rows, so mostly empty columns sit out.
    usable = [c for c in candidates if c not in leaks and data[c].isna().mean() <= 0.1]
    data = data[[target] + usable].dropna()
    if len(data) < _MIN_ROWS or not usable:
        return leaks
    candidates = usable
    t, X = data[target].to_numpy(float), data[candidates].to_numpy(float)
    if np.ptp(t) == 0:
        return leaks
    R = _ranks(X)

    # Two columns that reproduce the target together (x*y, x/y, x+y, x-y).
    # One of the pair is withheld: the later one, since engineered columns are
    # appended after the measurements they come from.
    for j, other in enumerate(candidates):
        if other in leaks:
            continue
        o = X[:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            forms = (t * o, t / o, o / t, t + o, t - o)
        for form in forms:
            ok = np.isfinite(form)
            if ok.sum() < _MIN_ROWS or np.ptp(form[ok]) == 0:
                continue
            Rk = R if ok.all() else _ranks(X[ok])
            match = np.abs(_ranks(form[ok]) @ Rk)
            alone = np.abs(Rk[:, j] @ Rk)     # how closely `other` follows each column
            # Two columns that already match each other say nothing about the target,
            # so the fit must also be ten times closer to perfect than the two
            # columns are to each other.
            hits = (match >= _EXACT) & (alone < _EXACT) & (1 - match <= 0.1 * (1 - alone))
            for i in np.flatnonzero(hits):
                if i == j or candidates[i] in leaks:
                    continue
                first, last = sorted((i, j))
                leaks[candidates[last]] = (
                    f"gives {target} exactly when combined with {candidates[first]}")
            if other in leaks:
                break

    # An exact weighted sum of any number of columns (totals, row means).
    # Each pass removes one column of an exact fit (the latest, as above) and
    # tries again, so several separate sums are all found. With as many columns
    # as rows, least squares would fit exactly by chance, hence the row limit.
    while True:
        left = [i for i, c in enumerate(candidates) if c not in leaks]
        if not left or len(left) >= len(t) // 2:
            break
        A = X[:, left] - X[:, left].mean(axis=0)
        scale = A.std(axis=0)
        A = A / np.where(scale == 0, 1, scale)
        b = (t - t.mean()) / t.std()
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.mean((b - A @ coef) ** 2) > 1e-9:
            break
        last = max(np.flatnonzero(np.abs(coef) > 1e-4))
        leaks[candidates[left[last]]] = f"part of an exact sum that gives {target}"
    return leaks
