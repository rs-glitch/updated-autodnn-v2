"""Model families, the table encoder, and the trained predictor that is saved."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import ThreadpoolController

from . import RANDOM_SEED
from .nets import NetClassifier, NetRegressor
from .project import derive
from .tables import as_kind, infer_kind, numeric_view, read_table

MAX_LEVELS = 40                         # rarer categories are coded as gaps

FAMILIES = {
    "net": "Deep network",
    "smooth": "Smooth network",
    "boost": "Boosted trees",
    "forest": "Random trees",
    "linear": "Linear model",
}


# Built once and reused, since creating a controller scans the loaded native libraries.
@lru_cache(maxsize=1)
def _threads() -> ThreadpoolController:
    return ThreadpoolController()


@dataclass
class Schema:
    """How each predictor becomes a number. Categories become codes, gaps stay gaps."""
    names: List[str]
    kinds: List[str]
    levels: Dict[str, List[str]] = field(default_factory=dict)
    zero_fill: bool = False             # gaps in number inputs count as 0

    @classmethod
    def of(cls, df: pd.DataFrame, kinds: Dict[str, str], names: List[str], zero_fill: bool = False) -> "Schema":
        levels = {n: [str(v) for v in df[n].value_counts().index[:MAX_LEVELS]]
                  for n in names if kinds[n] not in ("number", "date")}
        return cls(list(names), ["category" if n in levels else kinds[n] for n in names], levels, zero_fill)

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Rows x predictors as floats. A category outside the saved levels becomes a gap (NaN)."""
        out = np.empty((len(df), len(self.names)))
        for j, (name, kind) in enumerate(zip(self.names, self.kinds)):
            if kind == "category":
                codes = {v: i for i, v in enumerate(self.levels[name])}
                out[:, j] = df[name].map(lambda v: codes.get(str(v), np.nan)).to_numpy(float)
            else:
                out[:, j] = numeric_view(df[name], kind)
                if getattr(self, "zero_fill", False):
                    out[:, j] = np.nan_to_num(out[:, j], nan=0.0)
        return out

    @property
    def categorical(self) -> List[int]:
        return [j for j, kind in enumerate(self.kinds) if kind == "category"]


class Encoder(TransformerMixin, BaseEstimator):
    """
    Fills gaps and spreads categories over columns. It is part of every model, so
    it only ever learns from training rows.

    `trim` is the share cut from each end of a number's training range before inputs are held to it.
    """

    def __init__(self, categorical=(), trim=0.0):
        self.categorical = categorical
        self.trim = trim

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.numeric_ = [j for j in range(X.shape[1]) if j not in self.categorical]
        known = [X[~np.isnan(X[:, j]), j] for j in self.numeric_]
        self.fill_ = np.array([np.median(k) if len(k) else 0.0 for k in known])
        # Inputs are held to the range seen in training (or a trimmed part of it).
        # One extreme value, such as a ratio whose denominator is almost zero,
        # otherwise produces an absurd prediction.
        self.low_ = np.array([np.quantile(k, self.trim) if len(k) else -np.inf for k in known])
        self.high_ = np.array([np.quantile(k, 1 - self.trim) if len(k) else np.inf for k in known])
        # A "was missing" column only for inputs that had some gaps in training, but not only gaps.
        self.gaps_ = [i for i, (j, k) in enumerate(zip(self.numeric_, known)) if 0 < len(k) < len(X)]
        self.codes_ = []
        for j in self.categorical:
            codes, counts = np.unique(X[~np.isnan(X[:, j]), j], return_counts=True)
            # A level gets its own column only if seen at least 5 times (fewer in a small table);
            # rarer levels, like gaps, encode as all zeros.
            self.codes_.append(codes[counts >= min(5, max(1, len(X) // 100))])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        numbers = X[:, self.numeric_]
        missing = np.isnan(numbers)
        numbers = np.clip(np.where(missing, self.fill_, numbers), self.low_, self.high_)
        parts = [numbers, missing[:, self.gaps_].astype(float)]
        for j, codes in zip(self.categorical, self.codes_):
            parts.append((X[:, [j]] == codes).astype(float))
        return np.hstack(parts)


def make_model(family: str, task: str, rows: int, categorical=(), params: Optional[Dict] = None):
    """
    A fresh, unfitted pipeline for one family. `rows` is the number of training rows,
    used to size the trees; `params` override the family's defaults.
    """
    from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                                  HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    from sklearn.linear_model import LogisticRegression, RidgeCV
    classes, settings = task == "class", dict(params or {})
    encoder = Encoder(tuple(categorical))
    if family in ("net", "smooth"):
        if family == "smooth":         # no piecewise-linear encoding, so the response has no sharp steps
            settings["bins"] = 0
        return make_pipeline(encoder, (NetClassifier if classes else NetRegressor)(**settings))
    if family == "boost":
        small = rows < 400          # too few rows to set some aside for early stopping
        settings = {"learning_rate": 0.06, "max_iter": 150 if small else 500, "max_leaf_nodes": 15,
                    "min_samples_leaf": max(3, min(20, rows // 100)), **settings}
        kind = HistGradientBoostingClassifier if classes else HistGradientBoostingRegressor
        return make_pipeline(encoder, kind(early_stopping=not small, n_iter_no_change=20,
                                           random_state=RANDOM_SEED, **settings))
    if family == "forest":
        kind = ExtraTreesClassifier if classes else ExtraTreesRegressor
        return make_pipeline(encoder, kind(n_estimators=120, max_leaf_nodes=1200, min_samples_leaf=1 if rows < 3000 else 2,
                                           max_features=0.6 if not classes else "sqrt",
                                           random_state=RANDOM_SEED, n_jobs=1))
    if family == "linear":
        # A straight line is pulled hardest by extremes, so it also ignores the outer 0.5% at each end.
        model = LogisticRegression(max_iter=2000) if classes else RidgeCV(np.logspace(-3, 4, 15))
        return make_pipeline(Encoder(tuple(categorical), trim=0.005), StandardScaler(), model)
    raise ValueError(f"Unknown model: {family}")


def raw_predict(model, X: np.ndarray, task: str, n_classes: int) -> np.ndarray:
    """Rows x 1 for a number, rows x classes for categories."""
    if task == "number":
        return model.predict(X).reshape(-1, 1)
    # A model trained on one fold may not have met every class, so its columns are placed by class code.
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_.astype(int)] = model.predict_proba(X)
    return out


@dataclass
class Predictor:
    """
    What a training run produces and saves. Each family has one model per fold;
    their predictions are averaged, then families are blended by weight.
    """
    target: str
    task: str                           # "number" or "class"
    schema: Schema
    steps: List[Dict]                   # engineered columns, applied to new data
    inputs: List[str]                   # columns a person supplies
    input_kinds: Dict[str, str]
    weights: Dict[str, float]
    members: Dict[str, list]
    classes: List[str] = field(default_factory=list)
    band: List[List[float]] = field(default_factory=list)   # [prediction, half-width]
    target_range: List[float] = field(default_factory=list)
    reference: Optional[pd.DataFrame] = None                # sample of real rows
    spacing: float = 1.0                                    # typical gap between real rows

    def predict_matrix(self, X: np.ndarray, only: Optional[str] = None) -> np.ndarray:
        """Blended prediction for encoded rows, or that of the single family named by `only`."""
        blend = {only: 1.0} if only else self.weights
        # Handing a few hundred rows to many threads takes longer than the work itself.
        with _threads().limit(limits=1 if len(X) < 20000 else None):
            return sum(weight * np.mean([raw_predict(m, X, self.task, len(self.classes))
                                         for m in self.members[name]], axis=0)
                       for name, weight in blend.items())

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Recreate the engineered columns from the saved steps, then encode as in training."""
        full = derive(df, self.steps)
        absent = [n for n in self.schema.names if n not in full]
        if absent:
            raise ValueError("These columns are needed: " + ", ".join(absent))
        return self.schema.matrix(full)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_matrix(self.matrix(df))

    def half_width(self, predicted: np.ndarray) -> np.ndarray:
        """Half-width of the 90% range at each prediction, interpolated along the band."""
        at, width = np.array(self.band).T
        return np.interp(predicted, at, width)

    # -- is a combination of inputs like anything in the data? ----------------

    def _space(self, X: np.ndarray) -> np.ndarray:
        """Numeric columns in standard units, categories spread to unit distance."""
        base = self._base
        parts = []
        for j, kind in enumerate(self.schema.kinds):
            if kind == "category":
                # Two different one-hot rows are sqrt(2) apart; scaling brings that to 1.
                parts.append((X[:, [j]] == np.arange(len(self.schema.levels[self.schema.names[j]]))) / np.sqrt(2))
            else:
                centre, spread = np.nanmean(base[:, j]), np.nanstd(base[:, j]) or 1.0
                parts.append(np.nan_to_num((X[:, [j]] - centre) / spread))
        return np.hstack(parts)

    def prepare_distance(self) -> None:
        """Index the reference rows, and measure how far apart real rows usually are."""
        from sklearn.neighbors import NearestNeighbors
        self._base = self.matrix(self.reference)
        points = np.unique(self._space(self._base), axis=0)
        self._tree = NearestNeighbors(n_neighbors=1).fit(points)
        if len(points) > 5:
            # Each point's nearest other point (the first neighbour is the point itself).
            gaps = NearestNeighbors(n_neighbors=2).fit(points).kneighbors(points)[0][:, 1]
            self.spacing = float(np.quantile(gaps, 0.95)) or 1.0

    def distance(self, X: np.ndarray) -> np.ndarray:
        """1 means as far from its neighbours as the loneliest 5% of real rows."""
        if not hasattr(self, "_tree"):
            self.prepare_distance()
        return self._tree.kneighbors(self._space(X))[0][:, 0] / self.spacing


def score_file(model: Predictor, path) -> tuple:
    """
    A new file's own columns with the model's predictions added, and how many
    values in number inputs could not be read as numbers (they count as gaps).
    """
    raw = read_table(path)
    # An engineered input may be absent from the file as long as the columns it is made from are present.
    made = {s["name"]: s for s in model.steps if "name" in s}
    absent = [c for c in model.inputs if c not in raw
              and (c not in made or any(x not in raw for x in made[c]["sources"]))]
    if absent:
        raise ValueError("The file needs these columns: " + ", ".join(absent))
    ready, unreadable = raw.copy(), 0
    coded = {c for s in model.steps if s["op"] == "encode" for c in s["codes"]}
    for c in raw.columns:
        kind = model.input_kinds.get(c) or infer_kind(raw[c])[0]
        if c in coded and not pd.api.types.is_numeric_dtype(raw[c]):
            continue                    # text categories: turned into the saved codes when predicting
        if kind == "number":
            values = raw[c].astype(float) if pd.api.types.is_bool_dtype(raw[c]) else raw[c]
            converted = infer_kind(values)[1]
            if not pd.api.types.is_float_dtype(converted):      # mostly text: read what can be read
                converted = pd.to_numeric(values.astype(str).str.replace(",", "", regex=False), errors="coerce")
            unreadable += int((converted.isna() & raw[c].notna()).sum())
            ready[c] = converted.astype(float)
        else:
            ready[c] = as_kind(raw[c], kind)
    p = model.predict(ready)
    if model.task == "number":
        half = model.half_width(p[:, 0])
        raw[f"predicted {model.target}"] = p[:, 0]
        raw["likely low"], raw["likely high"] = p[:, 0] - half, p[:, 0] + half
    else:
        raw[f"predicted {model.target}"] = [model.classes[i] for i in p.argmax(axis=1)]
        for i, c in enumerate(model.classes):
            raw[f"chance of {c}"] = p[:, i]
    return raw, unreadable
