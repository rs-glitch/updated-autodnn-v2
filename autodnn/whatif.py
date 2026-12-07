"""Trying out inputs on a trained model: response curves, and searching for a goal."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import RANDOM_SEED
from .models import Predictor

CURVE_POINTS = 25                       # points along each response curve


def controls(m: Predictor) -> List[Dict]:
    """
    One control per input, limited to the values the data covers. A number with eight or fewer
    distinct values lists them, so the control can offer only those.
    """
    out = []
    for name in m.inputs:
        values = m.reference[name].dropna()
        kind = m.input_kinds[name]
        if kind == "number":
            levels = np.unique(values)
            out.append({"name": name, "kind": kind, "min": float(values.min()), "max": float(values.max()),
                        "start": float(values.median()), "whole": bool((levels % 1 == 0).all()),
                        "levels": levels.tolist() if len(levels) <= 8 else None})
        elif kind == "date":
            out.append({"name": name, "kind": kind, "min": str(values.min().date()),
                        "max": str(values.max().date()), "start": str(values.max().date())})
        else:
            top = [str(v) for v in values.value_counts().index[:40]]
            out.append({"name": name, "kind": "category", "levels": top, "start": top[0]})
    return out


def _frame(m: Predictor, rows: List[Dict]) -> pd.DataFrame:
    """Control values as a table, with numbers and dates read the way the model expects."""
    df = pd.DataFrame(rows, columns=m.inputs)
    for name in m.inputs:
        if m.input_kinds[name] == "number":
            df[name] = pd.to_numeric(df[name], errors="coerce").astype(float)
        elif m.input_kinds[name] == "date":
            df[name] = pd.to_datetime(df[name], errors="coerce")
    return df


def profile(m: Predictor, values: Dict, output: int = 0) -> Dict:
    """The prediction for one case, and how it would change along every input."""
    values = {c: values.get(c) for c in m.inputs}
    # Row 0 is the case itself; every curve's points follow it, so one call to the model covers all.
    rows, places = [values], {}
    for control in controls_cached(m):
        name = control["name"]
        if control["kind"] == "date":
            continue
        grid = control.get("levels") or np.linspace(control["min"], control["max"], CURVE_POINTS).tolist()
        places[name] = (len(rows), grid)
        rows += [{**values, name: v} for v in grid]
    X = m.matrix(_frame(m, rows))
    p = m.predict_matrix(X)
    out: Dict = {"curves": {n: {"x": grid, "y": p[start:start + len(grid), output].tolist()}
                            for n, (start, grid) in places.items()},
                 "distance": float(m.distance(X[:1])[0])}
    if m.task == "number":
        centre, half = float(p[0, 0]), float(m.half_width(p[:1, 0])[0])
        out.update(value=centre, low=centre - half, high=centre + half)
    else:
        out.update(value=float(p[0, output]), chances=p[0].tolist())
    return out


def controls_cached(m: Predictor) -> List[Dict]:
    """`controls(m)`, worked out once and kept on the predictor."""
    if not hasattr(m, "_controls"):
        m._controls = controls(m)
    return m._controls


def seek(m: Predictor, goal: str, amount: Optional[float], values: Dict, locked: List[str],
         output: int = 0, generations: int = 14, size: int = 160) -> Dict:
    """
    Search for inputs that reach a goal ("max", "min" or "value") while staying
    close to combinations that really occur in the data.

    A small genetic search: real rows are the first population, children mix two parents
    and nudge some numbers, and the best `size` of parents and children survive each generation.
    """
    if goal not in ("max", "min", "value") or (goal == "value" and amount is None):
        raise ValueError("Say what to aim for: the highest, the lowest, or a value.")
    rng = np.random.default_rng(RANDOM_SEED)
    free = [c for c in controls_cached(m) if c["name"] not in locked and c["kind"] != "date"]
    if not free:
        raise ValueError("Leave at least one input unlocked.")
    held = {c: values.get(c) for c in m.inputs if c not in {f["name"] for f in free}}
    fixed = _frame(m, [{c: held.get(c) for c in m.inputs}])
    # Misses are measured in target ranges, so the distance penalty weighs the same for any units.
    spread = (m.target_range[1] - m.target_range[0] or 1.0) if m.task == "number" else 1.0

    def impose(df):
        """Restore locked inputs and keep free ones within the values the data allows."""
        for name in held:
            df[name] = np.repeat(fixed[name].to_numpy(), len(df))
        for c in free:
            if c["kind"] == "number":
                v = df[c["name"]].clip(c["min"], c["max"])
                if c["levels"]:             # only values that occur
                    levels = np.array(c["levels"])
                    v = levels[np.abs(v.to_numpy()[:, None] - levels).argmin(axis=1)]
                df[c["name"]] = np.round(v) if c["whole"] else v
        return df.reset_index(drop=True)

    def judge(df):
        """Lower is better: distance from the goal, plus a penalty once a case is lonelier than 95% of real rows."""
        X = m.matrix(df)
        p = m.predict_matrix(X)[:, output]
        miss = -p / spread if goal == "max" else p / spread if goal == "min" else np.abs(p - amount) / spread
        gap = m.distance(X)
        return miss + 0.5 * np.maximum(0, gap - 1), p, gap

    # Start from real rows; any gaps in them take the column's typical value.
    start = m.reference.copy()
    for name in start.columns:
        known = start[name].dropna()
        if known.empty:
            continue
        start[name] = start[name].fillna(known.median() if m.input_kinds[name] == "number" else known.mode().iloc[0])
    people = impose(start.sample(size, replace=True, random_state=RANDOM_SEED).reset_index(drop=True))
    scores, p, gap = judge(people)
    for g in range(generations):
        # Parents are picked by tournaments of two: the population is sorted, so the smaller of two
        # random indices is the fitter. The first generation pairs each row with a random other.
        a, b = (people.iloc[np.minimum(rng.integers(0, size, size), rng.integers(0, size, size))]
                for _ in range(2)) if g else (people, people.iloc[rng.permutation(size)])
        child = a.reset_index(drop=True).copy()
        other = b.reset_index(drop=True)
        for c in free:
            name, pick = c["name"], rng.random(size) < 0.5
            if c["kind"] == "number":
                # About 40% of children move this input, by steps that start at 12% of its range
                # and shrink by 15% each generation.
                step = rng.normal(0, 0.12 * 0.85 ** g, size) * (c["max"] - c["min"]) * (rng.random(size) < 0.4)
                child[name] = np.where(pick, child[name], other[name]).astype(float) + step
            else:
                child[name] = np.where(pick, child[name], other[name])
        child = impose(child)
        s2, p2, gap2 = judge(child)
        merged = pd.concat([people, child], ignore_index=True)
        scores, p, gap = (np.concatenate(pair) for pair in ((scores, s2), (p, p2), (gap, gap2)))
        order = np.argsort(scores, kind="stable")[:size]    # fittest first, which the tournament relies on
        people, scores, p, gap = merged.iloc[order].reset_index(drop=True), scores[order], p[order], gap[order]
    best = people.iloc[0]
    found = {c: (None if pd.isna(best[c]) else float(best[c]) if m.input_kinds[c] == "number" else str(best[c]))
             for c in m.inputs}
    return {"values": found, "value": float(p[0]), "distance": float(gap[0])}
