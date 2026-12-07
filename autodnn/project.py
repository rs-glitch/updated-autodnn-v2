"""
A project: one data file and every change made to it.

The original file is never altered. Changes are kept as a list of steps and
replayed on top of it, which makes undo exact and lets a trained model apply the
same preparation to new data.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import __version__, formula, tables
from .provenance import FeatureProvenance


def _smooth(values: pd.Series, kind: str, cutoff: float) -> pd.Series:
    """Fourth-order Butterworth filter run forwards and backwards, so the result is not shifted in time."""
    if not 0 < cutoff < 0.5:
        raise ValueError("The cutoff is a fraction of the sampling rate, between 0 and 0.5.")
    # scipy measures the cutoff against the Nyquist rate, half the sampling rate.
    # Gaps are interpolated first because the filter cannot pass over NaN.
    sos = butter(4, cutoff * 2, btype=kind, output="sos")
    return pd.Series(sosfiltfilt(sos, values.interpolate(limit_direction="both")), index=values.index)


# name -> (label, uses neighbouring rows, calculation(values, fitted numbers, parameter))
# Values a transform cannot take (log of 0, 1/0) become gaps instead of errors.
TRANSFORMS = {
    "normalize": ("Rescale 0 to 1", False, lambda v, f, p: (v - f["min"]) / ((f["max"] - f["min"]) or 1)),
    "standardize": ("Standardize", False, lambda v, f, p: (v - f["mean"]) / (f["std"] or 1)),
    "subtract_mean": ("Subtract the mean", False, lambda v, f, p: v - f["mean"]),
    "scale": ("Multiply by a factor", False, lambda v, f, p: v * (1.0 if p is None else p)),
    "shift": ("Add an offset", False, lambda v, f, p: v + (0.0 if p is None else p)),
    "log": ("Logarithm", False, lambda v, f, p: np.log(v.where(v > 0))),
    "exp": ("Exponential", False, lambda v, f, p: np.exp(v)),
    "sigmoid": ("Sigmoid", False, lambda v, f, p: 1 / (1 + np.exp(-v))),
    "sqrt": ("Square root", False, lambda v, f, p: np.sqrt(v.where(v >= 0))),
    "squared": ("Square", False, lambda v, f, p: v ** 2),
    "inverse": ("Inverse (1/x)", False, lambda v, f, p: 1 / v.where(v != 0)),
    "clip": ("Trim extremes (1st to 99th percentile)", False, lambda v, f, p: v.clip(f["p1"], f["p99"])),
    "moving_average": ("Moving average", True, lambda v, f, p: v.rolling(max(1, int(p or 5)), min_periods=1).mean()),
    "lag": ("Value some rows earlier", True, lambda v, f, p: v.shift(max(1, int(p or 1)))),
    "lowpass": ("Low-pass filter (uses later rows too)", True, lambda v, f, p: _smooth(v, "low", p or 0.1)),
    "highpass": ("High-pass filter (uses later rows too)", True, lambda v, f, p: _smooth(v, "high", p or 0.1)),
}
DATE_PARTS = {"year": "Year", "month": "Month", "dayofweek": "Day of the week", "hour": "Hour"}


def derive(df: pd.DataFrame, steps: List[Dict]) -> pd.DataFrame:
    """
    Add the engineered columns in `steps` that `df` can supply and lacks.

    Numbers learned from the original data, such as a mean, are stored in the
    step, so new data is treated exactly as the training data was.
    """
    out = df.copy(deep=False)
    for step in steps:
        if step["op"] == "encode":          # text categories as the numbers chosen at the time
            for column, codes in step["codes"].items():
                if column in out and not pd.api.types.is_numeric_dtype(out[column]):
                    out[column] = out[column].map(lambda v: codes.get(str(v), np.nan)).astype(float)
            continue
        if step["op"] not in ("transform", "formula", "date_part") or step["name"] in out:
            continue
        if any(c not in out for c in step["sources"]):
            continue
        if step["op"] == "formula":
            values = formula.evaluate(step["formula"], out)
        elif step["op"] == "date_part":
            values = getattr(out[step["sources"][0]].dt, step["part"])
        else:
            values = TRANSFORMS[step["how"]][2](out[step["sources"][0]], step["fit"], step.get("amount"))
        out[step["name"]] = pd.Series(values, index=out.index).astype(float).replace([np.inf, -np.inf], np.nan)
    return out


class Project:
    """A project folder: the copied data file, project.json with the list of steps, and runs/."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.id = self.folder.name
        self.lock = threading.RLock()
        self.meta = json.loads((self.folder / "project.json").read_text(encoding="utf-8"))
        self._raw: Optional[pd.DataFrame] = None
        self._cache: Dict = {}

    # -- files -------------------------------------------------------------

    @classmethod
    def create(cls, root: Path, filename: str, source: Path, title: str = "", note: str = "") -> "Project":
        ext = Path(filename).suffix.lower()
        folder = Path(root) / uuid.uuid4().hex[:10]
        folder.mkdir(parents=True)
        try:
            shutil.copyfile(source, folder / f"data{ext}")
            digest = hashlib.sha256((folder / f"data{ext}").read_bytes()).hexdigest()
            (folder / "project.json").write_text(json.dumps({
                "title": title or Path(filename).stem, "filename": Path(filename).name, "data": f"data{ext}",
                "sha256": digest, "created": datetime.now().isoformat(timespec="seconds"),
                "note": note, "version": __version__, "steps": []}, indent=2), encoding="utf-8")
            project = cls(folder)
            project.df                  # fails here, not later, if the file cannot be read
            project._save()
            return project
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def _save(self):
        self.meta["rows"], self.meta["columns"] = len(self.df), len(self.visible)
        # Written beside the file and then renamed over it, so a crash part way
        # through leaves the previous project.json intact.
        temporary = self.folder / "project.json.new"
        temporary.write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        temporary.replace(self.folder / "project.json")

    @property
    def steps(self) -> List[Dict]:
        return self.meta["steps"]

    # -- data --------------------------------------------------------------

    def _build(self):
        """Replay every step on the original file."""
        if self._raw is None:
            raw = tables.read_table(self.folder / self.meta["data"])
            self._raw_kinds = {}
            columns = {}
            for name in raw.columns:
                self._raw_kinds[name], columns[name] = tables.infer_kind(raw[name])
            self._raw = pd.DataFrame(columns)
            # Judged on the whole file: filtering rows would leave gaps in the numbering.
            self._row_numbers = {c for c in columns if tables.looks_like_row_number(columns[c])}
        # The parsed file is kept between rebuilds; only the steps are replayed.
        df, kinds, hidden, zero_fill = self._raw.copy(), dict(self._raw_kinds), set(), False
        provenance = FeatureProvenance()
        provenance.register_from_names(df.columns)
        for step in self.steps:
            if step["op"] == "kind":
                df[step["column"]] = tables.as_kind(df[step["column"]], step["kind"])
                kinds[step["column"]] = step["kind"]
            elif step["op"] == "hide":
                hidden |= set(step["columns"])
            elif step["op"] == "filter":
                keep = np.asarray(formula.evaluate(step["formula"], df), dtype=bool)
                df = df[keep].reset_index(drop=True)
            elif step["op"] == "missing":
                shown = [c for c in df.columns if c not in hidden]
                if step["how"] == "drop":
                    df = df.dropna(subset=shown).reset_index(drop=True)
                else:
                    # Applied when modelling, to inputs only: filling the target would invent answers.
                    zero_fill = True
            elif step["op"] == "encode":
                df = derive(df, [step])
                kinds.update({c: "number" for c in step["codes"]})
            else:
                df = derive(df, [step])
                kinds[step["name"]] = "number"
                provenance.register(step["name"], step["sources"])
        self._cache = {"df": df, "kinds": kinds, "hidden": hidden, "provenance": provenance, "zero_fill": zero_fill}

    def _get(self, key):
        with self.lock:
            if "df" not in self._cache:
                self._build()
            return self._cache[key]

    df = property(lambda self: self._get("df"))
    kinds = property(lambda self: self._get("kinds"))
    hidden = property(lambda self: self._get("hidden"))
    provenance = property(lambda self: self._get("provenance"))
    zero_fill = property(lambda self: self._get("zero_fill"))

    @property
    def visible(self) -> List[str]:
        return [c for c in self.df.columns if c not in self.hidden]

    def cached(self, key, calculate):
        """Results that stay valid until the data next changes."""
        with self.lock:
            self.df
            cache = self._cache
        # The calculation runs outside the lock so a slow one does not hold up other
        # threads. A change replaces self._cache with a new dict, so a result
        # finished after the change lands in the discarded one.
        if key not in cache:
            cache[key] = calculate()
        return cache[key]

    def profile(self) -> List[Dict]:
        def calculate():
            out = []
            for name in self.df.columns:
                info = tables.describe(self.df[name], self.kinds[name])
                info["derived"] = sorted(self.provenance.sources(name))
                info["hidden"] = name in self.hidden
                info["row_number"] = name in self._row_numbers
                out.append(info)
            return out
        return self.cached("profile", calculate)

    # -- changes -----------------------------------------------------------

    def add_step(self, request: Dict) -> Dict:
        """Check a requested change, apply it, and save it. Returns the stored step."""
        with self.lock:
            step = self._check(request)
            # The step is tried by rebuilding the data with it. If the rebuild fails
            # or leaves nothing usable, it is taken off again before anything is saved.
            self.steps.append(step)
            try:
                self._cache = {}
                if self.df.empty:
                    raise ValueError("No rows would be left.")
                if step.get("name") and self.df[step["name"]].isna().all():
                    raise ValueError("Every value in the new column would be missing.")
            except Exception:
                self.steps.pop()
                self._cache = {}
                raise
            self._save()
            return step

    def undo(self) -> None:
        """Remove the latest step. The data is rebuilt from the file without it."""
        with self.lock:
            if self.steps:
                self.steps.pop()
                self._cache = {}
                self._save()

    def _check(self, r: Dict) -> Dict:
        """Validate a request from the interface and turn it into a step that can be replayed."""
        op, df = r.get("op"), self.df

        def column(name, *kinds):
            if name not in df:
                raise ValueError(f"There is no column called {name}.")
            if kinds and self.kinds[name] not in kinds:
                raise ValueError(f"{name} is a {self.kinds[name]} column; this needs a {kinds[0]} column.")
            return name

        def new_name(name):
            # Square brackets would clash with column references in formulas.
            name = re.sub(r"[\[\]]", "", str(name)).strip()
            if not name:
                raise ValueError("Give the new column a name.")
            if name in df:
                raise ValueError(f"There is already a column called {name}.")
            return name

        if op == "transform":
            source, how = column(r["column"], "number"), r["how"]
            if how not in TRANSFORMS:
                raise ValueError("Unknown transform.")
            v = df[source]
            # Fitted once, now, and stored in the step: replaying on new data must
            # reuse these numbers.
            fit = {"mean": v.mean(), "std": v.std(), "min": v.min(), "max": v.max(),
                   "p1": v.quantile(0.01), "p99": v.quantile(0.99)}
            return {"op": op, "name": new_name(r.get("name") or f"{source} {how.replace('_', ' ')}"), "how": how,
                    "sources": [source], "fit": {k: float(x) for k, x in fit.items()},
                    "amount": float(r["amount"]) if r.get("amount") not in (None, "") else None}
        if op == "date_part":
            source = column(r["column"], "date")
            if r["part"] not in DATE_PARTS:
                raise ValueError("Unknown part of a date.")
            return {"op": op, "name": new_name(r.get("name") or f"{source} {r['part']}"),
                    "part": r["part"], "sources": [source]}
        if op == "formula":
            _, _, used = formula.parse(r["formula"], list(df.columns))
            return {"op": op, "name": new_name(r["name"]), "formula": r["formula"], "sources": used}
        if op == "filter":
            formula.parse(r["formula"], list(df.columns))
            result = formula.evaluate(r["formula"], df)
            if result.dtype != bool:
                raise ValueError("A filter needs a comparison, such as age > 7.")
            # The count is for the change history; replaying the filter does not use it.
            return {"op": op, "formula": r["formula"], "removed": int((~result).sum())}
        if op == "missing":
            if r["how"] not in ("drop", "zero"):
                raise ValueError("Unknown way to treat gaps.")
            return {"op": op, "how": r["how"]}
        if op == "encode":
            if r["how"] not in ("label", "ordinal"):
                raise ValueError("Unknown encoding.")
            # Codes are fixed here and stored, so later data is coded the same way
            # even if it lacks some levels or lists them in another order.
            codes = {}
            for name in self.visible:
                if self.kinds[name] == "category":
                    levels = [str(v) for v in pd.unique(df[name].dropna())]
                    if r["how"] == "ordinal":
                        levels.sort()
                    codes[name] = {v: i for i, v in enumerate(levels)}
            if not codes:
                raise ValueError("There are no category columns to encode.")
            return {"op": op, "how": r["how"], "codes": codes}
        if op == "hide":
            names = [column(c) for c in r["columns"]]
            if len(set(self.visible) - set(names)) < 2:
                raise ValueError("At least two columns must remain.")
            return {"op": op, "columns": names}
        if op == "kind":
            if r["kind"] not in tables.KINDS:
                raise ValueError("Unknown kind of column.")
            name = column(r["column"])
            # Steps computed from this column would give different values on replay.
            if any(name in s.get("sources", []) for s in self.steps):
                raise ValueError(f"Other columns were calculated from {name}. Undo those first.")
            if tables.as_kind(df[name], r["kind"]).notna().sum() == 0:
                raise ValueError(f"{name} cannot be read as a {r['kind']}.")
            return {"op": op, "column": name, "kind": r["kind"]}
        raise ValueError("Unknown change.")
