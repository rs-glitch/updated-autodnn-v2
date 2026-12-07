"""
Training. Every model is fitted on every fold at the same time, in separate
processes, then the families are blended and judged on rows none of them saw.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import warnings
from concurrent.futures import as_completed
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import RANDOM_SEED
from .models import FAMILIES, Predictor, Schema, make_model, raw_predict
from .tables import numeric_view

# Two cores are left for the window and the rest of the system.
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))
Progress = Callable[[float, str], None]


class Cancelled(Exception):
    """Raised by `Pool.run` when the cancelled callback reports that Stop was pressed."""
    pass


# ---------------------------------------------------------------------------
# Work shared between processes
# ---------------------------------------------------------------------------

# Each worker process reads a shared file once and reuses it for every later job on the same path.
@lru_cache(maxsize=2)
def _load(path: str):
    return joblib.load(path)


def _quiet(work):
    """Run `work` with warnings silenced and native thread pools held to one thread.

    The parallelism comes from running several worker processes at once, so extra threads
    inside each one would only compete for the same cores.
    """
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore")
        return work()


def _fit_job(path, family, params, fold):
    """Fit one family on one fold; returns its predictions on unseen rows."""
    d = _load(path)
    train, valid = d["folds"][fold]

    def work():
        started = time.perf_counter()
        model = make_model(family, d["task"], len(train), d["categorical"], params)
        model.fit(d["X"][train], d["y"][train])

        def predict(rows):
            return (raw_predict(model, d["X"][rows], d["task"], d["classes"]) if len(rows)
                    else np.empty((0, max(1, d["classes"]))))
        return model, predict(valid), predict(d["holdout"]), time.perf_counter() - started
    return _quiet(work)


def _trial_job(path, family, params, folds):
    """Cross-validated loss of one candidate setting."""
    d = _load(path)

    def work():
        losses = []
        for train, valid in d["folds"][:folds]:
            model = make_model(family, d["task"], len(train), d["categorical"], params)
            model.fit(d["X"][train], d["y"][train])
            losses.append(loss(d["y"][valid], raw_predict(model, d["X"][valid], d["task"], d["classes"]), d["task"]))
        return float(np.mean(losses))
    return _quiet(work)


def _shap_job(path, rows, seed, pairs):
    """Shapley values for one chunk of rows, computed in a worker."""
    d = _load(path)
    return _quiet(lambda: shapley(d["predictor"].predict_matrix, d["X"][rows], d["background"], pairs, seed))


def _prepare_worker():
    """Load torch before any job, so the first fit does not wait for it."""
    warnings.simplefilter("ignore")
    import torch  # noqa: F401
    from sklearn import ensemble  # noqa: F401


def executor():
    """The shared process pool. It outlives each run so workers keep torch loaded; idle ones exit after 15 minutes."""
    from joblib.externals.loky import get_reusable_executor
    return get_reusable_executor(max_workers=WORKERS, timeout=900, initializer=_prepare_worker)


def warm_up() -> None:
    """Start the worker processes early, so the first training run does not wait for them."""
    executor().submit(int)


class Pool:
    """Runs jobs side by side, reporting progress and stopping at once when cancelled."""

    def __init__(self, cancelled: Callable[[], bool] = lambda: False):
        self.cancelled = cancelled
        self.folder = tempfile.mkdtemp(prefix="autodnn_")

    def __enter__(self):
        self.executor = executor()
        return self

    def __exit__(self, kind, *_):
        # On an error or a cancel, kill the workers so fits still running stop now; otherwise keep them for reuse.
        if kind is not None:
            self.executor.shutdown(wait=False, kill_workers=True)
        shutil.rmtree(self.folder, ignore_errors=True)

    def share(self, name: str, data: Dict) -> str:
        """Write `data` to the pool's temporary folder. Jobs are given the path instead of a copy of the arrays."""
        path = str(Path(self.folder) / name)
        joblib.dump(data, path)
        return path

    def run(self, jobs: Dict, on_done: Callable = lambda key, done, total: None) -> Dict:
        """`jobs` maps a key to (function, *arguments)."""
        futures = {self.executor.submit(*job): key for key, job in jobs.items()}
        results, pending = {}, set(futures)
        # A short wait on each pass means a cancel is noticed within a quarter of a second.
        while pending:
            if self.cancelled():
                raise Cancelled()
            try:
                for future in as_completed(list(pending), timeout=0.25):
                    pending.discard(future)
                    results[futures[future]] = future.result()
                    on_done(futures[future], len(results), len(futures))
                    if self.cancelled():
                        raise Cancelled()
            except TimeoutError:
                continue
            except Exception as exc:
                if type(exc).__module__ == "concurrent.futures._base" and "Timeout" in type(exc).__name__:
                    continue            # before Python 3.11 this is not the built-in TimeoutError
                raise
        return results


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def loss(y: np.ndarray, p: np.ndarray, task: str) -> float:
    """Mean squared error for numbers, log loss for categories (lower is better)."""
    if task == "number":
        return float(np.mean((y - p[:, 0]) ** 2))
    # Clipping stops one confident wrong answer from making the loss infinite.
    return float(-np.log(np.clip(p[np.arange(len(y)), y.astype(int)], 1e-6, 1)).mean())


def metrics(y: np.ndarray, p: np.ndarray, task: str) -> Dict[str, float]:
    from sklearn.metrics import f1_score, r2_score, roc_auc_score
    if task == "number":
        error = p[:, 0] - y
        return {"r2": float(r2_score(y, p[:, 0])), "rmse": float(np.sqrt(np.mean(error ** 2))),
                "mae": float(np.abs(error).mean())}
    picked, out = p.argmax(axis=1), {}
    out["accuracy"] = float((picked == y).mean())
    out["f1"] = float(f1_score(y, picked, average="macro", zero_division=0))
    out["logloss"] = loss(y, p, task)
    # AUC is undefined unless every class appears among the rows, and the multi-class form
    # needs each row of probabilities to sum to exactly 1.
    present = np.unique(y).astype(int)
    if len(present) == p.shape[1]:
        try:
            out["auc"] = float(roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else
                               roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr"))
        except ValueError:
            pass
    return out


def blend_weights(y, oof: Dict[str, np.ndarray], task: str, rounds: int = 30) -> Dict[str, float]:
    """
    Greedy ensemble selection with replacement (Caruana et al., 2004): keep adding whichever
    model helps most. Weights are the share of rounds each model was picked.
    """
    names = list(oof)
    total, counts = np.zeros_like(oof[names[0]]), dict.fromkeys(names, 0)
    for n in range(rounds):
        best = min(names, key=lambda k: loss(y, (total + oof[k]) / (n + 1), task))
        total, counts[best] = total + oof[best], counts[best] + 1
    # Families picked in under 8% of rounds are dropped, so the saved predictor does not
    # carry and run a model that adds almost nothing.
    kept = {k: c for k, c in counts.items() if c / rounds >= 0.08}
    return {k: c / sum(kept.values()) for k, c in kept.items()}


def score_range(y, p, task) -> List[float]:
    """95% bootstrap range of the headline score: accuracy for categories, R² for numbers."""
    rng = np.random.default_rng(RANDOM_SEED)
    scores = []
    for _ in range(300):
        rows = rng.integers(0, len(y), len(y))
        if task == "class":
            scores.append(float((p[rows].argmax(1) == y[rows]).mean()))
        elif np.ptp(y[rows]) > 0:           # R² is undefined when every resampled value is the same
            residual = ((y[rows] - p[rows, 0]) ** 2).sum()
            scores.append(1 - residual / ((y[rows] - y[rows].mean()) ** 2).sum())
    return [float(v) for v in np.quantile(scores, [0.025, 0.975])] if scores else []


def error_band(y, predicted, coverage: float = 0.9) -> List[List[float]]:
    """
    Conformal range: the error that `coverage` of unseen rows stayed within,
    worked out separately for low, middling and high predictions.
    """
    error = np.abs(y - predicted)
    # Up to five groups, with at least 80 rows each so every quantile rests on enough errors.
    groups = int(np.clip(len(y) // 80, 1, 5))
    out = []
    for rows in np.array_split(np.argsort(predicted), groups):
        # The (n + 1) correction of split conformal prediction, so coverage holds for a small group too.
        level = min(1.0, np.ceil((len(rows) + 1) * coverage) / len(rows))
        out.append([float(predicted[rows].mean()), float(np.quantile(error[rows], level))])
    return out


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def _deal(groups: np.ndarray, parts: int, seed: int, y=None) -> np.ndarray:
    """Give every row a part number, keeping each group in one part. With `y`, parts are stratified by class."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if y is not None:
        singles = len(np.unique(groups)) == len(groups)
        splitter = (StratifiedKFold if singles else StratifiedGroupKFold)(parts, shuffle=True, random_state=seed)
        part = np.empty(len(groups), int)
        for i, (_, rows) in enumerate(splitter.split(groups, y, None if singles else groups)):
            part[rows] = i
        return part
    # Largest group first, each to the part with fewest rows so far, keeps the parts close in size.
    # The shuffle before the stable sort breaks ties between equal-sized groups at random.
    _, codes, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(sizes))
    load, owner = np.zeros(parts), np.empty(len(sizes), int)
    for g in order[np.argsort(-sizes[order], kind="stable")]:
        owner[g] = np.argmin(load)
        load[owner[g]] += sizes[g]
    return owner[codes]


def split(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, task: str, how: str, columns: List[str],
          folds: int, holdout: float) -> Tuple[List, np.ndarray]:
    """Cross-validation folds, and the rows held back for the final check."""
    n = len(y)
    if how == "time":
        when = numeric_view(df[columns[0]], "date" if df[columns[0]].dtype.kind == "M" else "number")
        order = np.argsort(when, kind="stable")
        ordered = when[order]

        def boundary(i):
            """Move a cut forward to where the time changes, so one moment never sits on both sides."""
            i = int(min(max(i, 1), n - 1))
            while i < n and ordered[i] == ordered[i - 1]:
                i += 1
            return i
        # The latest rows are held back. The earlier ones form expanding windows: each fold trains on
        # everything before its block and is checked on the block, and the first 40% always train.
        cut = boundary(n * (1 - holdout))
        edges = sorted({boundary(e) for e in np.linspace(cut * 0.4, cut, folds + 1)} | {cut})
        if cut >= n or len(edges) < 3:
            raise ValueError("There are too few different times to test on later rows.")
        return [(order[:a], order[a:b]) for a, b in zip(edges, edges[1:])], order[cut:]
    source = df[columns] if how == "group" else pd.DataFrame(X)
    # Identical rows always stay together, so no model is tested on a row it has seen.
    groups = pd.util.hash_pandas_object(source, index=False).to_numpy()
    if len(np.unique(groups)) < folds * 2:
        raise ValueError("There are too few different groups to keep rows together this way.")
    strata = y if task == "class" else None
    # The data is dealt into 1/holdout parts and part 0 is held back; the rest is dealt again,
    # with a different seed, into the cross-validation folds.
    parts = max(2, round(1 / holdout))
    held = _deal(groups, parts, RANDOM_SEED, strata) == 0
    dev = np.flatnonzero(~held)
    part = _deal(groups[dev], folds, RANDOM_SEED + 1, None if strata is None else y[dev])
    return [(dev[part != k], dev[part == k]) for k in range(folds)], np.flatnonzero(held)


def near_repeats(df: pd.DataFrame, names: List[str]) -> Optional[Dict]:
    """Find a column without which many rows become identical (one sample, measured repeatedly)."""
    if not 3 <= len(names) <= 60 or len(df) < 100:
        return None
    # A row's hash is the sum of a mixed hash per column, so the hash of the row without column c
    # is total - mixed[c], and every column can be tried without rehashing. The per-column salt
    # (the golden-ratio constant times the column's position) and the multiplier from splitmix64
    # stop equal values in different columns from cancelling. Overflow wraps modulo 2**64 on purpose.
    hashes = {c: pd.util.hash_pandas_object(df[c], index=False).to_numpy(np.uint64) for c in names}
    with np.errstate(over="ignore"):
        mixed = {c: (h ^ np.uint64(i * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)) * np.uint64(0xBF58476D1CE4E5B9)
                 for i, (c, h) in enumerate(hashes.items())}
        total = sum(mixed.values())
        counts = {c: len(np.unique(total - m)) for c, m in mixed.items()}
    # Worth reporting only if leaving the column out merges rows to at most 70% as many distinct
    # ones, while still leaving at least 20 cases to test on.
    column = min(counts, key=counts.get)
    if counts[column] > 0.7 * len(np.unique(total)) or counts[column] < 20:
        return None
    return {"column": column, "distinct": int(counts[column]), "rows": len(df),
            "together": [c for c in names if c != column]}


# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------

def shapley(predict, X: np.ndarray, background: np.ndarray, pairs: int, seed: int) -> np.ndarray:
    """
    Shapley values by sampling (Štrumbelj & Kononenko, 2014). A real row is
    turned into a background row one feature at a time, in random order and
    then in the reverse order. Returns rows x features x outputs.

    Pairing each order with its reverse (antithetic sampling) lowers the variance
    for the same number of model calls.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    out = []
    for row in X:
        rank = np.argsort(rng.random((pairs, p)), axis=1)
        rank = np.concatenate([rank, p - 1 - rank])                         # orders x features
        base = np.tile(background[rng.integers(0, len(background), pairs)], (2, 1))
        mask = rank[:, None, :] < np.arange(p + 1)[None, :, None]           # orders x steps x features
        states = np.where(mask, row, base[:, None, :])
        # All states for one row go to the model in a single call, which is much faster than one call per state.
        values = predict(states.reshape(-1, p)).reshape(2 * pairs, p + 1, -1)
        # change[:, s] is the effect of the feature switched at step s; rank maps each feature to its step.
        change = np.diff(values, axis=1)
        out.append(np.take_along_axis(change, rank[:, :, None], axis=1).mean(axis=0))
    return np.array(out).reshape(n, p, -1)


# ---------------------------------------------------------------------------
# Setting up a run
# ---------------------------------------------------------------------------

def guess_task(df, kinds, target) -> str:
    """Return "class" for categories, text and two-valued numbers, otherwise "number"."""
    if kinds[target] in ("category", "text"):
        return "class"
    return "class" if df[target].nunique() == 2 else "number"


def candidates(project, target: str) -> Dict:
    """Columns that may predict `target`, and why any others may not."""
    df, kinds = project.df, project.kinds
    if target not in project.visible:
        raise ValueError(f"There is no column called {target}.")
    if kinds[target] == "text":
        raise ValueError(f"{target} is free text, which cannot be predicted here.")
    excluded, usable = {}, []
    for info in project.profile():
        name = info["name"]
        if name == target or name in project.hidden:
            continue
        if kinds[name] == "text":
            excluded[name] = "free text or an identifier"
        elif info.get("row_number"):
            excluded[name] = "just numbers the rows"
        elif info["distinct"] < 2:
            excluded[name] = "never changes"
        else:
            usable.append(name)
    schema = Schema.of(df, kinds, usable + [target])
    codes = pd.DataFrame(schema.matrix(df), columns=usable + [target])
    allowed, leaks = project.provenance.select_predictors(codes, target)
    rows = int(df[target].notna().sum())
    return {"target": target, "task": guess_task(df, kinds, target), "predictors": allowed,
            "leaks": leaks, "unusable": excluded, "rows": rows,
            "levels": int(df[target].nunique()), "repeats": near_repeats(df, allowed),
            "dates": [c for c in project.visible if kinds[c] == "date"]}


# "trials" is how many settings are tried for each tuned family; 0 keeps the defaults.
EFFORT = {
    "quick": {"families": ["net", "boost", "linear"], "folds": 3, "trials": 0, "net": {"max_steps": 800, "epochs": 50}},
    "standard": {"families": list(FAMILIES), "folds": 5, "trials": 0, "net": {}},
    "thorough": {"families": list(FAMILIES), "folds": 5, "trials": 40, "net": {}},
}


def _suggest(trial, family: str) -> Dict:
    """Search space for one trial: boosted trees, or else the network."""
    if family == "boost":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 48, log=True),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    return {"width": trial.suggest_int("width", 64, 256, step=32), "depth": trial.suggest_int("depth", 1, 4),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.05),
            "learning_rate": trial.suggest_float("learning_rate", 5e-4, 6e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 3e-2, log=True),
            "bins": trial.suggest_int("bins", 4, 48, step=4)}


def tune(pool: Pool, path: str, family: str, trials: int, deadline: float, report) -> Dict:
    """Optuna search with several trials running at once. Returns the best settings found."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # constant_liar is marked experimental
        # constant_liar stops trials asked for in the same batch from all proposing the same point;
        # the first WORKERS trials, after the defaults, are sampled at random.
        sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED, n_startup_trials=WORKERS, constant_liar=True)
    study = optuna.create_study(sampler=sampler)
    default = ({"learning_rate": 0.06, "max_leaf_nodes": 15, "min_samples_leaf": 10, "l2_regularization": 0.01}
               if family == "boost" else
               {"width": 128, "depth": 2, "dropout": 0.0, "learning_rate": 0.002, "weight_decay": 0.0003, "bins": 24})
    study.enqueue_trial(default)        # the search can only improve on the defaults
    done = 0
    while done < trials and time.monotonic() < deadline:
        # One trial per worker per batch, each scored on only three folds to keep it cheap.
        batch = {t.number: t for t in (study.ask() for _ in range(min(WORKERS, trials - done)))}
        scores = pool.run({n: (_trial_job, path, family, _suggest(t, family), 3) for n, t in batch.items()},
                          lambda key, i, total: report((done + i) / trials))
        for n, trial in batch.items():
            study.tell(trial, scores[n])
        done += len(batch)
    return dict(study.best_params)


def train(project, spec: Dict, progress: Progress = lambda f, t: None,
          cancelled: Callable[[], bool] = lambda: False) -> Tuple[Dict, Predictor]:
    """
    Train, blend and test the models described by `spec`. Returns everything the results page
    shows, and the predictor itself.
    """
    started = time.perf_counter()
    target, effort = spec["target"], EFFORT[spec.get("effort", "standard")]
    with project.lock:          # the data as it is now, even if it is changed while training runs
        snapshot = [dict(s) for s in project.steps]
        allowed = candidates(project, target)
        df, kinds, zero_fill = project.df, dict(project.kinds), project.zero_fill
    predictors = [c for c in allowed["predictors"] if c in (spec.get("predictors") or allowed["predictors"])]
    notes, classes, how = [], [], spec.get("split", "random")
    if how == "time" and spec.get("split_columns"):
        # Later dates lie outside anything seen in training, so a date can only mislead.
        when = spec["split_columns"][0]
        if when in predictors:
            predictors.remove(when)
            notes.append(f"{when} set the order of the rows, so it was not used as an input.")
    if not predictors:
        raise ValueError("No columns are left to predict from.")
    if how == "time" and not spec.get("split_columns"):
        raise ValueError("Choose the date that orders the rows.")
    repeats = allowed["repeats"] if how == "random" else None
    if repeats and not spec.get("allow_repeats") and all(c in predictors for c in repeats["together"]):
        # The same case measured more than once must not be on both sides of the test.
        how, spec = "group", {**spec, "split_columns": repeats["together"]}
        notes.append(f"Many rows are the same case measured again, differing only in {repeats['column']} "
                     f"({repeats['distinct']:,} cases in {repeats['rows']:,} rows). Each case was kept on one "
                     "side of the test, so the score is for cases the model has never met.")
    task = spec.get("task") or allowed["task"]
    if task == "number" and kinds[target] != "number":
        raise ValueError(f"{target} holds categories, so it cannot be predicted as a number.")
    keep = df[target].notna().to_numpy()
    if not keep.all():
        notes.append(f"{int((~keep).sum()):,} rows without a value for {target} were left out.")
    if task == "class":
        counts = df[target].value_counts()
        classes = list(counts[counts >= 10].index)
        if len(classes) < 2 or len(classes) > 30:
            raise ValueError(f"Predicting categories needs 2 to 30 groups with at least 10 rows each; "
                             f"{target} has {len(classes)}.")
        if len(classes) < len(counts):
            notes.append(f"{len(counts) - len(classes)} groups with fewer than 10 rows were left out.")
            keep &= df[target].isin(classes).to_numpy()
    df = df[keep].reset_index(drop=True)
    if len(df) < 50:
        raise ValueError(f"Only {len(df)} rows can be used; at least 50 are needed.")
    if task == "class":         # codes follow the classes from most to least common
        y = df[target].map({c: i for i, c in enumerate(classes)}).to_numpy(float)
        classes = [f"{c:g}" if isinstance(c, float) else str(c) for c in classes]
    else:
        y = df[target].to_numpy(float)
    schema = Schema.of(df, kinds, predictors, zero_fill)
    X = schema.matrix(df)
    # A fifth of the rows is held back now. Nothing below looks at them until the final scores:
    # tuning, blend weights and the error band all use the cross-validation folds only.
    folds, holdout = split(df, X, y, task, how, spec.get("split_columns") or [],
                           int(spec.get("folds") or effort["folds"]), 0.2)
    families = [f for f in (spec.get("families") or effort["families"]) if f in FAMILIES]
    if not families:
        raise ValueError("Choose at least one kind of model.")
    net = {**effort["net"], **(spec.get("net") or {})}
    params = {"net": dict(net), "smooth": {k: v for k, v in net.items() if k != "bins"}}

    shared = {"X": X, "y": y, "task": task, "classes": len(classes), "folds": folds, "holdout": holdout,
              "categorical": schema.categorical}
    tuning = [f for f in ("net", "boost") if f in families] if spec.get("trials", effort["trials"]) else []
    after = 0.5 if tuning else 0.0
    with Pool(cancelled) as pool:
        path = pool.share("data", shared)
        deadline = time.monotonic() + float(spec.get("minutes", 5)) * 60
        for i, family in enumerate(tuning):
            def report(part):
                progress(after * (i + part) / len(tuning), f"Trying settings for the {FAMILIES[family].lower()}")
            report(0.0)
            # The time left is shared equally among the families still to tune.
            share = time.monotonic() + (deadline - time.monotonic()) / (len(tuning) - i)
            found = tune(pool, path, family, int(spec.get("trials", effort["trials"])), share, report)
            params[family] = {**params.get(family, {}), **found}

        if how == "time":       # early folds know little history, so refit on all of it
            everything = np.concatenate([folds[0][0], *[v for _, v in folds]])
            shared["folds"] = folds + [(everything, np.empty(0, int))]
            path = pool.share("data2", shared)
        # Longest first keeps every processor busy to the end.
        order = sorted(families, key=lambda f: ["net", "smooth", "forest", "boost", "linear"].index(f))
        jobs = {(f, k): (_fit_job, path, f, params.get(f), k) for f in order for k in range(len(shared["folds"]))}
        fitted = pool.run(jobs, lambda key, i, total: progress(
            after + (0.88 - after) * i / total, f"{FAMILIES[key[0]]}, {i} of {total} fits done"))

        seen = np.concatenate([valid for _, valid in folds])
        outputs = max(1, len(classes))
        oof, members, held, seconds = {}, {}, {}, {}
        for f in families:
            full = np.zeros((len(y), outputs))
            for k, (_, valid) in enumerate(folds):
                full[valid] = fitted[f, k][1]
            oof[f] = full[seen]
            # For a time split only the extra fit on all of the history is kept.
            use = [len(folds)] if how == "time" else range(len(folds))
            members[f] = [fitted[f, k][0] for k in use]
            held[f] = np.mean([fitted[f, k][2] for k in use], axis=0)
            seconds[f] = sum(fitted[f, k][3] for k in range(len(shared["folds"])))
        weights = blend_weights(y[seen], oof, task)
        blended = sum(w * oof[f] for f, w in weights.items())
        final = sum(w * held[f] for f, w in weights.items())

        # Columns a person would fill in: the sources of engineered columns, unless
        # those depend on neighbouring rows, which a single case does not have.
        steps = [s for s in snapshot if s["op"] in ("transform", "formula", "date_part", "encode")]
        sequence = {s["name"] for s in steps if s.get("how") in ("moving_average", "lag", "lowpass", "highpass")}
        by_name, inputs, stack = {s["name"]: s for s in steps if "name" in s}, [], list(reversed(predictors))
        while stack:
            name = stack.pop()
            if name in by_name and name not in sequence:
                stack += reversed(by_name[name]["sources"])
            elif name not in inputs:
                inputs.append(name)
        sample = df.sample(min(2000, len(df)), random_state=RANDOM_SEED).reset_index(drop=True)
        predictor = Predictor(
            target=target, task=task, schema=schema, steps=steps, inputs=inputs,
            input_kinds={c: kinds[c] for c in inputs}, weights=weights,
            members={f: members[f] for f in weights}, classes=classes,
            band=error_band(y[seen], blended[:, 0]) if task == "number" else [],
            target_range=[float(y.min()), float(y.max())] if task == "number" else [],
            reference=sample[inputs])

        progress(0.9, "Explaining the predictions")
        rng = np.random.default_rng(RANDOM_SEED)
        p = len(predictors)
        explained = rng.choice(len(X), min(len(X), 200 if p <= 30 else 100), replace=False)
        # Each ordering costs p + 1 model calls, so wider tables get fewer orderings, keeping this step short.
        pairs = int(np.clip(400 // (p + 1), 6, 24))
        background = X[rng.choice(len(X), min(200, len(X)), replace=False)]
        path = pool.share("model", {"predictor": predictor, "X": X, "background": background})
        chunks = np.array_split(explained, WORKERS * 2)
        parts = pool.run({i: (_shap_job, path, rows, RANDOM_SEED + i, pairs) for i, rows in enumerate(chunks) if len(rows)},
                         lambda key, i, total: progress(0.9 + 0.09 * i / total, "Explaining the predictions"))
        values = np.concatenate([parts[i] for i in sorted(parts)])

    importance = np.abs(values).mean(axis=(0, 2))
    ranked = np.argsort(-importance)
    share = importance[ranked[0]] / importance.sum() if importance.sum() > 0 else 0.0
    if len(predictors) >= 3 and share >= 0.6:
        notes.append(f"{predictors[ranked[0]]} carries {share:.0%} of the prediction. If it was worked out from "
                     f"{target}, or recorded after it, the score is overstated: leave it out and train again to check.")
    filters = [s["formula"] for s in snapshot if s["op"] == "filter"]
    if filters:
        notes.append("Trained and tested only on rows where " + " and ".join(filters)
                     + ". Predictions for other rows go beyond what was tested.")
    board = [{"family": f, "name": FAMILIES[f], "weight": weights.get(f, 0.0), "seconds": seconds[f],
              "cv": metrics(y[seen], oof[f], task), "test": metrics(y[holdout], held[f], task)} for f in families]
    board.sort(key=lambda b: loss(y[seen], oof[b["family"]], task))
    # The baseline guesses the mean, or the class shares, of the rows outside the test.
    if task == "number":
        plain = np.full((len(holdout), 1), np.delete(y, holdout).mean())
    else:
        plain = np.tile(np.bincount(np.delete(y, holdout).astype(int), minlength=outputs) / (len(y) - len(holdout)),
                        (len(holdout), 1))
    result = {
        "target": target, "task": task, "classes": classes, "rows": len(df), "held_out": len(holdout),
        "predictors": predictors, "inputs": inputs, "leaks": allowed["leaks"], "unusable": allowed["unusable"],
        "split": how, "split_columns": spec.get("split_columns") or [], "folds": len(folds),
        "effort": spec.get("effort", "standard"), "weights": weights, "board": board, "notes": notes,
        "steps": snapshot,
        "params": {f: params[f] for f in families if params.get(f)},
        "cv": metrics(y[seen], blended, task), "test": metrics(y[holdout], final, task),
        "test_range": score_range(y[holdout], final, task), "baseline": metrics(y[holdout], plain, task),
        "seconds": time.perf_counter() - started,
        "importance": [{"name": predictors[j], "value": float(importance[j])} for j in ranked],
        "shap": {"values": np.round(values[:, ranked[:14]], 6).tolist(), "names": [predictors[j] for j in ranked[:14]],
                 "data": [[None if np.isnan(v) else float(v) for v in X[rows, j]]
                          for rows in [explained] for j in ranked[:14]],
                 "levels": {n: schema.levels[n] for n in schema.levels}},
    }
    show = rng.choice(len(holdout), min(1500, len(holdout)), replace=False)   # points drawn on the plot
    if task == "number":
        width = predictor.half_width(final[:, 0])
        result["coverage"] = float((np.abs(final[:, 0] - y[holdout]) <= width).mean())
        result["fit"] = {"actual": y[holdout][show].tolist(), "predicted": final[show, 0].tolist(),
                         "row": df.index[holdout][show].tolist()}
        result["band"] = predictor.band
        if result["test"]["r2"] > 0.995:
            notes.append("This score is close to perfect. Check that no column was worked out from the target.")
    else:
        # When one class dominates, always guessing it is already near perfect, so no warning then.
        if result["test"]["accuracy"] > 0.995 and result["baseline"]["accuracy"] < 0.95:
            notes.append("This score is close to perfect. Check that no column was worked out from the target.")
        table = np.zeros((outputs, outputs), int)
        np.add.at(table, (y[holdout].astype(int), final.argmax(1)), 1)
        result["confusion"] = table.tolist()
    return result, predictor


# ---------------------------------------------------------------------------
# Quick scan: what predicts what
# ---------------------------------------------------------------------------

def _scan_job(path, j, rows_limit):
    """
    Predict column `j` from the columns allowed for it with a quick boosted model over three
    folds. Returns the score and, per input, how much it drops when that input is shuffled.
    """
    d = _load(path)

    def work():
        from sklearn.metrics import accuracy_score, r2_score
        names, task = d["allowed"][j], d["tasks"][j]
        rows = np.flatnonzero(~np.isnan(d["X"][:, j]))
        rng = np.random.default_rng(RANDOM_SEED)
        rows = rng.permutation(rows)[:rows_limit]
        if len(rows) < 50 or not names:
            return None
        X, y = d["X"][np.ix_(rows, names)], d["X"][rows, j]
        # "Fill with 0" applies to inputs only; rows where the target is missing were skipped above.
        X = np.where(np.isnan(X) & d["zero"][names], 0.0, X)
        cases = d["cases"].get(j)
        # Identical inputs, or the same case measured again, stay on one side of each test.
        groups = cases[rows] if cases is not None else pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
        part = _deal(groups, 3, RANDOM_SEED)
        out, drop, base = np.empty(len(y)), np.zeros(len(names)), np.empty(len(y))

        def skill(true, guess, plain):
            """R² for numbers; for classes, accuracy rescaled so the majority guess is 0 and perfect is 1."""
            if task == "number":
                return r2_score(true, guess)
            floor = accuracy_score(true, plain)
            return (accuracy_score(true, guess) - floor) / (1 - floor) if floor < 1 else 0.0
        for k in range(3):
            train, test = part != k, part == k
            cats = [i for i, n in enumerate(names) if n in d["categorical"]]
            model = make_model("boost", task, int(train.sum()), cats, {"max_iter": 120, "learning_rate": 0.1})
            model.fit(X[train], y[train])
            out[test] = model.predict(X[test])
            values, counts = np.unique(y[train], return_counts=True)
            base[test] = values[counts.argmax()]
            whole = skill(y[test], out[test], base[test])
            for i in range(len(names)):
                mixed = X[test].copy()
                mixed[:, i] = rng.permutation(mixed[:, i])
                drop[i] += max(0.0, whole - skill(y[test], model.predict(mixed), base[test])) / 3
        return float(skill(y, out, base)), drop.tolist()
    return _quiet(work)


def scan(project, progress: Progress = lambda f, t: None, cancelled=lambda: False) -> Dict:
    """Predict every column (up to 40) from the others with a fast model, for the "What predicts what" tool."""
    df, kinds = project.df, project.kinds
    names = [i["name"] for i in project.profile()
             if i["name"] not in project.hidden and kinds[i["name"]] != "text" and i["distinct"] > 1
             and not i.get("row_number")][:40]
    schema = Schema.of(df, kinds, names)
    X = schema.matrix(df)
    # The matrix is built without zero-filling, so each job can fill inputs but leave its target's gaps alone.
    zero = np.array([project.zero_fill and k != "category" for k in schema.kinds])
    codes = pd.DataFrame(X, columns=names)
    targets = [j for j, n in enumerate(names)
               if kinds[n] != "date" and not project.provenance.ancestors(n)
               and (kinds[n] == "number" or df[n].nunique() <= 12)]
    allowed = {j: [names.index(c) for c in project.provenance.select_predictors(codes, names[j])[0]] for j in targets}
    tasks = {j: "class" if guess_task(df, kinds, names[j]) == "class" else "number" for j in targets}
    cases = {}
    for j in targets:
        repeats = near_repeats(df, [names[i] for i in allowed[j]])
        if repeats:
            cases[j] = pd.util.hash_pandas_object(df[repeats["together"]], index=False).to_numpy()
    with Pool(cancelled) as pool:
        path = pool.share("scan", {"X": X, "allowed": allowed, "tasks": tasks, "categorical": set(schema.categorical),
                                   "zero": zero, "cases": cases})
        found = pool.run({j: (_scan_job, path, j, 4000) for j in targets},
                         lambda key, i, total: progress(i / total, f"Predicting {names[key]}"))
    rows = []
    for j in targets:
        if found[j]:
            score, drop = found[j]
            rows.append({"target": names[j], "task": tasks[j], "score": score,
                         "drivers": {names[i]: round(d, 4) for i, d in zip(allowed[j], drop)}})
    rows.sort(key=lambda r: -r["score"])
    return {"rows": rows, "names": names}
