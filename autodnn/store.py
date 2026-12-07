"""
Projects and trained models, kept in one folder: one subfolder per project, with
each trained model in runs/<id>/ as model.joblib plus a run.json describing it.
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import uuid
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from . import RANDOM_SEED, __version__
from .project import Project

SAMPLES = Path(__file__).parent / "samples"


def clean(value):
    """JSON has no NaN, infinity or numpy types."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def environment() -> Dict[str, str]:
    """Versions of Python and the main libraries, saved with each run so a result can be reproduced."""
    return {"autodnn": __version__, "python": platform.python_version(), "platform": platform.platform(),
            **{p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "optuna")}}


def samples() -> List[Dict]:
    return json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))


class Store:
    """The workspace folder that holds every project."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def projects(self) -> List[Dict]:
        found = []
        for path in self.root.glob("*/project.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))
            found.append({"id": path.parent.name, **{k: meta.get(k) for k in ("title", "created", "rows", "columns")}})
        return sorted(found, key=lambda m: m["created"], reverse=True)     # newest first

    def open(self, pid: str) -> Project:
        return Project(self.root / pid)

    def create(self, path: Path, title: str = "", note: str = "") -> Project:
        return Project.create(self.root, Path(path).name, Path(path), title, note)

    def sample(self, key: str) -> Project:
        info = next(s for s in samples() if s["key"] == key)
        return self.create(SAMPLES / info["file"], info["title"], info["source"])

    def delete(self, project: Project) -> None:
        shutil.rmtree(project.folder)

    # -- trained models ------------------------------------------------------

    def runs(self, project: Project) -> List[Dict]:
        out = [json.loads(p.read_text(encoding="utf-8")) for p in project.folder.glob("runs/*/run.json")]
        return sorted(out, key=lambda r: r["created"], reverse=True)

    def save_run(self, project: Project, result: Dict, predictor) -> Dict:
        rid = uuid.uuid4().hex[:8]
        folder = project.folder / "runs" / rid
        folder.mkdir(parents=True)
        joblib.dump(predictor, folder / "model.joblib", compress=3)
        result.update(id=rid, created=datetime.now().isoformat(timespec="seconds"), seed=RANDOM_SEED,
                      environment=environment(), data_sha256=project.meta["sha256"])
        # The steps the model was trained with, so new data can be prepared the same way.
        result.setdefault("steps", list(project.steps))
        result = clean(result)
        (folder / "run.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    def model(self, project: Project, rid: str):
        # joblib files are pickles: loading one can run code stored in it. Only load
        # models this application saved, or files from a source you trust.
        return joblib.load(project.folder / "runs" / rid / "model.joblib")

    def model_path(self, project: Project, rid: str) -> Path:
        return project.folder / "runs" / rid / "model.joblib"

    def delete_run(self, project: Project, rid: str) -> None:
        shutil.rmtree(project.folder / "runs" / rid)
