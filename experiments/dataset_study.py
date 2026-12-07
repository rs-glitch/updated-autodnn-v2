#!/usr/bin/env python3
"""
The full study of one dataset, in results/<dataset>/figures/: for each target,
predicted against actual (or a confusion table), importance, SHAP and a PDF
report; for the dataset, Q-Q plots, principal components, correlations and
"what predicts what". Scores are averaged over three splits in scores.csv.

Datasets: concrete, abalone (and air_quality if wanted).
"""

import argparse
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Lets the script run from any folder without the package being installed.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib                                                   # noqa: E402

matplotlib.use("Agg")       # no display needed: figures are only saved to files

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg         # noqa: E402
from matplotlib.figure import Figure                                # noqa: E402

from autodnn import engine, explore, figures                        # noqa: E402
from autodnn.report import build_pdf                                # noqa: E402
from autodnn.store import Store                                     # noqa: E402

SAMPLES = ROOT / "autodnn" / "samples"
AIR_FEATURES = {"Temperature_squared": "Temperature ^ 2", "Humidity_squared": "Humidity ^ 2",
                "Temp_x_Humidity": "Temperature * Humidity", "PM2.5_PM10_ratio": "[PM2.5] / (PM10 + 0.001)",
                "NO2_SO2_sum": "NO2 + SO2"}
DATASETS = {
    "concrete": {"file": SAMPLES / "concrete.csv", "targets": ["strength"]},
    "abalone": {"file": SAMPLES / "abalone.csv", "targets": ["rings"]},
    "air_quality": {"file": ROOT / "data" / "air_pollution_dataset.csv",
                    "targets": ["PM2.5", "NO2", "SO2", "Temperature", "Air Quality"],
                    "formulas": AIR_FEATURES, "categories": ["Air Quality"]},
}
# Each seed deals a different fifth of the rows into the held-back test set, since engine.split uses
# engine.RANDOM_SEED. 42 is the application's default, so the first split matches what the window does.
SEEDS = (42, 1, 2)


def save(painter, path, size=(8, 6)):
    """Draw `painter(fig)` on a new figure and save it as a PNG, without pyplot."""
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    painter(fig)
    fig.savefig(path, dpi=150)


def safe(name):
    """A column name made safe for use in a file name."""
    return name.replace(".", "_").replace(" ", "_")


def scores(project, target, out_rows, quick):
    """The application at Standard effort, on three different held-back fifths of the rows."""
    for seed in SEEDS[:1] if quick else SEEDS:
        # The seed is a module global in engine; it is put back afterwards so the figures that follow
        # are trained on the default split.
        engine.RANDOM_SEED = seed
        try:
            started = time.perf_counter()
            result, _ = engine.train(project, {"target": target})
        finally:
            engine.RANDOM_SEED = 42
        row = {"target": target, "seed": seed, "split": result["split"], "seconds": time.perf_counter() - started,
               **{f"test_{k}": v for k, v in result["test"].items()},
               **{f"baseline_{k}": v for k, v in result["baseline"].items()}}
        out_rows.append(row)
        score = (f"R² {result['test']['r2']:.3f}, error {result['test']['mae']:.3g}" if result["task"] == "number"
                 else f"{result['test']['accuracy']:.1%} right")
        print(f"  {target}  split {seed}: {score}", flush=True)


def full_study(project, store, targets, folder):
    """
    Figures for the dataset as a whole, then for each target a model trained on the default split with
    its charts, PDF report and run record, all in `folder`, with the findings in summary.txt.
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = [i["name"] for i in project.profile() if i["kind"] == "number" and not i["hidden"] and i["distinct"] > 1]
    qq = {n: explore.column_detail(project, n).get("qq") for n in names}
    qq = {n: q for n, q in qq.items() if q}

    def qq_grid(fig):
        cols = 4
        axes = fig.subplots(-(-len(qq) // cols), cols, squeeze=False)
        for ax, (n, q) in zip(axes.flat, qq.items()):
            lo, hi = min(q["x"] + q["y"]), max(q["x"] + q["y"])
            ax.plot([lo, hi], [lo, hi], color=figures.INK, linewidth=1)
            ax.scatter(q["x"], q["y"], s=8, color=figures.S1)
            ax.set_title(n, fontsize=9)
        for ax in list(axes.flat)[len(qq):]:
            ax.set_visible(False)
        fig.supxlabel("If it were normal")
        fig.supylabel("Actual")
    save(qq_grid, folder / "qq_plots.png", (12, 2.6 * -(-len(qq) // 4) + 1))
    rows = explore.row_map(project)
    colour_by = next((t for t in targets if project.kinds[t] == "number"), None)
    colour = project.df[colour_by].to_numpy()[rows["rows"]] if colour_by else None
    save(lambda f: figures.row_map(f, rows, colour, colour_by or ""), folder / "pca_map.png", (9, 7))

    def scree(fig):
        ax, share = fig.add_subplot(), np.array(rows["share"])
        ax.bar(range(1, len(share) + 1), share, color=figures.S1, label="Each component")
        ax.plot(range(1, len(share) + 1), share.cumsum(), "o-", color=figures.S2, label="Running total")
        ax.set(xlabel="Component", ylabel="Share of variation", title="Principal components")
        ax.legend(frameon=False)
    save(scree, folder / "pca_scree.png")
    save(lambda f: figures.correlations(f, explore.relations(project)), folder / "correlations.png", (10, 9))
    save(lambda f: figures.scan(f, engine.scan(project)), folder / "what_predicts_what.png", (11, 7))
    lines = [f"PCA: the first two components hold {sum(rows['share'][:2]):.0%} of the variation."]
    for target in targets:
        result, predictor = engine.train(project, {"target": target})
        r = store.save_run(project, result, predictor)
        name = safe(target)
        if r["task"] == "number":
            save(lambda f: figures.fit(f.add_subplot(), r), folder / f"{name}_1_predicted_vs_actual.png", (7, 6))
            score = f"R² {r['test']['r2']:.3f} (likely {r['test_range'][0]:.3f} to {r['test_range'][1]:.3f})"
        else:
            save(lambda f: figures.confusion(f.add_subplot(), r), folder / f"{name}_1_confusion.png", (7, 6))
            score = f"{r['test']['accuracy']:.1%} right (likely {r['test_range'][0]:.1%} to {r['test_range'][1]:.1%})"
        save(lambda f: figures.importance(f.add_subplot(), r), folder / f"{name}_2_importance.png", (8, 5))
        output = 1 if r["task"] == "class" and len(r["classes"]) == 2 else 0
        save(lambda f: figures.swarm(f.add_subplot(), r, output), folder / f"{name}_3_shap.png", (9, 6))
        build_pdf(r, project, folder / f"{name}_report.pdf")
        (folder / f"{name}_run.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        top = ", ".join(f"{d['name']} {d['value']:.3g}" for d in r["importance"][:4])
        lines.append(f"{target}: {score}; split {r['split']}; models {json.dumps({k: round(v, 2) for k, v in r['weights'].items()})}")
        lines.append(f"  largest mean |SHAP|: {top}")
        lines += [f"  note: {n}" for n in r["notes"]]
        if r["leaks"]:
            lines.append("  withheld: " + ", ".join(f"{c} ({why})" for c, why in r["leaks"].items()))
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  " + "\n  ".join(lines), flush=True)


def run(key, out, quick):
    """
    Study one dataset. The project lives in a temporary store, so only what is written under `out`
    is kept. Formulas and kind changes from DATASETS are applied first, as a user would in the window.
    """
    spec = DATASETS[key]
    if not spec["file"].exists():
        print(f"{key}: {spec['file']} not found, skipped")
        return
    folder = out / key
    folder.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {key}", flush=True)
    with tempfile.TemporaryDirectory() as root:
        store = Store(Path(root))
        project = store.create(spec["file"], key)
        for name, formula in spec.get("formulas", {}).items():
            project.add_step({"op": "formula", "name": name, "formula": formula})
        for name in spec.get("categories", []):
            project.add_step({"op": "kind", "column": name, "kind": "category"})

        print("Scores", flush=True)
        rows = []
        for target in spec["targets"]:
            scores(project, target, rows, quick)
        table = pd.DataFrame(rows)
        table.to_csv(folder / "scores.csv", index=False)
        means = table.drop(columns=["seed", "split"]).groupby("target").mean().round(4)
        (folder / "scores.txt").write_text(
            f"{key}: Standard effort, scored on rows held back from training, averaged over "
            f"{len(table) // len(spec['targets'])} splits.\n\n{means.to_string()}\n", encoding="utf-8")

        print("Figures", flush=True)
        full_study(project, store, spec["targets"], folder / "figures")


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), help="one dataset (default: all)")
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--quick", action="store_true", help="one split, to check the setup")
    args = parser.parse_args()
    for key in [args.dataset] if args.dataset else ["concrete", "abalone"]:
        run(key, Path(args.out), args.quick)


if __name__ == "__main__":
    main()
