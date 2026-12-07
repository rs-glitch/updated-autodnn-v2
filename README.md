# Auto DNN Data Analyzer 2 (Updated)

A desktop application for finding out what a table of data can predict, without
writing code. Open a CSV, Excel or Parquet file, pick a column, and it trains a
deep network alongside four other kinds of model, combines them, and scores the
result on rows that none of them saw during training. You can then move sliders
to see how the prediction responds to each input. Everything runs on your own
computer.

This is an updated version of the previous 'autoDNN' application. This has
some bug fixes, more features and has since been validated on additional
datasets (see [Results on real data](#results-on-real-data) below).

![The application window](docs/screenshot.png)

## Install and run

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m autodnn                   # on a Mac you can also double-click start.command
```

On Linux, tkinter may need installing separately: `sudo apt install python3-tk`.

Each data file you open becomes a project in `workspace/`, next to this file,
with its changes and trained models. Use `--folder` to keep projects somewhere
else. **File > Recent Projects** reopens one where you left off.

## The window

The window has three columns. **Help > Guide** inside the application describes
them too.

**Left: from data to model.**

- *Data Loading* opens a file (or one of the two samples under **File > Open
  Sample**) and sets how gaps and text columns are handled. "Fill in each model"
  learns the fill values from training rows only.
- *Feature Study & Statistics* runs PCA, correlations, Q-Q plots, clustering and
  mutual information, saves the figures to the folder shown, and displays them
  on the right.
- *Auto DNN Analysis* predicts one column, or every column in turn. Five kinds
  of model are trained in parallel on all processor cores: a deep network, a
  smooth network, boosted trees, random trees and a linear model. They are then
  combined and scored on a fifth of the rows that was held back from the start.
  *Settings...* chooses which models to try and how the test rows are picked
  (at random, keeping groups together, or testing on later rows). Figures, SHAP
  charts, a PDF report and `metrics.csv` go to the results folder.
- *Optimize DNN Architecture* uses Optuna to search the network's settings for
  one target, within a number of trials and a time limit, then trains with the
  best ones. **Stop** ends a run at once.

**Middle: look at and reshape the data.** *Plotting Controls* draws scatter,
line, histogram, bar, pie, heatmap and box plots, and 3D scatter, surface,
wireframe and bar plots, optionally coloured by a column. Tick *Hold On* to draw
over the current plot. *Preprocessing* applies transforms to selected columns,
adds columns from formulas such as `water / (cement + [fly ash])`, filters rows
and leaves columns out. Every change can be undone, and the original file is
never modified.

**Right: what you get back.** *Plot* shows the current figure. *Results* gives
the score with its likely range, predicted against actual values with a band
that should hold 90% of predictions, what moves the prediction (Shapley values),
every model compared, and the full details. *Try It* has a slider for every
input; the prediction, its range and a response curve for each input update as
you move them, and *Find* searches for inputs that reach a goal while staying
close to combinations seen in the data.

The menus hold the rest: **Edit** for undo, change history, new columns, filters
and column kinds; **Tools** for a data preview, summary statistics,
correlations, a map of the rows and *What Predicts What*, which predicts every
column from the others in a few seconds; **Results** for the PDF report,
predicting a new file, and saving or deleting a model.

The two samples are concrete strength and abalone age, both from the UCI Machine
Learning Repository under CC BY 4.0. Their sources and quirks are in
[datasets/](datasets/README.md).

## Keeping the score honest

A score only means something if the model never saw the test rows, directly or
in disguise. The application guards against the usual ways that goes wrong.

- **Columns that give the answer away.** A column worked out from the target,
  such as temperature in °F when predicting °C, is withheld. That covers columns
  made in the application, columns recognised by name, and columns found by
  comparing values, and the results say which were withheld and why. It cannot
  catch everything: a rating that people derived from the target looks like any
  other measurement, so remove such columns yourself under *Using N columns*.
- **Near copies.** A column that matches the target almost exactly (rounded, or
  with a little noise added) is withheld too. When one input carries most of a
  prediction, or a score is close to perfect, the results point it out.
- **Repeated cases.** Identical rows never sit on both sides of the test. When
  many rows differ in only one column, each case is kept on one side. The
  concrete data, for example, holds 428 mixes each tested at several ages, so
  the score is for mixes the model has never met.
- **Time.** If the data has dates, the models can learn from earlier rows and be
  tested on later ones, and no moment falls on both sides of the test.
- **Preparation inside the model.** Filling gaps, clipping inputs to the range
  seen in training and encoding categories are all learned from training rows
  only. "Fill with 0" applies to inputs, never to the column being predicted.
- **A fixed copy of the data.** Edits made while a model trains wait until it
  finishes, and each model records the exact changes it was trained with.

## Results on real data

Scored on rows held back from training and averaged over three splits. The
files are in [results/](results/README.md) and were made with
`experiments/dataset_study.py`.

| Data | R² | Average error |
|---|---|---|
| Concrete strength, each mix kept on one side of the test | 0.895 | 4.17 MPa |
| Abalone rings | 0.628 | 1.41 rings |
| Air quality: PM2.5 | 0.966 | 2.95 |
| Air quality: NO2 | 0.626 | 4.49 |
| Air quality: SO2 | 0.535 | 3.29 |
| Air quality: temperature | 0.561 | 3.46 |
| Air quality: rating, as a category | 95.6% correct (40% by always guessing the commonest) | |

The air-quality scores need care. The rating column is probably worked out from the
pollutants, and it carries many predictions; without it, R² falls to about 0.57, 0.49 and 0.54.

The network follows TabM (Gorishniy et al., 2024): several networks that share
most of their weights are trained together and averaged, and numbers are fed in
through a piecewise-linear encoding (Gorishniy et al., 2022). Its default
settings were tuned while testing on these datasets, so treat the scores above
as a check that the method works, not as an unbiased benchmark.

## Study a dataset

```bash
python experiments/dataset_study.py                         # concrete and abalone, about 5 minutes
python experiments/dataset_study.py --dataset air_quality   # needs the CSV in data/
```

Each dataset gets a folder in `results/` with its scores on three splits. Its
`figures/` folder gets the figures, SHAP charts and a PDF report for each target.
Only the scores and `summary.txt` files are kept in the repository; run the
study to make the rest again.

The air-quality CSV is not included because its licence is not confirmed (see
[datasets/air_quality](datasets/air_quality/README.md)). Download it from Kaggle
and put it in `data/` to run that study or its tests.

## Saved models

**Results > Save Model** writes a `.joblib` file that can be loaded in Python
without the application:

```python
import joblib, pandas as pd
model = joblib.load("strength model.joblib")
model.predict(pd.read_csv("new data.csv"))
```

Loading a `.joblib` file runs code stored inside it, so only open model files
that you made yourself or that come from someone you trust. Projects in
**File > Recent Projects** use the same format.

## Tests

```bash
python -m unittest
```

Some tests drive the real window, so they need a display. The air-quality tests
are skipped unless its CSV is in `data/`.

## Code

| File in `autodnn/` | What it does |
|---|---|
| `gui.py` | The window (Tkinter) |
| `plotting.py`, `figures.py`, `report.py` | Explore plots, result charts, the PDF report |
| `store.py` | Projects and saved models on disk |
| `tables.py`, `formula.py`, `project.py` | Reading files, safe formulas, changes and undo |
| `provenance.py` | Tracking where each column came from, to catch leakage |
| `nets.py`, `models.py` | The networks, the other model families, the saved predictor |
| `engine.py` | Splitting, parallel training, tuning, blending, Shapley values |
| `whatif.py`, `explore.py` | Response curves, goal search, chart data |
| `statistics.py` | PCA, correlation, Q-Q, clustering and mutual information figures |

## Licence

MIT. See [LICENSE](LICENSE).
