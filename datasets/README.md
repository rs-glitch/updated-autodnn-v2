# Datasets

The three datasets used with this application, each with its full data, its
source record and a README.

| Folder | Rows | Predicts | Source | Licence |
|---|---|---|---|---|
| [concrete](concrete/README.md) | 1,030 | Compressive strength (MPa) | Yeh (1998), UCI | CC BY 4.0 |
| [abalone](abalone/README.md) | 4,177 | Rings (age) | Nash et al. (1994), UCI | CC BY 4.0 |
| [air_quality](air_quality/README.md) | 5,000 | Pollutants, temperature, air-quality rating | Mateen (2024), Kaggle | Not confirmed |

In each folder:

- `data.csv`: every row, with readable column names. Open this in the application.
  The air-quality one is not in the repository until its licence is confirmed;
  download it from Kaggle (see its README).
- `data_original.csv` (UCI datasets): the file exactly as published, downloaded
  from the UCI Machine Learning Repository on 2026-12-05.
- `source.json`: the publisher's own record (UCI's dataset record, or the
  DataCite record for the Kaggle dataset).
- `README.md`: what the data is, its columns and units, how to cite it, and what
  to watch for.

The application's built-in samples in `autodnn/samples/` are prepared copies of
the two UCI datasets, and the dataset study in `experiments/` uses them, so the
scores in `results/` can be repeated exactly. The abalone sample is identical to
its `data.csv`. The concrete sample keeps the strengths to full precision, where
UCI now rounds them to two decimals.
