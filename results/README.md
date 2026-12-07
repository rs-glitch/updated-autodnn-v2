# Results

Made by `experiments/dataset_study.py` on 2026-12-05.

- **concrete/**: compressive strength of 1,030 concrete samples (Yeh 1998).
  Many rows are one mix tested at several ages; each of the 428 mixes is kept
  on one side of the test, so the score is for mixes the model has never met.
- **abalone/**: rings, which give the age, of 4,177 abalone (Nash et al. 1994).
- **air_quality/**: the dataset of the published study (Mateen 2024, 5,000 rows),
  with the paper's five engineered features added as formulas. Targets: PM2.5,
  NO2, SO2, Temperature, and the Air Quality rating as a category.

The data, sources and notes for every dataset are in `../datasets/`.

`scores.csv` and `scores.txt` hold the score on each of three splits and their
average, next to the score of always guessing the average. Running the study
also fills each `figures/` folder with predicted-against-actual charts (with the band
that should hold 90% of predictions), importance and SHAP charts, Q-Q plots,
principal components, correlations, "what predicts what", a PDF report and the
full run record. Only the scores and `summary.txt` are kept in the repository.

## Scores on rows the models never saw

Averaged over three splits:

| Data | R² | Average error |
|---|---|---|
| Concrete strength | 0.895 | 4.17 MPa |
| Abalone rings | 0.628 | 1.41 rings |
| Air quality: PM2.5 | 0.966 | 2.95 |
| Air quality: NO2 | 0.626 | 4.49 |
| Air quality: SO2 | 0.535 | 3.29 |
| Air quality: Temperature | 0.561 | 3.46 |
| Air quality: rating, as a category | 95.6% right (guessing the commonest: 40%) | |

## What drives the predictions (mean |SHAP|)

- **Concrete:** age 7.6, cement 6.9, water 4.3, blast-furnace slag 3.5. Strength
  rises with age, cement and slag, and falls with water.
- **Abalone:** shucked weight 2.5, whole weight 2.3, shell weight 1.4. For a given
  whole weight, more shucked (meat) weight means a younger animal.
- **Air quality:** the Air Quality rating carries 69-79% of each prediction of
  NO2, SO2 and Temperature, and PM10 carries 80% of the PM2.5 prediction. The
  results flag both. PM10 is a separate measurement, so for PM2.5 the flag is a
  prompt to check whether you would know PM10 in advance. The rating is probably worked out from the
  pollutants, so the NO2, SO2 and Temperature scores are likely overstated;
  without the rating they are about 0.57, 0.49 and 0.54.
- **Withheld automatically:** each engineered feature built from a target, for
  example `NO2_SO2_sum` when predicting NO2 or SO2.
