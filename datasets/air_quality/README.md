# Air quality and pollution assessment

5,000 rows of pollutant levels, weather and surroundings, each with an
air-quality rating. This is the dataset used in the published study.

| | |
|---|---|
| Rows | 5,000 |
| Columns | 10 |
| Gaps | None; no duplicate rows |
| Created by | Mujtaba Mateen |
| Published | Kaggle, 2024 |
| Dataset DOI | [10.34740/KAGGLE/DS/6197184](https://doi.org/10.34740/KAGGLE/DS/6197184) |
| Page | https://www.kaggle.com/ds/6197184 |
| Licence | **Not confirmed.** The DataCite record lists none. Check the Kaggle page before sharing the data. |
| SHA-256 of `data.csv` | starts `32d2121a9f027a99`, the same file as the published study |

## Columns

| Column | Range in the file |
|---|---|
| Temperature | 13.4 to 58.6 |
| Humidity | 36 to 128.1 |
| PM2.5 | 0 to 295 |
| PM10 | −0.2 to 315.8 |
| NO2 | 7.4 to 64.9 |
| SO2 | −6.2 to 44.9 |
| CO | 0.65 to 3.72 |
| Proximity_to_Industrial_Areas | 2.5 to 25.8 |
| Population_Density | 188 to 957 |
| Air Quality | 1 to 4: Hazardous 1, Poor 2, Moderate 3, Good 4 (500, 1,000, 1,500 and 2,000 rows) |

The DataCite record gives no units.

## Watch for

- **Values that cannot be real measurements:**
  - 30 SO2 readings and one PM10 reading are below zero, which a
    concentration cannot be.
  - 195 humidity values are above 100, up to 128.1, and relative humidity
    cannot exceed 100%.
  - The ratings split neatly 1 : 2 : 3 : 4, which is unusual for field data.

  Together these suggest the data may be generated rather than measured. Check
  the Kaggle page for how it was made before drawing physical conclusions.
- **The Air Quality rating is probably worked out from the pollutants.** It
  carries about 80% of each prediction of NO2, SO2 and Temperature. If it is
  derived from them, using it as an input is circular and the scores are
  overstated. Without it, R² is about 0.57 for NO2, 0.49 for SO2 and 0.54 for
  Temperature.
- PM10 nearly copies PM2.5 (rank correlation 0.97), so PM2.5 is easy to predict.
- No time, date or location is recorded, so no model can learn trends or local
  effects.

## How to cite

Mateen, M. (2024). Air Quality and Pollution Assessment [Dataset]. Kaggle.
https://doi.org/10.34740/KAGGLE/DS/6197184
