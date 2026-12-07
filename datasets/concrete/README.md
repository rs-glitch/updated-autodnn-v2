# Concrete compressive strength

Laboratory tests of 1,030 concrete samples: the amount of each ingredient per
cubic metre, the age at testing, and the compressive strength reached.

| | |
|---|---|
| Rows | 1,030 |
| Columns | 9 (8 inputs, 1 result) |
| Gaps | None |
| Created by | I-Cheng Yeh |
| Published | UCI Machine Learning Repository, 1998 |
| Dataset DOI | [10.24432/C5PK67](https://doi.org/10.24432/C5PK67) |
| Page | https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |

## Columns

| `data.csv` | Original name | Unit | Range |
|---|---|---|---|
| cement | Cement (component 1) | kg per m³ of mix | 102 to 540 |
| blast_furnace_slag | Blast Furnace Slag (component 2) | kg per m³ | 0 to 359.4 |
| fly_ash | Fly Ash (component 3) | kg per m³ | 0 to 200.1 |
| water | Water (component 4) | kg per m³ | 121.8 to 247 |
| superplasticizer | Superplasticizer (component 5) | kg per m³ | 0 to 32.2 |
| coarse_aggregate | Coarse Aggregate (component 6) | kg per m³ | 801 to 1,145 |
| fine_aggregate | Fine Aggregate (component 7) | kg per m³ | 594 to 992.6 |
| age | Age | days | 1 to 365 |
| strength | Concrete compressive strength | MPa | 2.33 to 82.6 |

## Watch for

- **The same mix appears several times, tested at different ages.** There are
  427 distinct mixes in 1,030 rows, and 25 rows are exact duplicates. A random
  split would test models on mixes they have already seen. The application keeps
  each mix on one side of the test automatically. Its built-in sample keeps more
  decimal places, which separates one pair of mixes, so it reports 428.
- Strength depends strongly on age and on the water-to-cement ratio, which is
  not a column. Add it under New Column as `water / cement`.

## How to cite

Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5PK67

The accompanying paper: Yeh, I. (1998). Modeling of strength of high-performance
concrete using artificial neural networks. *Cement and Concrete Research* 28(12).
https://doi.org/10.1016/S0008-8846(98)00165-3
