# Abalone age

Physical measurements of 4,177 abalone (a sea snail). The age is found by
cutting the shell, staining it and counting rings under a microscope; the aim is
to estimate it from easier measurements.

| | |
|---|---|
| Rows | 4,177 |
| Columns | 9 (8 inputs, 1 result) |
| Gaps | None (rows with gaps were removed by the publishers) |
| Created by | Warwick Nash, Tracy Sellers, Simon Talbot, Andrew Cawthorn, Wes Ford |
| Published | UCI Machine Learning Repository, 1994 |
| Dataset DOI | [10.24432/C55C7W](https://doi.org/10.24432/C55C7W) |
| Page | https://archive.ics.uci.edu/dataset/1/abalone |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |

## Columns

| `data.csv` | Original name | Meaning | Unit in the file |
|---|---|---|---|
| sex | Sex | M, F, or I (infant) | category |
| length | Length | Longest shell measurement | mm ÷ 200 |
| diameter | Diameter | Perpendicular to length | mm ÷ 200 |
| height | Height | With meat in shell | mm ÷ 200 |
| whole_weight | Whole_weight | Whole abalone | g ÷ 200 |
| shucked_weight | Shucked_weight | Weight of meat | g ÷ 200 |
| viscera_weight | Viscera_weight | Gut weight, after bleeding | g ÷ 200 |
| shell_weight | Shell_weight | After drying | g ÷ 200 |
| rings | Rings | Count; add 1.5 for the age in years | 1 to 29 |

## Watch for

- **The measurements were divided by 200** by the publishers. Multiply by 200 for
  millimetres and grams.
- Two animals have a height of 0, which cannot be right. Filter them out with
  `height > 0` if it matters.
- The publishers note that age also depends on things not recorded here, such as
  weather and food. Every model scores about R² 0.6.

## How to cite

Nash, W., Sellers, T., Talbot, S., Cawthorn, A., & Ford, W. (1994). Abalone
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55C7W
