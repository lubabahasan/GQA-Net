# Data

The datasets are not included. Download them and place them here.

| File | Used by | Source | Licence |
|---|---|---|---|
| `heart.csv` | E1, E2, E3, E5, E6, S1, S3, S4 | [Heart Failure Prediction, Kaggle (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), 918 patients | Open Database License, contents © original authors |
| downloaded automatically | E4 | [UCI 519, Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records), 299 patients | CC BY 4.0 |
| downloaded automatically | E7 | [UCI 412, Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani), 303 patients | CC BY 4.0 |
| `heart_1025.csv` (optional) | S2 | The 1,025-record [Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), saved as `heart_1025.csv` | see the Kaggle page |

E4 and E7 are downloaded with the `ucimlrepo` package and need internet. To use a local copy instead,
pass the file with `--data` and the same `--preset`.

The main dataset merges the Cleveland, Hungarian, Switzerland, Long Beach VA and Statlog collections
of the UCI Heart Disease data (UCI 45, CC BY 4.0) and has no exact duplicates. In this file,
cholesterol is recorded as 0 for 172 patients, which the code treats as missing and flags.
