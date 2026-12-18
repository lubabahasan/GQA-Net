# Capacity sweep: hybrid circuit depth vs classical twin width

Attention: off. 10 folds, 3 seeds averaged within each fold. 95% intervals use the corrected resampled t-test (Nadeau & Bengio 2003).

| Model | Size | Middle-block params | Total params | Mean AUROC | 95% CI | Train time (s) |
|---|---|---|---|---|---|---|
| hybrid | L=1 | 15 | 131 | 0.9232 | [0.897, 0.950] | 40.6 |
| hybrid | L=2 | 30 | 146 | 0.9248 | [0.897, 0.953] | 60.4 |
| hybrid | L=3 | 45 | 161 | 0.9245 | [0.899, 0.950] | 78.9 |
| hybrid | L=4 | 60 | 176 | 0.9255 | [0.898, 0.953] | 97.1 |
| hybrid | L=5 | 75 | 191 | 0.9266 | [0.899, 0.954] | 115.4 |
| logreg | - | 0 | 21 | 0.9291 | [0.906, 0.953] | 0.0 |
| twin | h=1 | 26 | 142 | 0.9242 | [0.901, 0.947] | 2.4 |
| twin | h=2 | 42 | 158 | 0.9256 | [0.906, 0.946] | 2.4 |
| twin | h=4 | 74 | 190 | 0.9227 | [0.894, 0.951] | 2.5 |
| twin | h=8 | 138 | 254 | 0.9261 | [0.904, 0.948] | 2.5 |
| twin | h=16 | 266 | 382 | 0.9237 | [0.902, 0.946] | 2.5 |

## Each hybrid depth against the best twin and against logistic regression

| Hybrid | vs best twin (h=8): diff [95% CI], p | vs logistic regression: diff [95% CI], p |
|---|---|---|
| L=1 | -0.0030 [-0.010, +0.004], p=0.378 | -0.0060 [-0.014, +0.002], p=0.123 |
| L=2 | -0.0013 [-0.011, +0.008], p=0.762 | -0.0043 [-0.016, +0.008], p=0.438 |
| L=3 | -0.0016 [-0.008, +0.005], p=0.589 | -0.0046 [-0.012, +0.003], p=0.177 |
| L=4 | -0.0006 [-0.011, +0.010], p=0.899 | -0.0036 [-0.015, +0.008], p=0.507 |
| L=5 | +0.0004 [-0.012, +0.013], p=0.939 | -0.0026 [-0.017, +0.012], p=0.703 |

**Best hybrid (L=5) minus best twin (h=8):** +0.0004 AUROC, 95% CI [-0.012, +0.013], corrected p = 0.939.
Logistic regression mean AUROC: 0.9291.

Note: both best configurations are chosen after seeing the results, so read the best-vs-best line as descriptive, not as a confirmatory test.
