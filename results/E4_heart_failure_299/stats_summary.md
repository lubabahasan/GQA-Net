# Extra statistics: `run_E5_heart_failure_519`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 10 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | +0.0143 | [-0.0454, +0.0741] | 0.671 | 0.433 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | +0.0310 | [-0.0206, +0.0826] | 0.299 | 0.648 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid, no entanglement - Classical twin | -0.0167 | [-0.0936, +0.0601] | 0.699 | 0.470 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0325 | [+0.0015, +0.0635] | 0.087 | 0.761 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Classical twin | +0.0468 | [-0.0053, +0.0990] | 0.134 | 0.815 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Random forest | -0.0244 | [-0.0589, +0.0101] | 0.228 | 0.589 | inconclusive (neither different nor shown equivalent) |
| brier | Hybrid (quantum) - Classical twin | -0.0075 | [-0.0461, +0.0310] | 0.728 | 0.284 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | -0.0015 | [-0.0277, +0.0248] | 0.921 | 0.114 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | -0.0061 | [-0.0374, +0.0253] | 0.731 | 0.218 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0264 | [-0.0409, -0.0119] | 0.009 | 0.781 | different |
| brier | Logistic regression - Classical twin | -0.0340 | [-0.0707, +0.0028] | 0.124 | 0.748 | no evidence of difference |
| brier | Logistic regression - Random forest | +0.0071 | [-0.0037, +0.0180] | 0.260 | 0.029 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | -0.0008 | [-0.0778, +0.0763] | 0.986 | 0.329 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0204 | [-0.0302, +0.0710] | 0.479 | 0.506 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | -0.0212 | [-0.0604, +0.0180] | 0.347 | 0.522 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0396 | [-0.0833, +0.0040] | 0.130 | 0.785 | no evidence of difference |
| ece | Logistic regression - Classical twin | -0.0404 | [-0.1211, +0.0403] | 0.383 | 0.673 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0065 | [-0.0494, +0.0363] | 0.787 | 0.289 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 29.19 +- 1.33
- Hybrid, no entanglement: 26.66 +- 0.65
- Logistic regression: 0.01 +- 0.01
- Random forest: 0.63 +- 0.02
- Classical twin: 1.34 +- 0.09

## Subgroups by sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | 0 | 105 | 0.32 | 0.60 (0.51-0.81) | 0.72 (0.59-0.80) | 0.688 |
| Hybrid (quantum) | 1 | 194 | 0.32 | 0.68 (0.62-0.83) | 0.65 (0.59-0.75) | 0.703 |
| Hybrid, no entanglement | 0 | 105 | 0.32 | 0.48 (0.31-0.63) | 0.79 (0.65-0.84) | 0.652 |
| Hybrid, no entanglement | 1 | 194 | 0.32 | 0.62 (0.47-0.71) | 0.73 (0.60-0.76) | 0.704 |
| Logistic regression | 0 | 105 | 0.32 | 0.68 (0.51-0.81) | 0.70 (0.60-0.81) | 0.746 |
| Logistic regression | 1 | 194 | 0.32 | 0.68 (0.52-0.75) | 0.70 (0.61-0.76) | 0.766 |
| Random forest | 0 | 105 | 0.32 | 0.71 (0.54-0.83) | 0.80 (0.66-0.86) | 0.817 |
| Random forest | 1 | 194 | 0.32 | 0.78 (0.66-0.86) | 0.68 (0.60-0.76) | 0.769 |
| Classical twin | 0 | 105 | 0.32 | 0.56 (0.39-0.71) | 0.74 (0.65-0.84) | 0.662 |
| Classical twin | 1 | 194 | 0.32 | 0.61 (0.46-0.70) | 0.70 (0.71-0.85) | 0.706 |

- Hybrid (quantum): sens(0) - sens(1) = -0.07 (bootstrap 95% CI -0.26 to +0.12)
- Hybrid, no entanglement: sens(0) - sens(1) = -0.13 (bootstrap 95% CI -0.33 to +0.10)
- Logistic regression: sens(0) - sens(1) = +0.03 (bootstrap 95% CI -0.17 to +0.22)
- Random forest: sens(0) - sens(1) = -0.07 (bootstrap 95% CI -0.25 to +0.11)
- Classical twin: sens(0) - sens(1) = -0.02 (bootstrap 95% CI -0.23 to +0.19)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.

## Small-data regime (learning curve)
| Training share | n train | Comparison | Mean diff | 90% CI | Verdict |
|---|---|---|---|---|---|
| 25% | 59 | Hybrid (quantum) - Classical twin | +0.0663 | [-0.0675, +0.2001] | inconclusive (neither different nor shown equivalent) |
| 25% | 59 | Hybrid (quantum) - Logistic regression | -0.0298 | [-0.2029, +0.1433] | inconclusive (neither different nor shown equivalent) |
| 25% | 59 | Classical twin - Logistic regression | -0.0961 | [-0.2144, +0.0223] | inconclusive (neither different nor shown equivalent) |
| 50% | 119 | Hybrid (quantum) - Classical twin | +0.0237 | [-0.0725, +0.1198] | inconclusive (neither different nor shown equivalent) |
| 50% | 119 | Hybrid (quantum) - Logistic regression | -0.0609 | [-0.1525, +0.0307] | inconclusive (neither different nor shown equivalent) |
| 50% | 119 | Classical twin - Logistic regression | -0.0845 | [-0.1704, +0.0014] | inconclusive (neither different nor shown equivalent) |
| 100% | 239 | Hybrid (quantum) - Classical twin | +0.0143 | [-0.0454, +0.0741] | inconclusive (neither different nor shown equivalent) |
| 100% | 239 | Hybrid (quantum) - Logistic regression | -0.0325 | [-0.0635, -0.0015] | inconclusive (neither different nor shown equivalent) |
| 100% | 239 | Classical twin - Logistic regression | -0.0468 | [-0.0990, +0.0053] | inconclusive (neither different nor shown equivalent) |
