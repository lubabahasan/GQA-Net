# Extra statistics: `run_E6_noise`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 5 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | -0.0054 | [-0.0280, +0.0173] | 0.641 | 0.120 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | -0.0062 | [-0.0173, +0.0049] | 0.298 | 0.029 | equivalent within +-0.02 (TOST p = 0.029) |
| auroc | Hybrid, no entanglement - Classical twin | +0.0009 | [-0.0225, +0.0243] | 0.941 | 0.078 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0253 | [+0.0112, +0.0395] | 0.019 | 0.767 | different (corrected t p = 0.019) |
| auroc | Logistic regression - Classical twin | +0.0200 | [-0.0060, +0.0460] | 0.177 | 0.500 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Random forest | +0.0003 | [-0.0120, +0.0126] | 0.960 | 0.013 | equivalent within +-0.02 (TOST p = 0.013) |
| brier | Hybrid (quantum) - Classical twin | +0.0001 | [-0.0246, +0.0248] | 0.992 | 0.080 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | +0.0106 | [-0.0075, +0.0288] | 0.280 | 0.167 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | -0.0105 | [-0.0466, +0.0256] | 0.568 | 0.303 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0253 | [-0.0404, -0.0102] | 0.023 | 0.753 | different |
| brier | Logistic regression - Classical twin | -0.0252 | [-0.0554, +0.0051] | 0.150 | 0.633 | no evidence of difference |
| brier | Logistic regression - Random forest | +0.0002 | [-0.0073, +0.0077] | 0.964 | 0.002 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | -0.0043 | [-0.0342, +0.0256] | 0.775 | 0.163 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0157 | [-0.0245, +0.0558] | 0.453 | 0.414 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | -0.0199 | [-0.0823, +0.0424] | 0.533 | 0.499 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0345 | [-0.0546, -0.0144] | 0.022 | 0.901 | different |
| ece | Logistic regression - Classical twin | -0.0388 | [-0.0814, +0.0038] | 0.124 | 0.800 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0013 | [-0.0185, +0.0159] | 0.877 | 0.041 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 408.22 +- 3.34
- Hybrid, no entanglement: 338.42 +- 4.35
- Logistic regression: 0.01 +- 0.01
- Random forest: 0.71 +- 0.01
- Classical twin: 3.02 +- 0.10

## Subgroups by Sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | F | 193 | 0.26 | 0.71 (0.60-0.84) | 0.89 (0.79-0.91) | 0.877 |
| Hybrid (quantum) | M | 725 | 0.63 | 0.87 (0.84-0.90) | 0.76 (0.75-0.84) | 0.883 |
| Hybrid, no entanglement | F | 193 | 0.26 | 0.75 (0.60-0.84) | 0.88 (0.83-0.93) | 0.883 |
| Hybrid, no entanglement | M | 725 | 0.63 | 0.89 (0.86-0.92) | 0.78 (0.73-0.83) | 0.892 |
| Logistic regression | F | 193 | 0.26 | 0.78 (0.65-0.87) | 0.90 (0.84-0.94) | 0.922 |
| Logistic regression | M | 725 | 0.63 | 0.91 (0.89-0.94) | 0.79 (0.74-0.84) | 0.915 |
| Random forest | F | 193 | 0.26 | 0.78 (0.65-0.87) | 0.89 (0.83-0.93) | 0.912 |
| Random forest | M | 725 | 0.63 | 0.92 (0.89-0.94) | 0.80 (0.75-0.84) | 0.917 |
| Classical twin | F | 193 | 0.26 | 0.74 (0.58-0.83) | 0.83 (0.77-0.89) | 0.856 |
| Classical twin | M | 725 | 0.63 | 0.90 (0.86-0.92) | 0.75 (0.72-0.82) | 0.880 |

- Hybrid (quantum): sens(F) - sens(M) = -0.13 (bootstrap 95% CI -0.27 to -0.01)
- Hybrid, no entanglement: sens(F) - sens(M) = -0.15 (bootstrap 95% CI -0.27 to -0.03)
- Logistic regression: sens(F) - sens(M) = -0.13 (bootstrap 95% CI -0.26 to -0.01)
- Random forest: sens(F) - sens(M) = -0.14 (bootstrap 95% CI -0.27 to -0.03)
- Classical twin: sens(F) - sens(M) = -0.17 (bootstrap 95% CI -0.30 to -0.05)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.

## Subgroups by Cholesterol recorded
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | Cholesterol measured | 746 | 0.48 | 0.82 (0.80-0.87) | 0.83 (0.81-0.88) | 0.891 |
| Hybrid (quantum) | Cholesterol missing | 172 | 0.88 | 0.93 (0.86-0.95) | 0.27 (0.11-0.47) | 0.708 |
| Hybrid, no entanglement | Cholesterol measured | 746 | 0.48 | 0.85 (0.81-0.88) | 0.84 (0.81-0.88) | 0.900 |
| Hybrid, no entanglement | Cholesterol missing | 172 | 0.88 | 0.95 (0.90-0.97) | 0.28 (0.15-0.52) | 0.718 |
| Logistic regression | Cholesterol measured | 746 | 0.48 | 0.87 (0.83-0.90) | 0.86 (0.82-0.89) | 0.923 |
| Logistic regression | Cholesterol missing | 172 | 0.88 | 0.98 (0.94-0.99) | 0.35 (0.18-0.57) | 0.834 |
| Random forest | Cholesterol measured | 746 | 0.48 | 0.89 (0.85-0.92) | 0.86 (0.82-0.89) | 0.928 |
| Random forest | Cholesterol missing | 172 | 0.88 | 0.95 (0.91-0.98) | 0.30 (0.15-0.52) | 0.778 |
| Classical twin | Cholesterol measured | 746 | 0.48 | 0.85 (0.81-0.88) | 0.80 (0.78-0.85) | 0.888 |
| Classical twin | Cholesterol missing | 172 | 0.88 | 0.96 (0.89-0.97) | 0.32 (0.18-0.57) | 0.719 |

- Hybrid (quantum): sens(Cholesterol measured) - sens(Cholesterol missing) = -0.08 (bootstrap 95% CI -0.14 to -0.02)
- Hybrid, no entanglement: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.10 (bootstrap 95% CI -0.15 to -0.05)
- Logistic regression: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.11 (bootstrap 95% CI -0.16 to -0.07)
- Random forest: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.07 (bootstrap 95% CI -0.11 to -0.02)
- Classical twin: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.09 (bootstrap 95% CI -0.14 to -0.04)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.
