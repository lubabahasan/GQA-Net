# Extra statistics: `run_E4_no_cholesterol`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 10 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | -0.0071 | [-0.0209, +0.0067] | 0.370 | 0.060 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | -0.0065 | [-0.0136, +0.0006] | 0.128 | 0.003 | equivalent within +-0.02 (TOST p = 0.003) |
| auroc | Hybrid, no entanglement - Classical twin | -0.0006 | [-0.0101, +0.0088] | 0.908 | 0.002 | equivalent within +-0.02 (TOST p = 0.002) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0166 | [+0.0048, +0.0285] | 0.030 | 0.307 | different (corrected t p = 0.030) |
| auroc | Logistic regression - Classical twin | +0.0095 | [-0.0036, +0.0227] | 0.217 | 0.089 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Random forest | +0.0024 | [-0.0076, +0.0124] | 0.672 | 0.005 | equivalent within +-0.02 (TOST p = 0.005) |
| brier | Hybrid (quantum) - Classical twin | +0.0008 | [-0.0092, +0.0108] | 0.883 | 0.003 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | +0.0039 | [-0.0033, +0.0111] | 0.351 | 0.001 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | -0.0030 | [-0.0126, +0.0065] | 0.573 | 0.005 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0139 | [-0.0232, -0.0047] | 0.022 | 0.130 | different |
| brier | Logistic regression - Classical twin | -0.0131 | [-0.0256, -0.0006] | 0.086 | 0.169 | no evidence of difference |
| brier | Logistic regression - Random forest | -0.0007 | [-0.0077, +0.0063] | 0.861 | 0.000 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | +0.0112 | [-0.0137, +0.0361] | 0.430 | 0.267 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0146 | [-0.0051, +0.0343] | 0.207 | 0.313 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | -0.0034 | [-0.0207, +0.0140] | 0.730 | 0.057 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0352 | [-0.0537, -0.0167] | 0.007 | 0.917 | different |
| ece | Logistic regression - Classical twin | -0.0240 | [-0.0538, +0.0058] | 0.174 | 0.594 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0114 | [-0.0242, +0.0013] | 0.135 | 0.124 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 79.76 +- 2.01
- Hybrid, no entanglement: 73.72 +- 1.80
- Logistic regression: 0.01 +- 0.01
- Random forest: 0.72 +- 0.02
- Classical twin: 3.34 +- 0.24

## Subgroups by Sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | F | 193 | 0.26 | 0.73 (0.69-0.90) | 0.87 (0.78-0.90) | 0.868 |
| Hybrid (quantum) | M | 725 | 0.63 | 0.89 (0.84-0.90) | 0.77 (0.73-0.83) | 0.884 |
| Hybrid, no entanglement | F | 193 | 0.26 | 0.77 (0.63-0.86) | 0.87 (0.79-0.91) | 0.884 |
| Hybrid, no entanglement | M | 725 | 0.63 | 0.89 (0.87-0.92) | 0.78 (0.72-0.82) | 0.896 |
| Logistic regression | F | 193 | 0.26 | 0.70 (0.56-0.81) | 0.90 (0.85-0.95) | 0.910 |
| Logistic regression | M | 725 | 0.63 | 0.91 (0.88-0.93) | 0.78 (0.73-0.83) | 0.911 |
| Random forest | F | 193 | 0.26 | 0.74 (0.58-0.83) | 0.88 (0.82-0.92) | 0.899 |
| Random forest | M | 725 | 0.63 | 0.90 (0.88-0.93) | 0.78 (0.74-0.83) | 0.911 |
| Classical twin | F | 193 | 0.26 | 0.70 (0.58-0.83) | 0.86 (0.81-0.92) | 0.874 |
| Classical twin | M | 725 | 0.63 | 0.90 (0.87-0.92) | 0.76 (0.72-0.82) | 0.889 |

- Hybrid (quantum): sens(F) - sens(M) = -0.05 (bootstrap 95% CI -0.17 to +0.06)
- Hybrid, no entanglement: sens(F) - sens(M) = -0.14 (bootstrap 95% CI -0.26 to -0.02)
- Logistic regression: sens(F) - sens(M) = -0.21 (bootstrap 95% CI -0.33 to -0.08)
- Random forest: sens(F) - sens(M) = -0.19 (bootstrap 95% CI -0.32 to -0.06)
- Classical twin: sens(F) - sens(M) = -0.18 (bootstrap 95% CI -0.31 to -0.06)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.
