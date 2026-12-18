# Extra statistics: `run_E2_no_attention`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 10 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | -0.0011 | [-0.0084, +0.0062] | 0.787 | 0.001 | equivalent within +-0.02 (TOST p = 0.001) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | +0.0025 | [-0.0073, +0.0122] | 0.655 | 0.005 | equivalent within +-0.02 (TOST p = 0.005) |
| auroc | Hybrid, no entanglement - Classical twin | -0.0036 | [-0.0139, +0.0068] | 0.544 | 0.009 | equivalent within +-0.02 (TOST p = 0.009) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0046 | [-0.0012, +0.0105] | 0.177 | 0.000 | equivalent within +-0.02 (TOST p = 0.000) |
| auroc | Logistic regression - Classical twin | +0.0035 | [-0.0005, +0.0076] | 0.143 | 0.000 | equivalent within +-0.02 (TOST p = 0.000) |
| auroc | Logistic regression - Random forest | +0.0015 | [-0.0061, +0.0092] | 0.723 | 0.001 | equivalent within +-0.02 (TOST p = 0.001) |
| brier | Hybrid (quantum) - Classical twin | -0.0004 | [-0.0044, +0.0037] | 0.873 | 0.000 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | -0.0018 | [-0.0084, +0.0049] | 0.637 | 0.000 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | +0.0014 | [-0.0055, +0.0083] | 0.718 | 0.000 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0029 | [-0.0074, +0.0017] | 0.275 | 0.000 | no evidence of difference |
| brier | Logistic regression - Classical twin | -0.0032 | [-0.0062, -0.0003] | 0.074 | 0.000 | no evidence of difference |
| brier | Logistic regression - Random forest | +0.0006 | [-0.0040, +0.0051] | 0.824 | 0.000 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | +0.0042 | [-0.0055, +0.0139] | 0.448 | 0.007 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0035 | [-0.0107, +0.0178] | 0.662 | 0.032 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | +0.0007 | [-0.0065, +0.0079] | 0.869 | 0.000 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0104 | [-0.0244, +0.0036] | 0.205 | 0.121 | no evidence of difference |
| ece | Logistic regression - Classical twin | -0.0062 | [-0.0150, +0.0025] | 0.225 | 0.009 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0014 | [-0.0113, +0.0085] | 0.800 | 0.004 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 73.58 +- 1.80
- Hybrid, no entanglement: 67.42 +- 0.38
- Logistic regression: 0.01 +- 0.01
- Random forest: 0.70 +- 0.01
- Classical twin: 2.18 +- 0.08
- Whole run energy: {'co2_kg': 0.00522992760373799, 'energy_kwh': 0.03490807371337598}

## Subgroups by Sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | F | 193 | 0.26 | 0.76 (0.67-0.89) | 0.89 (0.83-0.94) | 0.915 |
| Hybrid (quantum) | M | 725 | 0.63 | 0.91 (0.87-0.92) | 0.79 (0.73-0.82) | 0.910 |
| Hybrid, no entanglement | F | 193 | 0.26 | 0.79 (0.67-0.89) | 0.88 (0.84-0.94) | 0.907 |
| Hybrid, no entanglement | M | 725 | 0.63 | 0.91 (0.87-0.93) | 0.77 (0.73-0.83) | 0.910 |
| Logistic regression | F | 193 | 0.26 | 0.78 (0.65-0.87) | 0.90 (0.84-0.94) | 0.924 |
| Logistic regression | M | 725 | 0.63 | 0.92 (0.89-0.94) | 0.79 (0.74-0.84) | 0.917 |
| Random forest | F | 193 | 0.26 | 0.79 (0.65-0.87) | 0.88 (0.83-0.93) | 0.912 |
| Random forest | M | 725 | 0.63 | 0.92 (0.89-0.94) | 0.80 (0.75-0.84) | 0.918 |
| Classical twin | F | 193 | 0.26 | 0.79 (0.67-0.89) | 0.89 (0.84-0.94) | 0.916 |
| Classical twin | M | 725 | 0.63 | 0.91 (0.88-0.93) | 0.78 (0.73-0.83) | 0.908 |

- Hybrid (quantum): sens(F) - sens(M) = -0.10 (bootstrap 95% CI -0.23 to +0.01)
- Hybrid, no entanglement: sens(F) - sens(M) = -0.10 (bootstrap 95% CI -0.22 to +0.00)
- Logistic regression: sens(F) - sens(M) = -0.13 (bootstrap 95% CI -0.26 to -0.01)
- Random forest: sens(F) - sens(M) = -0.14 (bootstrap 95% CI -0.27 to -0.03)
- Classical twin: sens(F) - sens(M) = -0.11 (bootstrap 95% CI -0.23 to -0.00)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.

## Subgroups by Cholesterol recorded
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | Cholesterol measured | 746 | 0.48 | 0.87 (0.83-0.90) | 0.85 (0.81-0.88) | 0.919 |
| Hybrid (quantum) | Cholesterol missing | 172 | 0.88 | 0.95 (0.88-0.96) | 0.40 (0.15-0.52) | 0.815 |
| Hybrid, no entanglement | Cholesterol measured | 746 | 0.48 | 0.88 (0.83-0.90) | 0.83 (0.81-0.88) | 0.918 |
| Hybrid, no entanglement | Cholesterol missing | 172 | 0.88 | 0.96 (0.92-0.98) | 0.44 (0.26-0.66) | 0.813 |
| Logistic regression | Cholesterol measured | 746 | 0.48 | 0.87 (0.83-0.90) | 0.85 (0.82-0.89) | 0.924 |
| Logistic regression | Cholesterol missing | 172 | 0.88 | 0.98 (0.94-0.99) | 0.35 (0.18-0.57) | 0.834 |
| Random forest | Cholesterol measured | 746 | 0.48 | 0.88 (0.85-0.92) | 0.85 (0.82-0.89) | 0.927 |
| Random forest | Cholesterol missing | 172 | 0.88 | 0.96 (0.91-0.98) | 0.30 (0.15-0.52) | 0.795 |
| Classical twin | Cholesterol measured | 746 | 0.48 | 0.87 (0.83-0.90) | 0.84 (0.81-0.88) | 0.917 |
| Classical twin | Cholesterol missing | 172 | 0.88 | 0.98 (0.94-0.99) | 0.31 (0.15-0.52) | 0.800 |

- Hybrid (quantum): sens(Cholesterol measured) - sens(Cholesterol missing) = -0.07 (bootstrap 95% CI -0.12 to -0.01)
- Hybrid, no entanglement: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.10 (bootstrap 95% CI -0.14 to -0.05)
- Logistic regression: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.11 (bootstrap 95% CI -0.16 to -0.07)
- Random forest: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.07 (bootstrap 95% CI -0.11 to -0.02)
- Classical twin: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.12 (bootstrap 95% CI -0.15 to -0.08)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.
