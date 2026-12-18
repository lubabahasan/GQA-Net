# Extra statistics: `run_E1_main`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 10 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | -0.0037 | [-0.0220, +0.0147] | 0.723 | 0.068 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | +0.0050 | [-0.0092, +0.0193] | 0.532 | 0.043 | equivalent within +-0.02 (TOST p = 0.043) |
| auroc | Hybrid, no entanglement - Classical twin | -0.0087 | [-0.0308, +0.0134] | 0.488 | 0.186 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0200 | [+0.0102, +0.0298] | 0.005 | 0.497 | different (corrected t p = 0.005) |
| auroc | Logistic regression - Classical twin | +0.0163 | [+0.0010, +0.0316] | 0.083 | 0.334 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Random forest | +0.0015 | [-0.0061, +0.0092] | 0.723 | 0.001 | equivalent within +-0.02 (TOST p = 0.001) |
| brier | Hybrid (quantum) - Classical twin | -0.0023 | [-0.0239, +0.0192] | 0.847 | 0.084 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | -0.0015 | [-0.0162, +0.0132] | 0.855 | 0.023 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | -0.0008 | [-0.0271, +0.0255] | 0.955 | 0.107 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0168 | [-0.0284, -0.0052] | 0.026 | 0.313 | different |
| brier | Logistic regression - Classical twin | -0.0191 | [-0.0378, -0.0005] | 0.092 | 0.467 | no evidence of difference |
| brier | Logistic regression - Random forest | +0.0006 | [-0.0040, +0.0051] | 0.824 | 0.000 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | -0.0012 | [-0.0259, +0.0234] | 0.928 | 0.098 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0022 | [-0.0295, +0.0339] | 0.902 | 0.165 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | -0.0034 | [-0.0481, +0.0412] | 0.891 | 0.257 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0260 | [-0.0414, -0.0107] | 0.012 | 0.756 | different |
| ece | Logistic regression - Classical twin | -0.0273 | [-0.0542, -0.0004] | 0.096 | 0.684 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0014 | [-0.0113, +0.0085] | 0.800 | 0.004 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 63.91 +- 3.33
- Hybrid, no entanglement: 57.45 +- 2.45
- Logistic regression: 0.01 +- 0.00
- Random forest: 0.60 +- 0.07
- Classical twin: 3.43 +- 0.30
- Whole run energy: {'co2_kg': 0.016965116299243986, 'energy_kwh': 0.02437061511390687}

## Subgroups by Sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | F | 193 | 0.26 | 0.71 (0.52-0.78) | 0.88 (0.84-0.94) | 0.874 |
| Hybrid (quantum) | M | 725 | 0.63 | 0.89 (0.85-0.91) | 0.77 (0.73-0.83) | 0.891 |
| Hybrid, no entanglement | F | 193 | 0.26 | 0.76 (0.67-0.89) | 0.85 (0.79-0.91) | 0.879 |
| Hybrid, no entanglement | M | 725 | 0.63 | 0.90 (0.86-0.92) | 0.77 (0.72-0.82) | 0.887 |
| Logistic regression | F | 193 | 0.26 | 0.78 (0.65-0.87) | 0.90 (0.84-0.94) | 0.924 |
| Logistic regression | M | 725 | 0.63 | 0.92 (0.89-0.94) | 0.79 (0.74-0.84) | 0.917 |
| Random forest | F | 193 | 0.26 | 0.79 (0.65-0.87) | 0.88 (0.83-0.93) | 0.912 |
| Random forest | M | 725 | 0.63 | 0.92 (0.89-0.94) | 0.80 (0.75-0.84) | 0.918 |
| Classical twin | F | 193 | 0.26 | 0.77 (0.58-0.83) | 0.85 (0.77-0.89) | 0.872 |
| Classical twin | M | 725 | 0.63 | 0.90 (0.86-0.92) | 0.77 (0.72-0.82) | 0.885 |

- Hybrid (quantum): sens(F) - sens(M) = -0.22 (bootstrap 95% CI -0.37 to -0.09)
- Hybrid, no entanglement: sens(F) - sens(M) = -0.09 (bootstrap 95% CI -0.21 to +0.01)
- Logistic regression: sens(F) - sens(M) = -0.13 (bootstrap 95% CI -0.26 to -0.01)
- Random forest: sens(F) - sens(M) = -0.14 (bootstrap 95% CI -0.27 to -0.03)
- Classical twin: sens(F) - sens(M) = -0.17 (bootstrap 95% CI -0.30 to -0.05)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.

## Subgroups by Cholesterol recorded
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | Cholesterol measured | 746 | 0.48 | 0.85 (0.80-0.87) | 0.84 (0.82-0.89) | 0.903 |
| Hybrid (quantum) | Cholesterol missing | 172 | 0.88 | 0.94 (0.86-0.95) | 0.28 (0.11-0.47) | 0.699 |
| Hybrid, no entanglement | Cholesterol measured | 746 | 0.48 | 0.85 (0.82-0.89) | 0.82 (0.79-0.87) | 0.895 |
| Hybrid, no entanglement | Cholesterol missing | 172 | 0.88 | 0.96 (0.89-0.97) | 0.31 (0.08-0.42) | 0.737 |
| Logistic regression | Cholesterol measured | 746 | 0.48 | 0.87 (0.83-0.90) | 0.85 (0.82-0.89) | 0.924 |
| Logistic regression | Cholesterol missing | 172 | 0.88 | 0.98 (0.94-0.99) | 0.35 (0.18-0.57) | 0.834 |
| Random forest | Cholesterol measured | 746 | 0.48 | 0.88 (0.85-0.92) | 0.85 (0.82-0.89) | 0.927 |
| Random forest | Cholesterol missing | 172 | 0.88 | 0.96 (0.91-0.98) | 0.30 (0.15-0.52) | 0.795 |
| Classical twin | Cholesterol measured | 746 | 0.48 | 0.85 (0.81-0.88) | 0.82 (0.78-0.85) | 0.893 |
| Classical twin | Cholesterol missing | 172 | 0.88 | 0.96 (0.89-0.97) | 0.37 (0.18-0.57) | 0.753 |

- Hybrid (quantum): sens(Cholesterol measured) - sens(Cholesterol missing) = -0.07 (bootstrap 95% CI -0.13 to -0.01)
- Hybrid, no entanglement: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.08 (bootstrap 95% CI -0.13 to -0.03)
- Logistic regression: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.11 (bootstrap 95% CI -0.16 to -0.07)
- Random forest: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.07 (bootstrap 95% CI -0.11 to -0.02)
- Classical twin: sens(Cholesterol measured) - sens(Cholesterol missing) = -0.09 (bootstrap 95% CI -0.14 to -0.04)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.

## Small-data regime (learning curve)
| Training share | n train | Comparison | Mean diff | 90% CI | Verdict |
|---|---|---|---|---|---|
| 10% | 74 | Hybrid (quantum) - Classical twin | +0.0094 | [-0.0758, +0.0946] | inconclusive (neither different nor shown equivalent) |
| 10% | 74 | Hybrid (quantum) - Logistic regression | -0.0635 | [-0.1482, +0.0211] | inconclusive (neither different nor shown equivalent) |
| 10% | 74 | Classical twin - Logistic regression | -0.0730 | [-0.1766, +0.0307] | inconclusive (neither different nor shown equivalent) |
| 25% | 184 | Hybrid (quantum) - Classical twin | -0.0009 | [-0.0261, +0.0244] | inconclusive (neither different nor shown equivalent) |
| 25% | 184 | Hybrid (quantum) - Logistic regression | -0.0334 | [-0.0706, +0.0039] | inconclusive (neither different nor shown equivalent) |
| 25% | 184 | Classical twin - Logistic regression | -0.0325 | [-0.0594, -0.0056] | inconclusive (neither different nor shown equivalent) |
| 50% | 367 | Hybrid (quantum) - Classical twin | -0.0027 | [-0.0151, +0.0097] | equivalent within +-0.02 (TOST p = 0.015) |
| 50% | 367 | Hybrid (quantum) - Logistic regression | -0.0219 | [-0.0379, -0.0058] | different (corrected t p = 0.034) |
| 50% | 367 | Classical twin - Logistic regression | -0.0192 | [-0.0342, -0.0041] | different (corrected t p = 0.045) |
| 100% | 734 | Hybrid (quantum) - Classical twin | -0.0037 | [-0.0220, +0.0147] | inconclusive (neither different nor shown equivalent) |
| 100% | 734 | Hybrid (quantum) - Logistic regression | -0.0200 | [-0.0298, -0.0102] | different (corrected t p = 0.005) |
| 100% | 734 | Classical twin - Logistic regression | -0.0163 | [-0.0316, -0.0010] | inconclusive (neither different nor shown equivalent) |
