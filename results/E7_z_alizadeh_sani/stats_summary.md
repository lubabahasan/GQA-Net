# Extra statistics: `run_E8_zalizadeh`

Margin for equivalence: +-0.02 AUROC (fixed before looking at results). Seeds are averaged within each fold; tests use the 10 folds with the corrected resampled t-test (test/train ratio 0.250). Positive difference = first model better (for Brier and ECE, lower is better, so a positive difference means the first model is worse).

## Paired comparisons
| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |
|---|---|---|---|---|---|---|
| auroc | Hybrid (quantum) - Classical twin | -0.0315 | [-0.0723, +0.0092] | 0.190 | 0.692 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid (quantum) - Hybrid, no entanglement | +0.0034 | [-0.0617, +0.0686] | 0.925 | 0.326 | inconclusive (neither different nor shown equivalent) |
| auroc | Hybrid, no entanglement - Classical twin | -0.0350 | [-0.0785, +0.0085] | 0.175 | 0.728 | inconclusive (neither different nor shown equivalent) |
| auroc | Logistic regression - Hybrid (quantum) | +0.0863 | [+0.0399, +0.1327] | 0.008 | 0.986 | different (corrected t p = 0.008) |
| auroc | Logistic regression - Classical twin | +0.0548 | [+0.0116, +0.0980] | 0.045 | 0.913 | different (corrected t p = 0.045) |
| auroc | Logistic regression - Random forest | -0.0055 | [-0.0426, +0.0317] | 0.794 | 0.245 | inconclusive (neither different nor shown equivalent) |
| brier | Hybrid (quantum) - Classical twin | +0.0144 | [-0.0055, +0.0342] | 0.216 | 0.308 | no evidence of difference |
| brier | Hybrid (quantum) - Hybrid, no entanglement | +0.0168 | [-0.0201, +0.0538] | 0.426 | 0.439 | no evidence of difference |
| brier | Hybrid, no entanglement - Classical twin | -0.0024 | [-0.0262, +0.0213] | 0.855 | 0.104 | no evidence of difference |
| brier | Logistic regression - Hybrid (quantum) | -0.0583 | [-0.0967, -0.0200] | 0.021 | 0.950 | different |
| brier | Logistic regression - Classical twin | -0.0439 | [-0.0710, -0.0168] | 0.016 | 0.930 | different |
| brier | Logistic regression - Random forest | -0.0093 | [-0.0437, +0.0251] | 0.633 | 0.291 | no evidence of difference |
| ece | Hybrid (quantum) - Classical twin | +0.0244 | [-0.0100, +0.0589] | 0.226 | 0.591 | no evidence of difference |
| ece | Hybrid (quantum) - Hybrid, no entanglement | +0.0356 | [+0.0048, +0.0665] | 0.063 | 0.812 | no evidence of difference |
| ece | Hybrid, no entanglement - Classical twin | -0.0112 | [-0.0333, +0.0109] | 0.377 | 0.242 | no evidence of difference |
| ece | Logistic regression - Hybrid (quantum) | -0.0535 | [-0.0835, -0.0235] | 0.010 | 0.964 | different |
| ece | Logistic regression - Classical twin | -0.0290 | [-0.0684, +0.0103] | 0.209 | 0.658 | no evidence of difference |
| ece | Logistic regression - Random forest | -0.0333 | [-0.0915, +0.0248] | 0.321 | 0.658 | no evidence of difference |

## Training time per model (s)
- Hybrid (quantum): 23.40 +- 1.37
- Hybrid, no entanglement: 21.31 +- 0.35
- Logistic regression: 0.01 +- 0.01
- Random forest: 0.64 +- 0.01
- Classical twin: 1.27 +- 0.06

## Subgroups by Sex
| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |
|---|---|---|---|---|---|---|
| Hybrid (quantum) | Fmale | 127 | 0.68 | 0.82 (0.73-0.89) | 0.64 (0.41-0.70) | 0.815 |
| Hybrid (quantum) | Male | 176 | 0.74 | 0.80 (0.75-0.88) | 0.67 (0.67-0.89) | 0.810 |
| Hybrid, no entanglement | Fmale | 127 | 0.68 | 0.82 (0.75-0.90) | 0.77 (0.48-0.76) | 0.842 |
| Hybrid, no entanglement | Male | 176 | 0.74 | 0.80 (0.62-0.78) | 0.70 (0.55-0.81) | 0.803 |
| Logistic regression | Fmale | 127 | 0.68 | 0.89 (0.81-0.94) | 0.88 (0.74-0.95) | 0.950 |
| Logistic regression | Male | 176 | 0.74 | 0.83 (0.77-0.89) | 0.82 (0.69-0.91) | 0.893 |
| Random forest | Fmale | 127 | 0.68 | 0.83 (0.73-0.89) | 0.98 (0.87-1.00) | 0.962 |
| Random forest | Male | 176 | 0.74 | 0.75 (0.67-0.81) | 0.86 (0.74-0.94) | 0.893 |
| Classical twin | Fmale | 127 | 0.68 | 0.89 (0.81-0.94) | 0.76 (0.53-0.80) | 0.862 |
| Classical twin | Male | 176 | 0.74 | 0.84 (0.78-0.90) | 0.66 (0.57-0.83) | 0.800 |

- Hybrid (quantum): sens(Fmale) - sens(Male) = +0.00 (bootstrap 95% CI -0.11 to +0.11)
- Hybrid, no entanglement: sens(Fmale) - sens(Male) = +0.13 (bootstrap 95% CI +0.02 to +0.24)
- Logistic regression: sens(Fmale) - sens(Male) = +0.06 (bootstrap 95% CI -0.04 to +0.15)
- Random forest: sens(Fmale) - sens(Male) = +0.08 (bootstrap 95% CI -0.03 to +0.19)
- Classical twin: sens(Fmale) - sens(Male) = +0.04 (bootstrap 95% CI -0.05 to +0.13)
If the gap is similar for logistic regression and the neural models, it is a property of the data (different prevalence and presentation), not of the quantum circuit.
