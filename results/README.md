# Results

Summary outputs of the thesis runs. Patient-level files (predictions and per-patient attributions)
and the PDF reports are not included, and can be regenerated with the scripts.

| Folder | Experiment |
|---|---|
| `E1_main` | Main study with learning curve |
| `E2_no_attention` | Attention off |
| `E3_no_cholesterol` | Cholesterol and its missing flag removed |
| `E4_heart_failure_299` | Heart Failure Clinical Records, 299 patients |
| `E5_noise` | 1% depolarising noise, 5 folds |
| `E6_capacity_sweep` | Circuit depth and twin width sweep |
| `E7_z_alizadeh_sani` | Z-Alizadeh Sani, 303 patients, 54 features |

Files in each run folder:

| File | Content |
|---|---|
| `performance.csv` | One row per fold, seed and model: AUROC, AUPRC, accuracy, sensitivity, specificity, Brier, ECE, training time |
| `stats_summary.md`, `stats_tests.csv` | Corrected resampled t-tests and TOST equivalence |
| `stats_subgroups.csv` | Sensitivity and specificity by sex and cholesterol status |
| `learning_curve.csv`, `stats_learning_curve.csv` | Performance by training-set size |
| `importance.csv` | Integrated-gradient importance per feature |
| `faithfulness.csv` | AUROC drop when top-ranked or random features are removed |
| `group_consistency.csv` | Attention, integrated gradients and qubit switch-off per clinical group |
| `xai_findings.md` | Plain-language summary of the explanation audit |
| `run_info.json`, `summary.json`, `schema.json` | Settings, data summary, run time and energy |
| `circuit_*.json` | Circuit structure |

Some files refer to the original run folder names, which used a different numbering:
`run_E4_no_cholesterol` is E3, `run_E5_heart_failure_519` is E4, `run_E6_noise` is E5,
`run_E7_capacity` is E6 and `run_E8_zalizadeh` is E7.

To redraw the equivalence forest plot from these files:

```
python figures/make_equivalence_forest.py --results results --out figures
```
