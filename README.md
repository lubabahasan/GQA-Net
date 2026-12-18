# GQA-Net: A Controlled Evaluation of Hybrid Quantum-Classical Learning for Heart Disease Detection

Code and results for the CSE 400 Final Year Design Project (thesis) of Group 7,
Department of Computer Science and Engineering, University of Asia Pacific, 2026.

**GQA-Net** (Group-Qubit Attention Network) is a hybrid quantum-classical network for heart-disease
detection from routine clinical attributes. The thesis asks whether the quantum circuit itself
improves detection. To answer this, GQA-Net is compared against a **classical twin**: the same network
with the quantum circuit replaced by a classical layer of almost the same size. Explanations are
then tested for faithfulness, stability and consistency, not just displayed.

This repository is shared so that the thesis results can be checked and reproduced.

## Main findings

| Question | Answer |
|---|---|
| Does the quantum circuit improve detection? | **No.** The hybrid was never significantly better than its classical twin. Logistic regression was better than the hybrid in E1, E3 and E5 (main study: AUROC 0.929 against 0.909, corrected p = 0.005). |
| Does entanglement matter? | **No.** Removing all CNOT gates gave an equivalent result. |
| Does attention help? | **No.** Removing attention raised AUROC by 0.015 (p = 0.02) and made explanations more stable. |
| Does a different circuit size help? | **No.** Circuit depths 1 to 5 and twin widths 1 to 16 all scored AUROC 0.923 to 0.927. None beat logistic regression. |
| Are the explanations trustworthy? | **Partly.** Integrated gradients were faithful (removing the top 3 features cost about 4x more AUROC than removing 3 random ones), and the hybrid and twin relied on the same features. They have not yet been reviewed by clinicians. |
| What did the audit find in the data? | A **cholesterol recording shortcut** (cholesterol = 0 for 172 patients, 88.4% with disease) and **lower sensitivity for women** (0.71 to 0.79 against 0.89 to 0.92 for men) in every model, including the classical ones. |

Naive statistics over the 30 cross-validation runs produced several false "significant" effects,
for example a hybrid advantage with p = 0.0006 that became p = 0.43 under the corrected resampled t-test.
All verdicts in the thesis use the corrected test and equivalence testing (TOST, margin ±0.02 AUROC).

## Model

```
clinical features ──► preprocessing ──► feature attention ──► group projection ──► middle block ──► linear head ──► P(disease)
(fitted on the training fold only)       (softmax weights)    (5 clinical groups,    │
                                                               1 qubit per group)     ├─ hybrid:        5-qubit data re-uploading circuit, L = 3, 45 parameters
                                                                                      ├─ hybrid_noent:  same circuit without CNOT gates
                                                                                      └─ twin:          tanh MLP 5 → 2 → 10, 42 parameters
```

Only the middle block differs between variants, so any difference in results is caused by it.
Logistic regression and a 300-tree random forest are trained on the same folds as baselines.
The circuit is simulated with PennyLane inside PyTorch.

Clinical groups for the main dataset: demographics, symptoms, metabolic and blood pressure,
resting ECG, and the exercise test.

## Evaluation protocol

- 5×2 repeated stratified cross-validation (shuffle seed 42), 3 seeds per neural model.
- All preprocessing (missing flags, imputation, scaling, one-hot encoding) fitted on the training fold only.
- Metrics: AUROC, AUPRC, accuracy, sensitivity, specificity, Brier score and expected calibration error.
- Statistics: seeds averaged within each fold, corrected resampled t-test (Nadeau and Bengio),
  and TOST equivalence with a ±0.02 AUROC margin. Verdicts are also reported at margins of 0.01 and 0.03.
- Explanation audit: integrated gradients, deletion-based faithfulness, seed stability (Kendall's τ),
  and switching each qubit off.

## Repository layout

```
src/
  gqa_any_data_v2.py   GQA-Net, the classical twin, baselines, training, evaluation and explanation audit
  stats_addon.py       corrected resampled t-test, TOST equivalence and subgroup statistics
  capacity_sweep.py    E6: circuit depth and twin width sweep
  bench_common.py      shared data loading and folds for the supplementary analyses
  s1_protocols.py      S1: effect of the evaluation protocol on reported accuracy
  s2_duplicates.py     S2: effect of duplicate records in the 1,025-record file
  s3_baselines.py      S3: stronger classical baselines
  s4_mitigations.py    S4: threshold for women and training on measured cholesterol
scripts/
  run_experiments.bat  E1–E7 and statistics (Windows)
  run_supplementary.bat S1–S4 (Windows)
  run_experiments.sh   everything (Linux or macOS)
figures/
  make_equivalence_forest.py   equivalence forest plot from the saved results
results/               summary outputs of every thesis experiment (see results/README.md)
data/                  where to put the datasets (see data/README.md)
```

## Experiments

| ID | What changes | Question |
|---|---|---|
| E1 | Main study, with a learning curve at 10–100% of the training data | Basic result. Does quantum help with less data? |
| E2 | Attention off | Does attention help? |
| E3 | Cholesterol and its missing flag removed | Does the result depend on the cholesterol shortcut? |
| E4 | Heart Failure Clinical Records, 299 patients | Does quantum help on small, imbalanced data? |
| E5 | 1% depolarising noise on every qubit | Would hardware-like noise change the conclusion? |
| E6 | Circuit depth 1–5, twin width 1–16 | Was the size match unfair? |
| E7 | Z-Alizadeh Sani, 303 patients, 54 features, 4 qubits | Does the result hold for another population? |
| S1–S4 | Classical models only | Evaluation protocol, duplicates, stronger baselines, data-problem fixes |

## How to reproduce

1. Install Python 3.10 or newer and the requirements:
   ```
   pip install -r requirements.txt
   ```
2. Download the datasets into `data/` as described in [`data/README.md`](data/README.md).
3. From the repository root, run all experiments:
   ```
   scripts\run_experiments.bat        (Windows)
   bash scripts/run_experiments.sh    (Linux or macOS)
   ```
   or a single one, for example the main study:
   ```
   python src/gqa_any_data_v2.py --data data/heart.csv --preset heart_fedesoriano --out runs/E1_main
   python src/stats_addon.py --out runs/E1_main
   ```
   Add `--fast` for a quick check that everything runs.
4. Each run writes a folder under `runs/` with `performance.csv`, `stats_summary.md`, `xai_findings.md`,
   figures and a PDF report.

**Run time.** The circuit is simulated on the CPU, and a GPU does not help. On a laptop CPU
(Intel Core i7-8550U), E1 took about 2 hours and used 0.024 kWh. E6 takes about 3 hours.
The classical analyses S1–S4 take a few minutes.

**Reproducibility.** Folds use shuffle seed 42, and model initialisation and training are seeded.
Small differences in the last decimal places can still occur across library versions and machines.

## Datasets

| Dataset | Patients | Features | Licence |
|---|---|---|---|
| [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle, fedesoriano) | 918 | 11 | Open Database License |
| [Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) (UCI 519) | 299 | 11 | CC BY 4.0 |
| [Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani) (UCI 412) | 303 | 54 | CC BY 4.0 |

The datasets are not included in this repository. They are public and anonymised by their providers.

## Intended use

This is research code for the thesis. It is not a medical device and must not be used for
diagnosis or treatment decisions.

## Authors

- Lubaba Hasan
- Ekra Chowdhury Risha
- Mehrin Rahman

Supervisor: Professor Dr. Shah Murtaza Rashid Al Masud.
Co-supervisor: Durjoy Mistry, Assistant Professor.
Department of Computer Science and Engineering, University of Asia Pacific, Dhaka, Bangladesh.

## Citation

If you refer to this work, please cite the thesis (see [`CITATION.cff`](CITATION.cff)):

> L. Hasan, E. C. Risha and M. Rahman, "A Controlled Evaluation of Hybrid Quantum-Classical Learning
> for Heart Disease Detection," B.Sc. thesis, Department of Computer Science and Engineering,
> University of Asia Pacific, Dhaka, Bangladesh, 2026.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The datasets keep their own licences.
