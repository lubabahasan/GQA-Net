# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

There is no evidence that the quantum block changes accuracy: hybrid AUROC 0.734 vs classical twin 0.720 (mean paired difference +0.0143, p = 0.382, 30 paired runs).

Entanglement had a measurable effect (difference +0.0310, p = 0.029).

Random forest (AUROC 0.791) beat Hybrid (quantum) in 10/10 folds (p = 0.002), Hybrid, no entanglement in 9/10 folds (p = 0.004), Classical twin in 9/10 folds (p = 0.004). On this dataset a simple classical model is at least as accurate as every neural variant.

The classes are imbalanced (minority share 32%), so the decision threshold is the training prevalence and balanced accuracy matters more than accuracy: Hybrid (quantum) 0.663 (sensitivity 0.65, specificity 0.67), Hybrid, no entanglement 0.660 (sensitivity 0.57, specificity 0.75), Classical twin 0.656 (sensitivity 0.60, specificity 0.72), Logistic regression 0.688 (sensitivity 0.68, specificity 0.70), Random forest 0.738 (sensitivity 0.76, specificity 0.72).

## 1b. Does the hybrid do better with less data?

Training on 25% of each training fold (about 59 patients): hybrid AUROC 0.671; difference vs classical twin +0.066 (p < 0.001), vs logistic regression -0.030 (p = 0.322).

Training on 50% of each training fold (about 119 patients): hybrid AUROC 0.674; difference vs classical twin +0.024 (p = 0.530), vs logistic regression -0.061 (p = 0.037).

Training on 100% of each training fold (about 239 patients): hybrid AUROC 0.734; difference vs classical twin +0.014 (p = 0.382), vs logistic regression -0.033 (p = 0.010).

The hybrid is significantly better than the classical twin at 25% of the data. Confirm with more repeats before reporting it as a small-data advantage.

## 2. What is causing these results?

Small share of the model: the quantum block holds 45 of 495 trainable parameters (9.1%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 11 features with mean Spearman 0.48, and 0 of 11 features differ significantly in importance after Bonferroni correction. The two models weight the features noticeably differently.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.044 (SD) for the hybrid vs 0.051 for the twin; the worst single run was 0.607 vs 0.549. Stability is similar.

Calibration: mean calibration error is 0.136-0.157 for the neural variants vs 0.117 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): ejection_fraction 23%, age 18%, serum_creatinine 15%, serum_sodium 8%, sex 7%, platelets 6%. Least influential: smoking (4.2%).

By feature group (qubit), the largest share goes to Demographics: Demographics 29%, Cardiac function 28%, Renal electrolytes 23%, Comorbidities 15%, Blood 6%.

Direction of effect in the hybrid (from signed per-row attributions): higher ejection_fraction lowers predicted risk (rank corr. -0.65); higher age raises predicted risk (rank corr. +0.58); higher serum_creatinine raises predicted risk (rank corr. +0.59); higher serum_sodium lowers predicted risk (rank corr. -0.40); sex = 0 raises predicted risk (+0.285), sex = 1 lowers it (-0.101); platelets has no consistent direction (rank corr. +0.12).

Of these, 4 have an expected direction (from the preset or --expected); all match it.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.173 (Hybrid (quantum)), 0.130 (Hybrid, no entanglement), 0.153 (Classical twin) vs about 0.031 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.33 (moderate), Hybrid, no entanglement 0.29 (weak), Classical twin 0.38 (moderate). Top features are usually consistent; lower-ranked features shuffle between training runs.

Attention as an explanation: attention weights agree moderately with the model's actual reliance in the Hybrid (quantum) (Spearman 0.40), moderately with the model's actual reliance in the Hybrid, no entanglement (Spearman 0.50), strongly with the model's actual reliance in the Classical twin (Spearman 0.64). Attention alone should not be presented as the explanation; use integrated gradients or SHAP, with attention as a secondary view.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (5 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.43 / 47%, Hybrid, no entanglement 0.39 / 50%, Classical twin 0.42 / 50%.

The quantum model's group importances are at least as consistent as the twin's, so the qubit-per-group design gives a readable structure.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 62 vs 130 patients. Most distinctive: ejection_fraction higher (mean 40.0 vs 30.4); serum_creatinine lower (mean 1.3 vs 2.1); serum_sodium higher (mean 136.9 vs 134.6).

Hybrid, false alarms (false positives vs true negatives): 105 vs 301 patients. Most distinctive: ejection_fraction lower (mean 34.6 vs 42.3); serum_creatinine higher (mean 1.6 vs 1.1); age higher (mean 63.0 vs 57.3).

Error overlap (Jaccard) between the hybrid and the twin is 0.41; the same model retrained with another seed overlaps with itself by 0.42. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 299-patient dataset the quantum block neither helps nor hurts accuracy compared with a parameter-matched classical twin, and entanglement has a measurable effect. A plain random forest is significantly more accurate than every neural variant. With reduced training data the hybrid shows a significant advantage (section 1b) - the most promising result to follow up. All models base their predictions mainly on ejection_fraction, age, serum_creatinine, serum_sodium. Their directions of effect match the expected associations. Check that the difference holds on a second dataset before claiming it.

