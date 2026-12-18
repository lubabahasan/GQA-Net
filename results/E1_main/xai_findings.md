# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

There is no evidence that the quantum block changes accuracy: hybrid AUROC 0.909 vs classical twin 0.913 (mean paired difference -0.0037, p = 0.289, 30 paired runs).

Removing the entangling gates made no measurable difference (difference +0.0050, p = 0.202), so entanglement is not what drives performance.

Logistic regression (AUROC 0.929) beat Hybrid (quantum) in 10/10 folds (p = 0.002), Hybrid, no entanglement in 10/10 folds (p = 0.002), Classical twin in 9/10 folds (p = 0.004). On this dataset a simple classical model is at least as accurate as every neural variant.

## 1b. Does the hybrid do better with less data?

Training on 10% of each training fold (about 74 patients): hybrid AUROC 0.846; difference vs classical twin +0.009 (p = 0.839), vs logistic regression -0.064 (p = 0.002).

Training on 25% of each training fold (about 184 patients): hybrid AUROC 0.886; difference vs classical twin -0.001 (p = 0.371), vs logistic regression -0.033 (p = 0.002).

Training on 50% of each training fold (about 367 patients): hybrid AUROC 0.906; difference vs classical twin -0.003 (p = 0.271), vs logistic regression -0.022 (p = 0.002).

Training on 100% of each training fold (about 734 patients): hybrid AUROC 0.909; difference vs classical twin -0.004 (p = 0.289), vs logistic regression -0.020 (p = 0.002).

At no training-set size is the hybrid significantly better than the twin or logistic regression, so there is no small-data advantage on this dataset.

## 2. What is causing these results?

Small share of the model: the quantum block holds 45 of 684 trainable parameters (6.6%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 11 features with mean Spearman 0.63, and 1 of 11 features differ significantly in importance after Bonferroni correction (FastingBS). The quantum block learns essentially the same function as a 42-parameter classical layer.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.014 (SD) for the hybrid vs 0.010 for the twin; the worst single run was 0.841 vs 0.873. The quantum model is less stable to train.

Calibration: mean calibration error is 0.081-0.084 for the neural variants vs 0.057 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): ST_Slope 22%, ChestPainType 19%, Oldpeak 9%, Cholesterol 9%, ExerciseAngina 9%, Sex 7%. Least influential: Age (4.2%).

By feature group (qubit), the largest share goes to Exercise test: Exercise test 46%, Metabolic BP 19%, Symptoms 19%, Demographics 11%, Resting ECG 5%.

Direction of effect in the hybrid (from signed per-row attributions): ST_Slope = Flat raises predicted risk (+0.862), ST_Slope = Up lowers it (-1.849); ChestPainType = ASY raises predicted risk (+1.011), ChestPainType = ATA lowers it (-1.273); higher Oldpeak raises predicted risk (rank corr. +0.69); higher Cholesterol raises predicted risk (rank corr. +0.36); ExerciseAngina = Y raises predicted risk (+0.588), ExerciseAngina = N lowers it (-0.464); Sex = M raises predicted risk (+0.226), Sex = F lowers it (-1.255).

Of these, 6 have an expected direction (from the preset or --expected); all match it.

Missing-value check, Cholesterol: 172 rows have it recorded as 0. Positive rate is 88% when recorded as 0 vs 48% otherwise, and 70% of Cholesterol's attribution comes from the 'recorded as 0' indicator. The models are partly using HOW the data was recorded (e.g. which site or protocol), not the measurement itself: report this as a data artefact and re-run with --drop "Cholesterol" as a sensitivity check.

Missing-value check, RestingBP: 1 rows have it recorded as 0. Positive rate is 100% when recorded as 0 vs 55% otherwise, and 0% of RestingBP's attribution comes from the 'recorded as 0' indicator. Most of its importance comes from the measured values.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.134 (Hybrid (quantum)), 0.124 (Hybrid, no entanglement), 0.103 (Classical twin) vs about 0.029 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.49 (moderate), Hybrid, no entanglement 0.47 (moderate), Classical twin 0.50 (moderate). Top features are usually consistent; lower-ranked features shuffle between training runs.

Attention as an explanation: attention weights agree moderately with the model's actual reliance in the Hybrid (quantum) (Spearman 0.38), moderately with the model's actual reliance in the Hybrid, no entanglement (Spearman 0.41), moderately with the model's actual reliance in the Classical twin (Spearman 0.52). Attention alone should not be presented as the explanation; use integrated gradients or SHAP, with attention as a secondary view.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (5 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.36 / 67%, Hybrid, no entanglement 0.18 / 33%, Classical twin 0.43 / 77%.

Mapping one qubit to each feature group did not make the quantum model easier to read: its group importances are less consistent than the twin's.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 154 vs 862 patients. Most distinctive: ExerciseAngina = Y less common (26% vs 69%); MaxHR higher (mean 145.9 vs 124.4); ST_Slope = Up more common (46% vs 10%).

Hybrid, false alarms (false positives vs true negatives): 141 vs 679 patients. Most distinctive: ST_Slope = Up less common (26% vs 88%); ST_Slope = Flat more common (63% vs 10%); Oldpeak higher (mean 1.1 vs 0.3).

Error overlap (Jaccard) between the hybrid and the twin is 0.54; the same model retrained with another seed overlaps with itself by 0.50. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 918-patient dataset the quantum block neither helps nor hurts accuracy compared with a parameter-matched classical twin, and entanglement is not needed. A plain logistic regression is significantly more accurate than every neural variant. All models base their predictions mainly on ST_Slope, ChestPainType, Oldpeak, Cholesterol. Their directions of effect match the expected associations. Report this as a careful negative result: the value of the study is the controlled comparison and the validated explanations, not a quantum accuracy gain.

