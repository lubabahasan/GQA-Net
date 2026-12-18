# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

There is no evidence that the quantum block changes accuracy: hybrid AUROC 0.902 vs classical twin 0.908 (mean paired difference -0.0054, p = 0.421, 15 paired runs).

Removing the entangling gates made no measurable difference (difference -0.0062, p = 0.330), so entanglement is not what drives performance.

Logistic regression (AUROC 0.928) beat Hybrid (quantum) in 5/5 folds (p = 0.062), Hybrid, no entanglement in 5/5 folds (p = 0.062), Classical twin in 5/5 folds (p = 0.062). On this dataset a simple classical model is at least as accurate as every neural variant.

## 2. What is causing these results?

Small share of the model: the quantum block holds 45 of 684 trainable parameters (6.6%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 11 features with mean Spearman 0.62, and 0 of 11 features differ significantly in importance after Bonferroni correction. The quantum block learns essentially the same function as a 42-parameter classical layer.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.018 (SD) for the hybrid vs 0.012 for the twin; the worst single run was 0.844 vs 0.873. The quantum model is less stable to train.

Calibration: mean calibration error is 0.078-0.098 for the neural variants vs 0.059 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): ST_Slope 22%, ChestPainType 18%, Cholesterol 9%, ExerciseAngina 9%, Oldpeak 9%, Sex 7%. Least influential: RestingBP (4.3%).

By feature group (qubit), the largest share goes to Exercise test: Exercise test 46%, Metabolic BP 20%, Symptoms 18%, Demographics 11%, Resting ECG 5%.

Direction of effect in the hybrid (from signed per-row attributions): ST_Slope = Flat raises predicted risk (+0.716), ST_Slope = Up lowers it (-1.968); ChestPainType = ASY raises predicted risk (+0.874), ChestPainType = ATA lowers it (-1.376); Cholesterol has no consistent direction (rank corr. +0.27); ExerciseAngina = Y raises predicted risk (+0.500), ExerciseAngina = N lowers it (-0.466); higher Oldpeak raises predicted risk (rank corr. +0.71); Sex = M raises predicted risk (+0.124), Sex = F lowers it (-1.231).

Of these, 5 have an expected direction (from the preset or --expected); all match it.

Missing-value check, Cholesterol: 172 rows have it recorded as 0. Positive rate is 88% when recorded as 0 vs 48% otherwise, and 72% of Cholesterol's attribution comes from the 'recorded as 0' indicator. The models are partly using HOW the data was recorded (e.g. which site or protocol), not the measurement itself: report this as a data artefact and re-run with --drop "Cholesterol" as a sensitivity check.

Missing-value check, RestingBP: 1 rows have it recorded as 0. Positive rate is 100% when recorded as 0 vs 55% otherwise, and 0% of RestingBP's attribution comes from the 'recorded as 0' indicator. Most of its importance comes from the measured values.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.153 (Hybrid (quantum)), 0.103 (Hybrid, no entanglement), 0.092 (Classical twin) vs about 0.029 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.51 (moderate), Hybrid, no entanglement 0.53 (moderate), Classical twin 0.50 (moderate). Top features are usually consistent; lower-ranked features shuffle between training runs.

Attention as an explanation: attention weights agree weakly with the model's actual reliance in the Hybrid (quantum) (Spearman 0.25), moderately with the model's actual reliance in the Hybrid, no entanglement (Spearman 0.33), moderately with the model's actual reliance in the Classical twin (Spearman 0.52). Attention alone should not be presented as the explanation; use integrated gradients or SHAP, with attention as a secondary view.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (5 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.11 / 33%, Hybrid, no entanglement 0.26 / 47%, Classical twin 0.40 / 67%.

Mapping one qubit to each feature group did not make the quantum model easier to read: its group importances are less consistent than the twin's.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 71 vs 437 patients. Most distinctive: ST_Slope = Up more common (51% vs 10%); ExerciseAngina = Y less common (24% vs 68%); MaxHR higher (mean 146.9 vs 124.5).

Hybrid, false alarms (false positives vs true negatives): 73 vs 337 patients. Most distinctive: ST_Slope = Up less common (21% vs 90%); ST_Slope = Flat more common (70% vs 8%); Oldpeak higher (mean 1.1 vs 0.3).

Error overlap (Jaccard) between the hybrid and the twin is 0.54; the same model retrained with another seed overlaps with itself by 0.50. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 918-patient dataset the quantum block neither helps nor hurts accuracy compared with a parameter-matched classical twin, and entanglement is not needed. All models base their predictions mainly on ST_Slope, ChestPainType, Cholesterol, ExerciseAngina. Their directions of effect match the expected associations. Report this as a careful negative result: the value of the study is the controlled comparison and the validated explanations, not a quantum accuracy gain.

