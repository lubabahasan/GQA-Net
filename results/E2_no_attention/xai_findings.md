# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

There is no evidence that the quantum block changes accuracy: hybrid AUROC 0.924 vs classical twin 0.926 (mean paired difference -0.0011, p = 0.428, 30 paired runs).

Removing the entangling gates made no measurable difference (difference +0.0025, p = 0.730), so entanglement is not what drives performance.

Logistic regression (AUROC 0.929) beat Hybrid (quantum) in 8/10 folds (p = 0.037), Hybrid, no entanglement in 7/10 folds (p = 0.064), Classical twin in 8/10 folds (p = 0.020). On this dataset a simple classical model is at least as accurate as every neural variant.

## 2. What is causing these results?

Small share of the model: the quantum block holds 45 of 161 trainable parameters (28.0%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 11 features with mean Spearman 0.84, and 3 of 11 features differ significantly in importance after Bonferroni correction (ChestPainType, ExerciseAngina, ST_Slope). The two models weight the features noticeably differently.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.008 (SD) for the hybrid vs 0.006 for the twin; the worst single run was 0.892 vs 0.896. The quantum model is less stable to train.

Calibration: mean calibration error is 0.063-0.067 for the neural variants vs 0.057 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): ST_Slope 28%, ChestPainType 17%, ExerciseAngina 11%, Cholesterol 10%, Oldpeak 9%, Sex 8%. Least influential: RestingBP (2.5%).

By feature group (qubit), the largest share goes to Exercise test: Exercise test 49%, Metabolic BP 19%, Symptoms 17%, Demographics 11%, Resting ECG 3%.

Direction of effect in the hybrid (from signed per-row attributions): ST_Slope = Flat raises predicted risk (+1.336), ST_Slope = Up lowers it (-1.876); ChestPainType = ASY raises predicted risk (+0.659), ChestPainType = NAP lowers it (-0.886); ExerciseAngina = Y raises predicted risk (+0.697), ExerciseAngina = N lowers it (-0.573); Cholesterol has no consistent direction (rank corr. +0.15); higher Oldpeak raises predicted risk (rank corr. +0.88); Sex = M raises predicted risk (+0.292), Sex = F lowers it (-1.100).

Of these, 5 have an expected direction (from the preset or --expected); all match it.

Missing-value check, Cholesterol: 172 rows have it recorded as 0. Positive rate is 88% when recorded as 0 vs 48% otherwise, and 90% of Cholesterol's attribution comes from the 'recorded as 0' indicator. The models are partly using HOW the data was recorded (e.g. which site or protocol), not the measurement itself: report this as a data artefact and re-run with --drop "Cholesterol" as a sensitivity check.

Missing-value check, RestingBP: 1 rows have it recorded as 0. Positive rate is 100% when recorded as 0 vs 55% otherwise, and 1% of RestingBP's attribution comes from the 'recorded as 0' indicator. Most of its importance comes from the measured values.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.077 (Hybrid (quantum)), 0.122 (Hybrid, no entanglement), 0.096 (Classical twin) vs about 0.025 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.65 (strong), Hybrid, no entanglement 0.59 (moderate), Classical twin 0.76 (strong). Top features are usually consistent; lower-ranked features shuffle between training runs.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (5 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.67 / 100%, Hybrid, no entanglement 0.69 / 97%, Classical twin 0.67 / 100%.

The quantum model's group importances are at least as consistent as the twin's, so the qubit-per-group design gives a readable structure.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 110 vs 906 patients. Most distinctive: ST_Slope = Up more common (65% vs 9%); ExerciseAngina = Y less common (17% vs 68%); ST_Slope = Flat less common (30% vs 80%).

Hybrid, false alarms (false positives vs true negatives): 148 vs 672 patients. Most distinctive: ST_Slope = Up less common (23% vs 89%); ST_Slope = Flat more common (70% vs 8%); ExerciseAngina = Y more common (51% vs 5%).

Error overlap (Jaccard) between the hybrid and the twin is 0.70; the same model retrained with another seed overlaps with itself by 0.70. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 918-patient dataset the quantum block neither helps nor hurts accuracy compared with a parameter-matched classical twin, and entanglement is not needed. All models base their predictions mainly on ST_Slope, ChestPainType, ExerciseAngina, Cholesterol. Their directions of effect match the expected associations. Report this as a careful negative result: the value of the study is the controlled comparison and the validated explanations, not a quantum accuracy gain.

