# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

The hybrid is significantly worse: hybrid AUROC 0.906 vs classical twin 0.914 (mean paired difference -0.0071, p = 0.030, 30 paired runs).

Removing the entangling gates made no measurable difference (difference -0.0065, p = 0.067), so entanglement is not what drives performance.

Logistic regression (AUROC 0.923) beat Hybrid (quantum) in 10/10 folds (p = 0.002), Hybrid, no entanglement in 9/10 folds (p = 0.014), Classical twin in 7/10 folds (p = 0.049). On this dataset a simple classical model is at least as accurate as every neural variant.

## 2. What is causing these results?

Small share of the model: the quantum block holds 45 of 625 trainable parameters (7.2%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 10 features with mean Spearman 0.79, and 0 of 10 features differ significantly in importance after Bonferroni correction. The quantum block learns essentially the same function as a 42-parameter classical layer.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.010 (SD) for the hybrid vs 0.010 for the twin; the worst single run was 0.860 vs 0.859. Stability is similar.

Calibration: mean calibration error is 0.076-0.090 for the neural variants vs 0.055 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): ST_Slope 26%, ChestPainType 20%, ExerciseAngina 10%, Oldpeak 10%, Sex 8%, FastingBS 7%. Least influential: Age (3.3%).

By feature group (qubit), the largest share goes to Exercise test: Exercise test 53%, Symptoms 20%, Metabolic BP 11%, Demographics 11%, Resting ECG 5%.

Direction of effect in the hybrid (from signed per-row attributions): ST_Slope = Flat raises predicted risk (+0.951), ST_Slope = Up lowers it (-1.398); ChestPainType = ASY raises predicted risk (+0.578), ChestPainType = ATA lowers it (-1.022); ExerciseAngina = Y raises predicted risk (+0.533), ExerciseAngina = N lowers it (-0.367); higher Oldpeak raises predicted risk (rank corr. +0.73); Sex = M raises predicted risk (+0.211), Sex = F lowers it (-0.830); FastingBS = 1 raises predicted risk (+0.624), FastingBS = 0 lowers it (-0.226).

Of these, 6 have an expected direction (from the preset or --expected); all match it.

Missing-value check, RestingBP: 1 rows have it recorded as 0. Positive rate is 100% when recorded as 0 vs 55% otherwise, and 1% of RestingBP's attribution comes from the 'recorded as 0' indicator. Most of its importance comes from the measured values.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.135 (Hybrid (quantum)), 0.160 (Hybrid, no entanglement), 0.123 (Classical twin) vs about 0.032 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.58 (moderate), Hybrid, no entanglement 0.54 (moderate), Classical twin 0.59 (moderate). Top features are usually consistent; lower-ranked features shuffle between training runs.

Attention as an explanation: attention weights agree moderately with the model's actual reliance in the Hybrid (quantum) (Spearman 0.37), moderately with the model's actual reliance in the Hybrid, no entanglement (Spearman 0.43), moderately with the model's actual reliance in the Classical twin (Spearman 0.53). Attention alone should not be presented as the explanation; use integrated gradients or SHAP, with attention as a secondary view.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (5 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.51 / 73%, Hybrid, no entanglement 0.35 / 50%, Classical twin 0.42 / 77%.

The quantum model's group importances are at least as consistent as the twin's, so the qubit-per-group design gives a readable structure.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 121 vs 895 patients. Most distinctive: ST_Slope = Up more common (65% vs 9%); ST_Slope = Flat less common (28% vs 81%); ExerciseAngina = Y less common (21% vs 68%).

Hybrid, false alarms (false positives vs true negatives): 166 vs 654 patients. Most distinctive: ST_Slope = Up less common (28% vs 90%); ST_Slope = Flat more common (61% vs 9%); Oldpeak higher (mean 1.1 vs 0.2).

Error overlap (Jaccard) between the hybrid and the twin is 0.60; the same model retrained with another seed overlaps with itself by 0.57. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 918-patient dataset the quantum block significantly reduces accuracy compared with a parameter-matched classical twin, and entanglement is not needed. A plain logistic regression is significantly more accurate than every neural variant. All models base their predictions mainly on ST_Slope, ChestPainType, ExerciseAngina, Oldpeak. Their directions of effect match the expected associations. Check that the difference holds on a second dataset before claiming it.

