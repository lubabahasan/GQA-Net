# What the results mean (automated explanation)

## 1. Does the quantum part improve prediction?

The hybrid is significantly worse: hybrid AUROC 0.834 vs classical twin 0.866 (mean paired difference -0.0315, p = 0.028, 30 paired runs).

Removing the entangling gates made no measurable difference (difference +0.0034, p = 0.529), so entanglement is not what drives performance.

Random forest (AUROC 0.926) beat Hybrid (quantum) in 10/10 folds (p = 0.002), Hybrid, no entanglement in 10/10 folds (p = 0.002), Classical twin in 10/10 folds (p = 0.002). On this dataset a simple classical model is at least as accurate as every neural variant.

The classes are imbalanced (minority share 29%), so the decision threshold is the training prevalence and balanced accuracy matters more than accuracy: Hybrid (quantum) 0.734 (sensitivity 0.81, specificity 0.66), Hybrid, no entanglement 0.768 (sensitivity 0.81, specificity 0.73), Classical twin 0.783 (sensitivity 0.86, specificity 0.71), Logistic regression 0.848 (sensitivity 0.85, specificity 0.84), Random forest 0.849 (sensitivity 0.78, specificity 0.91).

## 2. What is causing these results?

Small share of the model: the quantum block holds 36 of 2223 trainable parameters (1.6%). Attention, group projection and head do most of the learning, and they are identical in the hybrid and the twin.

Decision rule: the hybrid and the twin rank the 54 features with mean Spearman 0.73, and 11 of 54 features differ significantly in importance after Bonferroni correction (Age, Weight, EX-Smoker, CRF, CVA, CHF, Edema, Lung rales ...). The quantum block learns essentially the same function as a 34-parameter classical layer.

Little room for extra expressivity: logistic regression, a linear model, scores at least as high as every neural variant. The outcome seems to depend on the features in a largely additive way, so a more expressive (quantum or non-linear) block has little to add.

Training stability: across random seeds on the same fold, AUROC varies by 0.053 (SD) for the hybrid vs 0.041 for the twin; the worst single run was 0.673 vs 0.654. The quantum model is less stable to train.

Calibration: mean calibration error is 0.119-0.154 for the neural variants vs 0.101 for the best classical reference, so the neural models' probabilities are less reliable as risk estimates.

## 3. Which features drive the predictions?

Most influential features (share of total attribution, all neural variants): Typical Chest Pain 8%, Age 6%, Region RWMA 5%, Atypical 4%, HTN 4%, EF-TTE 3%. Least influential: LowTH Ang (0.1%).

By feature group (qubit), the largest share goes to Lab echo: Lab echo 41%, Demographic 27%, Symptom exam 25%, ECG 6%.

Direction of effect in the hybrid (from signed per-row attributions): Typical Chest Pain = 1 raises predicted risk (+0.222), Typical Chest Pain = 0 lowers it (-0.700); higher Age raises predicted risk (rank corr. +0.60); higher Region RWMA raises predicted risk (rank corr. +0.48); Atypical = N raises predicted risk (+0.036), Atypical = Y lowers it (-0.727); HTN = 1 raises predicted risk (+0.131), HTN = 0 lowers it (-0.362); higher EF-TTE lowers predicted risk (rank corr. -0.51).

Of these, 5 have an expected direction (from the preset or --expected); all match it.

## 4. Can the explanations be trusted?

Faithfulness: removing each row's top-3 features cuts AUROC by 0.069 (Hybrid (quantum)), 0.052 (Hybrid, no entanglement), 0.033 (Classical twin) vs about 0.008 for 3 random features, so the attributions point at features the models genuinely use.

Stability across seeds (Kendall tau): Hybrid (quantum) 0.53 (moderate), Hybrid, no entanglement 0.52 (moderate), Classical twin 0.58 (moderate). Top features are usually consistent; lower-ranked features shuffle between training runs.

Attention as an explanation: attention weights agree weakly with the model's actual reliance in the Hybrid (quantum) (Spearman -0.11), weakly with the model's actual reliance in the Hybrid, no entanglement (Spearman 0.05), moderately with the model's actual reliance in the Classical twin (Spearman 0.49). Attention alone should not be presented as the explanation; use integrated gradients or SHAP, with attention as a secondary view.

## 5. Is the qubit-per-group structure readable?

Agreement between integrated gradients and switching each qubit off (4 groups; Kendall tau, share of runs naming the same top group): Hybrid (quantum) 0.20 / 37%, Hybrid, no entanglement -0.01 / 17%, Classical twin 0.16 / 17%.

The quantum model's group importances are at least as consistent as the twin's, so the qubit-per-group design gives a readable structure.

## 6. Where do the models fail?

Hybrid, missed positives (false negatives vs true positives): 81 vs 351 patients. Most distinctive: Atypical = Y more common (47% vs 12%); Typical Chest Pain = 1 less common (42% vs 78%); FBS lower (mean 107.8 vs 130.2).

Hybrid, false alarms (false positives vs true negatives): 53 vs 121 patients. Most distinctive: Age higher (mean 57.8 vs 51.0); Atypical = Y less common (45% vs 68%); Function Class = 0 less common (62% vs 82%).

Error overlap (Jaccard) between the hybrid and the twin is 0.29; the same model retrained with another seed overlaps with itself by 0.33. The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both models fail on the same kinds of rows and the quantum layer does not change which cases are hard.

## Bottom line

On this 303-patient dataset the quantum block significantly reduces accuracy compared with a parameter-matched classical twin, and entanglement is not needed. A plain random forest is significantly more accurate than every neural variant. All models base their predictions mainly on Typical Chest Pain, Age, Region RWMA, Atypical. Their directions of effect match the expected associations. Check that the difference holds on a second dataset before claiming it.

