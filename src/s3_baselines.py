"""
S3 - Stronger classical baselines on the thesis folds.

Adds gradient boosting, XGBoost (if installed), an RBF support vector machine, a small multilayer
perceptron and k-nearest neighbours to logistic regression and random forest, all on the identical
5-fold x 2 splits and preprocessing of the thesis. Default settings, no tuning (as for the thesis models).

If you pass --e1 run_E1_main (and optionally --e2 run_E2_no_attention), the hybrid and twin from
those runs are added to the table, seed-averaged per fold, so every model is compared on the same
10 folds with the corrected resampled t-test against logistic regression.

Classical models only: 1-3 minutes.

    python s3_baselines.py --data heart.csv --preset heart_fedesoriano --e1 run_E1_main --e2 run_E2_no_attention --out test3_baselines
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import bench_common as B


def models(fold):
    m = {"Logistic regression": LogisticRegression(max_iter=5000),
         "Random forest": RandomForestClassifier(n_estimators=300, random_state=fold),
         "Gradient boosting (HistGB)": HistGradientBoostingClassifier(random_state=fold),
         "SVM (RBF)": SVC(probability=True, random_state=fold),
         "MLP (32-16)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, early_stopping=True,
                                      random_state=fold),
         "k-nearest neighbours (k=15)": KNeighborsClassifier(n_neighbors=15)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                                     eval_metric="logloss", random_state=fold, n_jobs=1)
    except ImportError:
        pass
    return m


def neural_from_run(path, tag):
    perf = pd.read_csv(os.path.join(path, "performance.csv"))
    perf = perf[perf.variant.isin(["hybrid", "twin", "hybrid_noent"])]
    out = perf.groupby(["variant", "fold"]).agg(auroc=("auroc", "mean"), acc=("acc", "mean"),
                                                brier=("brier", "mean")).reset_index()
    names = {"hybrid": f"GQA-Net hybrid ({tag})", "twin": f"Classical twin ({tag})",
             "hybrid_noent": f"Hybrid, no entanglement ({tag})"}
    out["model"] = out.variant.map(names)
    return out[["model", "fold", "auroc", "acc", "brier"]]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--e1", help="folder of the E1 run (adds hybrid and twin with attention)")
    ap.add_argument("--e2", help="folder of the E2 run (adds hybrid and twin without attention)")
    ap.add_argument("--out", default="test3_baselines")
    mine, rest = ap.parse_known_args()
    df, y, gargs, info = B.load(rest)
    rows = []
    for f, (tr, te) in enumerate(B.thesis_folds(df, y)):
        Xtr, Xte, _ = B.encode(df, tr, te)
        for name, clf in models(f).items():
            ts = time.time()
            p = clf.fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            rows.append({"model": name, "fold": f, "auroc": roc_auc_score(y[te], p),
                         "acc": accuracy_score(y[te], (p >= 0.5).astype(int)),
                         "brier": brier_score_loss(y[te], p), "train_s": time.time() - ts})
        print(f"[fold {f + 1}/10] done")
    res = pd.DataFrame(rows)
    for path, tag in [(mine.e1, "E1, attention on"), (mine.e2, "E2, attention off")]:
        if path:
            res = pd.concat([res, neural_from_run(path, tag)], ignore_index=True)
    os.makedirs(mine.out, exist_ok=True)
    res.to_csv(f"{mine.out}/baseline_folds.csv", index=False)

    ratio = 0.25
    lr = res[res.model == "Logistic regression"].set_index("fold").auroc
    tab = res.groupby("model").agg(auroc=("auroc", "mean"), sd=("auroc", "std"), acc=("acc", "mean"),
                                   brier=("brier", "mean")).sort_values("auroc", ascending=False)
    lines = ["# Test 3: stronger classical baselines (same 10 folds as the thesis)", "",
             "Default settings, no tuning. Differences are model minus logistic regression, corrected "
             "resampled t-test over the 10 folds.", "",
             "| Model | AUROC (SD) | Accuracy | Brier | vs LR: diff [95% CI], p |", "|---|---|---|---|---|"]
    for m, r in tab.iterrows():
        if m == "Logistic regression":
            cmp = "reference"
        else:
            v = res[res.model == m].set_index("fold").auroc
            idx = v.index.intersection(lr.index)
            d, lo, hi, p = B.corrected_test((v[idx] - lr[idx]).to_numpy(), ratio)
            cmp = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p={p:.3f}"
        lines.append(f"| {m} | {r.auroc:.3f} ({r.sd:.3f}) | {r.acc:.3f} | {r.brier:.3f} | {cmp} |")
    B.write_md(f"{mine.out}/test3_summary.md", lines)


if __name__ == "__main__":
    main()
