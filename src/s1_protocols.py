"""
S1 - How much does the evaluation protocol inflate reported accuracy?

Runs the same classical models on the same 918 patients under four protocols:
  A  leakage-free 5-fold x 2 cross-validation (the thesis protocol, reference)
  B  one random 80:20 split, leakage-free, repeated over 100 different random splits
  C  preprocessing fitted on ALL data + SMOTE on ALL data, then one 80:20 split (the protocol of
     KACQ-DCNN and several published hybrid papers), repeated over 100 random splits
  D  one 80:20 split with SMOTE applied to the training part only (correct use of SMOTE),
     repeated over 100 random splits  -> separates "SMOTE leakage" from "lucky split"

Main outputs:
  - how often a single split reaches a published-looking number (accuracy >= 0.92 by default)
  - how much C is above D (the inflation caused by oversampling before splitting)

Classical models only: runs in a few minutes on any laptop.

    python s1_protocols.py --data heart.csv --preset heart_fedesoriano --out test1_protocols
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import bench_common as B


def models(seed):
    return {"Logistic regression": LogisticRegression(max_iter=5000),
            "Random forest": RandomForestClassifier(n_estimators=300, random_state=seed)}


def score(clf, Xtr, ytr, Xte, yte):
    p = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return accuracy_score(yte, (p >= 0.5).astype(int)), roc_auc_score(yte, p)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--splits", type=int, default=100, help="number of random 80:20 splits")
    ap.add_argument("--target_acc", type=float, default=0.92, help="published accuracy to compare with")
    ap.add_argument("--out", default="test1_protocols")
    mine, rest = ap.parse_known_args()
    df, y, gargs, info = B.load(rest)
    rows = []

    # A: thesis protocol
    for f, (tr, te) in enumerate(B.thesis_folds(df, y)):
        Xtr, Xte, _ = B.encode(df, tr, te)
        for name, clf in models(f).items():
            a, u = score(clf, Xtr, y[tr], Xte, y[te])
            rows.append({"protocol": "A: 5x2 CV, leakage-free", "model": name, "run": f, "acc": a, "auroc": u})

    X_all_leaky, _ = B.encode_leaky(df)
    idx = np.arange(len(df))
    for s in range(mine.splits):
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=s)
        # B: single split, leakage-free
        Xtr, Xte, _ = B.encode(df, tr, te)
        for name, clf in models(s).items():
            a, u = score(clf, Xtr, y[tr], Xte, y[te])
            rows.append({"protocol": "B: one 80:20 split, leakage-free", "model": name, "run": s, "acc": a, "auroc": u})
        # D: SMOTE on the training part only
        Xs, ys = B.smote(Xtr, y[tr], seed=s)
        for name, clf in models(s).items():
            a, u = score(clf, Xs, ys, Xte, y[te])
            rows.append({"protocol": "D: one split, SMOTE on training part only", "model": name, "run": s,
                         "acc": a, "auroc": u})
        # C: preprocessing + SMOTE on all data, then split (synthetic points can be built from test patients)
        Xo, yo = B.smote(X_all_leaky, y, seed=s)
        n_orig = len(df)
        is_syn = np.arange(len(yo)) >= n_orig
        idx_o = np.arange(len(yo))
        tr_o, te_o = train_test_split(idx_o, test_size=0.2, stratify=yo, random_state=s)
        for name, clf in models(s).items():
            a, u = score(clf, Xo[tr_o], yo[tr_o], Xo[te_o], yo[te_o])
            rows.append({"protocol": "C: preprocessing + SMOTE on all data, then one split", "model": name,
                         "run": s, "acc": a, "auroc": u, "synthetic_share_test": is_syn[te_o].mean()})

    res = pd.DataFrame(rows)
    os.makedirs(mine.out, exist_ok=True)
    res.to_csv(f"{mine.out}/protocol_runs.csv", index=False)

    n_syn = int(abs(np.diff(np.bincount(y))[0]))
    lines = ["# Test 1: how the evaluation protocol changes reported accuracy", "",
             f"Data: {len(df)} patients, {info['class_balance']}. SMOTE adds {n_syn} synthetic patients "
             f"({n_syn / len(df):.0%} of the data). {mine.splits} random splits for B, C, D.", "",
             "| Protocol | Model | Mean acc | SD | 5th-95th pct | Max acc | Share of runs acc >= %.2f | Mean AUROC | Max AUROC |"
             % mine.target_acc, "|---|---|---|---|---|---|---|---|---|"]
    for (pr, m), g in res.groupby(["protocol", "model"], sort=True):
        lines.append(f"| {pr} | {m} | {g.acc.mean():.3f} | {g.acc.std():.3f} | "
                     f"{g.acc.quantile(.05):.3f}-{g.acc.quantile(.95):.3f} | {g.acc.max():.3f} | "
                     f"{(g.acc >= mine.target_acc).mean():.0%} | {g.auroc.mean():.3f} | {g.auroc.max():.3f} |")
    lines += ["", "## Inflation from oversampling before splitting (C minus D, same random splits)", ""]
    for m in res.model.unique():
        c = res[(res.model == m) & res.protocol.str.startswith("C")].set_index("run")
        d = res[(res.model == m) & res.protocol.str.startswith("D")].set_index("run")
        da, du = (c.acc - d.acc), (c.auroc - d.auroc)
        lines.append(f"- {m}: accuracy {da.mean():+.3f} (SD {da.std():.3f}), AUROC {du.mean():+.3f} (SD {du.std():.3f})")
    lines += ["", "Read: B shows how much a single split varies by luck alone; C - D isolates the effect of "
              "creating synthetic patients before splitting. A is the protocol used in the thesis."]
    B.write_md(f"{mine.out}/test1_summary.md", lines)

    # figure: accuracy distributions per protocol (logistic regression)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    order = sorted(res.protocol.unique())
    cols = ["#555555", "#257de0", "#e0574f", "#00b894"]
    for ax, m in zip(axes, ["Logistic regression", "Random forest"]):
        data = [res[(res.protocol == p) & (res.model == m)].acc.to_numpy() for p in order]
        try:
            bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True)
        except TypeError:                                   # matplotlib older than 3.10
            bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=True)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
        ax.axvline(mine.target_acc, color="#333333", ls="--", lw=1.2)
        ax.text(mine.target_acc, len(order) + 0.45, f"published {mine.target_acc:.0%}", ha="center", fontsize=9)
        ax.set_title(m, fontsize=11)
        ax.set_xlabel("Test accuracy")
        ax.grid(axis="x", color="#e5e5e5")
    axes[0].set_yticks(range(1, len(order) + 1))
    axes[0].set_yticklabels([o.split(":")[0] for o in order])
    fig.text(0.01, 0.01, "  ".join(o for o in order), fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{mine.out}/test1_protocols.{ext}", dpi=200)


if __name__ == "__main__":
    main()
