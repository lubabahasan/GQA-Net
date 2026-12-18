"""
S4 - Can the two data problems be reduced? (sex gap and cholesterol shortcut)

Part A, sex gap (logistic regression and random forest, thesis folds):
  1  baseline: one threshold of 0.5 for everyone
  2  reweighting: training patients weighted so that women and men contribute equally
  3  sex-specific threshold: the threshold for women is chosen, on the TRAINING fold only (inner
     5-fold predictions), so that women's sensitivity matches men's; men keep 0.5
  Reports sensitivity and specificity by sex, the gap, and overall AUROC.

Part B, cholesterol shortcut (same models and folds), evaluated on patients WITH measured cholesterol:
  1  trained on all patients (as in the thesis)
  2  trained only on patients with measured cholesterol
  Shows whether the shortcut learned from zero-coded patients hurts patients with real values.

Part C (optional, for the hybrid and twin): the script writes heart_measured_cholesterol.csv, the
same data without the zero-cholesterol patients. Run the main study program on it (see README).

Classical part: about a minute.

    python s4_mitigations.py --data heart.csv --preset heart_fedesoriano --out test5_mitigations
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import bench_common as B
import gqa_any_data_v2 as G


def models(fold):
    return {"Logistic regression": LogisticRegression(max_iter=5000),
            "Random forest": RandomForestClassifier(n_estimators=300, random_state=fold)}


def sens(y, yh):
    return ((yh == 1) & (y == 1)).sum() / max(1, (y == 1).sum())


def spec(y, yh):
    return ((yh == 0) & (y == 0)).sum() / max(1, (y == 0).sum())


def female_threshold(clf, Xtr, ytr, fem_tr, fold):
    """Highest threshold for women whose inner-CV sensitivity reaches men's sensitivity at 0.5."""
    inner = StratifiedKFold(5, shuffle=True, random_state=100 + fold)
    p = cross_val_predict(clf, Xtr, ytr, cv=inner, method="predict_proba")[:, 1]
    target = sens(ytr[~fem_tr], (p[~fem_tr] >= 0.5).astype(int))
    for t in np.round(np.arange(0.5, 0.04, -0.01), 2):
        if sens(ytr[fem_tr], (p[fem_tr] >= t).astype(int)) >= target:
            return float(t)
    return 0.05


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--sex_col", default="Sex")
    ap.add_argument("--female", default="F", help="value of --sex_col that means female")
    ap.add_argument("--chol_col", default="Cholesterol")
    ap.add_argument("--out", default="test5_mitigations")
    mine, rest = ap.parse_known_args()
    df, y, gargs, info = B.load(rest)
    os.makedirs(mine.out, exist_ok=True)
    fem = (df[mine.sex_col].astype(str).str.strip().str.upper() == mine.female.upper()).to_numpy()
    chol = pd.to_numeric(df[mine.chol_col], errors="coerce").to_numpy()
    measured = np.isfinite(chol) & (chol != 0)
    print(f"[data] women: {fem.sum()} ({y[fem].sum()} with disease); cholesterol measured: {measured.sum()}")

    rows_a, rows_b = [], []
    for f, (tr, te) in enumerate(B.thesis_folds(df, y)):
        Xtr, Xte, _ = B.encode(df, tr, te)
        ytr, yte, ftr, fte = y[tr], y[te], fem[tr], fem[te]
        w = np.where(ftr, len(tr) / (2 * ftr.sum()), len(tr) / (2 * (~ftr).sum()))
        for name, clf in models(f).items():
            p = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            pw = models(f)[name].fit(Xtr, ytr, sample_weight=w).predict_proba(Xte)[:, 1]
            tf = female_threshold(models(f)[name], Xtr, ytr, ftr, f)
            variants = {"1 baseline (threshold 0.5)": (p, np.full(len(te), 0.5)),
                        "2 reweighting women = men": (pw, np.full(len(te), 0.5)),
                        "3 sex-specific threshold": (p, np.where(fte, tf, 0.5))}
            for v, (pp, thr) in variants.items():
                yh = (pp >= thr).astype(int)
                rows_a.append({"model": name, "method": v, "fold": f, "auroc": roc_auc_score(yte, pp),
                               "sens_women": sens(yte[fte], yh[fte]), "sens_men": sens(yte[~fte], yh[~fte]),
                               "spec_women": spec(yte[fte], yh[fte]), "spec_men": spec(yte[~fte], yh[~fte]),
                               "thr_women": float(thr[fte][0]) if fte.any() else np.nan})

        # Part B: evaluate on test patients with measured cholesterol
        te_m = te[measured[te]]
        tr_m = tr[measured[tr]]
        Xtr_m, Xte_m, _ = B.encode(df, tr_m, te_m)
        Xtr_all, Xte_all, _ = B.encode(df, tr, te_m)
        for name in models(f):
            for v, (A, ya, Bx) in {"1 trained on all patients": (Xtr_all, y[tr], Xte_all),
                                   "2 trained on measured cholesterol only": (Xtr_m, y[tr_m], Xte_m)}.items():
                p = models(f)[name].fit(A, ya).predict_proba(Bx)[:, 1]
                yh = (p >= 0.5).astype(int)
                rows_b.append({"model": name, "method": v, "fold": f, "auroc": roc_auc_score(y[te_m], p),
                               "sens": sens(y[te_m], yh), "spec": spec(y[te_m], yh)})
        print(f"[fold {f + 1}/10] done")

    A_ = pd.DataFrame(rows_a); A_["gap"] = A_.sens_women - A_.sens_men
    B_ = pd.DataFrame(rows_b)
    A_.to_csv(f"{mine.out}/sex_gap_folds.csv", index=False)
    B_.to_csv(f"{mine.out}/cholesterol_folds.csv", index=False)

    ratio = 0.25
    lines = ["# Test 5: reducing the sex gap and the cholesterol shortcut", "",
             f"Women: {fem.sum()} patients, {y[fem].sum()} with disease. Means over the 10 thesis folds; "
             "changes are tested against the baseline with the corrected resampled t-test.", "",
             "## A. Sex gap in sensitivity", "",
             "| Model | Method | AUROC | Sens. women | Sens. men | Gap | Spec. women | Spec. men | "
             "Gap change vs baseline [95% CI], p |", "|---|---|---|---|---|---|---|---|---|"]
    for m in A_.model.unique():
        base = A_[(A_.model == m) & A_.method.str.startswith("1")].set_index("fold")
        for v, g in A_[A_.model == m].groupby("method"):
            g = g.set_index("fold")
            if v.startswith("1"):
                cmp = "reference"
            else:
                d, lo, hi, p = B.corrected_test((g.gap - base.gap).to_numpy(), ratio)
                cmp = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p={p:.3f}"
            lines.append(f"| {m} | {v} | {g.auroc.mean():.3f} | {g.sens_women.mean():.3f} | "
                         f"{g.sens_men.mean():.3f} | {g.gap.mean():+.3f} | {g.spec_women.mean():.3f} | "
                         f"{g.spec_men.mean():.3f} | {cmp} |")
    lines += ["", "## B. Patients with measured cholesterol", "",
              "| Model | Training data | AUROC | Sensitivity | Specificity | AUROC change [95% CI], p |",
              "|---|---|---|---|---|---|"]
    for m in B_.model.unique():
        base = B_[(B_.model == m) & B_.method.str.startswith("1")].set_index("fold")
        for v, g in B_[B_.model == m].groupby("method"):
            g = g.set_index("fold")
            if v.startswith("1"):
                cmp = "reference"
            else:
                d, lo, hi, p = B.corrected_test((g.auroc - base.auroc).to_numpy(), ratio)
                cmp = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p={p:.3f}"
            lines.append(f"| {m} | {v} | {g.auroc.mean():.3f} | {g.sens.mean():.3f} | {g.spec.mean():.3f} | {cmp} |")

    # Part C helper: data file without zero-cholesterol patients, for the hybrid/twin run
    if gargs.data and os.path.exists(gargs.data):
        raw = pd.read_csv(gargs.data)
        if mine.chol_col in raw:
            keep = pd.to_numeric(raw[mine.chol_col], errors="coerce").fillna(0) != 0
            out_csv = os.path.join(mine.out, "heart_measured_cholesterol.csv")
            raw[keep].to_csv(out_csv, index=False)
            lines += ["", f"Wrote {out_csv} ({keep.sum()} patients) for the optional hybrid/twin run."]
    B.write_md(f"{mine.out}/test5_summary.md", lines)


if __name__ == "__main__":
    main()
