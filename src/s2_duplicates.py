"""
S2 - How much do duplicate records inflate results? (the 1,025-record heart file)

The 1,025-record Kaggle heart file contains the Cleveland-derived patients many times over. This test
runs logistic regression and random forest on it twice:
  - WITH duplicates kept, and
  - AFTER removing exact duplicates,
each under (a) the thesis 5-fold x 2 cross-validation and (b) 100 random 80:20 splits.

It also reports how many test patients have an exact copy in the training data, and the accuracy
on those patients versus on genuinely new patients.

Classical models only: about a minute.

    python s2_duplicates.py --data heart_1025.csv --preset uci_heart --out test2_duplicates

(The 1,025-record file has the columns age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
oldpeak, slope, ca, thal, target. Run with --inspect first if you want to check how it is read.)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import bench_common as B
import gqa_any_data_v2 as G


def models(seed):
    return {"Logistic regression": LogisticRegression(max_iter=5000),
            "Random forest": RandomForestClassifier(n_estimators=300, random_state=seed)}


def run(df, y, label, n_splits):
    rows = []
    key = df[G.FEATURES].astype(str).agg("|".join, axis=1).to_numpy()
    plans = [("5x2 CV", f, tr, te) for f, (tr, te) in enumerate(B.thesis_folds(df, y))]
    idx = np.arange(len(df))
    plans += [("one 80:20 split", s, *train_test_split(idx, test_size=0.2, stratify=y, random_state=s))
              for s in range(n_splits)]
    for proto, r, tr, te in plans:
        Xtr, Xte, _ = B.encode(df, tr, te)
        seen = np.isin(key[te], key[tr])                 # test patient has an exact copy in training
        for name, clf in models(r).items():
            p = clf.fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            hit = (p >= 0.5).astype(int) == y[te]
            rows.append({"data": label, "protocol": proto, "model": name, "run": r,
                         "acc": hit.mean(), "auroc": roc_auc_score(y[te], p),
                         "share_test_seen": seen.mean(),
                         "acc_seen": hit[seen].mean() if seen.any() else np.nan,
                         "acc_new": hit[~seen].mean() if (~seen).any() else np.nan})
    return rows


def fmt(v):
    return "n/a" if not np.isfinite(v) else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--out", default="test2_duplicates")
    mine, rest = ap.parse_known_args()
    rest = [a for a in rest if a != "--keep_duplicates"]

    df_dup, y_dup, _, info_dup = B.load(rest + ["--keep_duplicates"])
    rows = run(df_dup, y_dup, f"with duplicates ({len(df_dup)} rows)", mine.splits)
    df_u, y_u, _, info_u = B.load(rest)
    rows += run(df_u, y_u, f"duplicates removed ({len(df_u)} rows)", mine.splits)
    res = pd.DataFrame(rows)
    os.makedirs(mine.out, exist_ok=True)
    res.to_csv(f"{mine.out}/duplicate_runs.csv", index=False)

    lines = ["# Test 2: effect of duplicate records", "",
             f"Raw rows: {info_dup['rows_raw']}; exact duplicates: {info_dup['duplicates_found']}; "
             f"unique patients: {len(df_u)}.", "",
             "| Data | Protocol | Model | Mean acc | Mean AUROC | Test patients with a copy in training | "
             "Acc on copied patients | Acc on new patients |", "|---|---|---|---|---|---|---|---|"]
    for (d, pr, m), g in res.groupby(["data", "protocol", "model"], sort=False):
        lines.append(f"| {d} | {pr} | {m} | {g.acc.mean():.3f} | {g.auroc.mean():.3f} | "
                     f"{g.share_test_seen.mean():.0%} | {fmt(g.acc_seen.mean())} | {fmt(g.acc_new.mean())} |")
    lines += ["", "Read: with duplicates, many test patients were already seen in training, so accuracy on "
              "them measures memory, not generalisation. The de-duplicated rows show the honest level."]
    B.write_md(f"{mine.out}/test2_summary.md", lines)


if __name__ == "__main__":
    main()
