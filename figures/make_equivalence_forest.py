"""
Equivalence forest plot (Figure 5.2 of the thesis).

For every experiment, plots the hybrid-minus-comparator AUROC difference with its 90% confidence
interval from the corrected resampled t-test, against the +-0.02 equivalence margin.

    python figures/make_equivalence_forest.py --results results --out figures
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stats_addon import corrected_test  # noqa: E402

RUNS = [("E1_main", "E1 Main study"), ("E2_no_attention", "E2 Attention off"),
        ("E3_no_cholesterol", "E3 No cholesterol"), ("E4_heart_failure_299", "E4 Heart failure (299)"),
        ("E5_noise", "E5 1% noise"), ("E7_z_alizadeh_sani", "E7 Coronary artery disease (303)")]
PAIRS = [("hybrid", "twin", "Hybrid minus twin"),
         ("hybrid", "hybrid_noent", "Hybrid minus no-entanglement"),
         ("hybrid", "logreg", "Hybrid minus logistic regression")]
MARGIN = 0.02
TEST_TRAIN_RATIO = 0.25  # 5-fold CV: one fold tested, four trained


def fold_means(res, run, variant):
    p = pd.read_csv(os.path.join(res, run, "performance.csv"))
    return p[p.variant == variant].groupby("fold").auroc.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True)
    for ax, (x, y, title) in zip(axs, PAIRS):
        for i, (run, name) in enumerate(RUNS):
            A, B = fold_means(a.results, run, x), fold_means(a.results, run, y)
            idx = A.index.intersection(B.index)
            r = corrected_test((A[idx] - B[idx]).values, TEST_TRAIN_RATIO, MARGIN)
            row = len(RUNS) - 1 - i
            ax.plot([r["ci90_lo"], r["ci90_hi"]], [row, row], color="#666666", lw=2)
            ax.plot(r["mean_diff"], row, "o", ms=8, color="#257de0", mec="white", mew=1.5, zorder=3)
            if r["p_corrected_t"] < 0.05:
                tag = "different"
            elif r["equivalent"]:
                tag = "equivalent"
            else:
                tag = ""
            if tag:
                ax.text(r["ci90_hi"] + 0.006, row, tag, fontsize=8, color="#666666", va="center")
        ax.axvspan(-MARGIN, MARGIN, color="#cce3fd", alpha=0.6, lw=0, zorder=0)
        ax.axvline(0, color="#666666", lw=1, ls="--")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("AUROC difference, 90% CI")
        ax.set_xlim(-0.16, 0.12)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(range(len(RUNS)))
    axs[0].set_yticklabels([n for _, n in RUNS][::-1])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"equivalence_forest.{ext}"), dpi=150)
    print("written:", os.path.join(a.out, "equivalence_forest.pdf"))


if __name__ == "__main__":
    main()
