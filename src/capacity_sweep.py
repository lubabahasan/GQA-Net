"""
GQA-Net capacity sweep (experiment E6 in the thesis).

Question: does the hybrid lose to (or match) its classical twin only because the two were matched
at one particular size? This script trains the hybrid at several circuit depths (L) and the classical
twin at several hidden widths (h), on exactly the same folds, seeds and preprocessing as the main
study, and plots AUROC against the number of parameters in the middle block. Logistic regression is
included as the reference line.

If no hybrid depth beats the best twin width, the main conclusion does not depend on the exact
parameter match.

Put this file next to gqa_any_data_v2.py and run, for example:

    python capacity_sweep.py --data heart.csv --preset heart_fedesoriano --out run_E6_capacity

Defaults: attention OFF (the E2 setting, where the middle block is a larger share of the model and
performance is best). Add --attention to sweep the E1 architecture instead.

Any data option of gqa_any_data_v2.py (--drop, --zero_as_missing, --site_col, --uci, ...) can be added
and is passed through unchanged.

Results are written row by row to <out>/capacity.csv, so an interrupted run can be continued with
the same command plus --resume. At the end the script writes:
    <out>/capacity.csv            one row per (fold, seed, model, size)
    <out>/capacity_summary.md     table + corrected resampled t-tests
    <out>/capacity_sweep.png/.pdf AUROC vs middle-block parameters
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

import gqa_any_data_v2 as G


def parse():
    ap = argparse.ArgumentParser(description="GQA-Net capacity sweep (hybrid depth vs twin width)",
                                 allow_abbrev=False)
    ap.add_argument("--layers", default="1,2,3,4,5", help="circuit depths L to train")
    ap.add_argument("--widths", default="1,2,4,8,16", help="twin hidden widths h to train")
    ap.add_argument("--attention", action="store_true", help="keep feature attention on (E1 setting)")
    ap.add_argument("--noent", action="store_true", help="also sweep the no-entanglement hybrid")
    ap.add_argument("--resume", action="store_true", help="skip rows already in <out>/capacity.csv")
    ap.add_argument("--summary_only", action="store_true", help="only rebuild summary and plot")
    mine, rest = ap.parse_known_args()
    gargs = G.parse_args(rest)          # data / experiment options of the main script
    return mine, gargs


def twin_params(h, d_in, d_out):
    return d_in * h + h + h * d_out + d_out


def build_model(kind, size, n_cols, col_feat, col_group, gargs, attention):
    """kind: hybrid / hybrid_noent (size = L) or twin (size = h)."""
    if kind == "twin":
        d_in, d_out = G.N_QUBITS, 2 * G.N_QUBITS
        original = G.matched_hidden
        # GQANet asks matched_hidden() for the twin width; answer with h so the random-number
        # sequence (and so the initialisation) is identical to the main script for the same h.
        G.matched_hidden = lambda *a, **k: (size, twin_params(size, d_in, d_out))
        try:
            return G.GQANet(n_cols, col_feat, col_group, middle="twin", n_layers=gargs.layers,
                            attention=attention, bound_angles=gargs.bound_angles)
        finally:
            G.matched_hidden = original
    return G.GQANet(n_cols, col_feat, col_group, middle=kind, n_layers=size,
                    attention=attention, bound_angles=gargs.bound_angles, noise=gargs.noise)


FIELDS = ["fold", "seed", "model", "size", "params_total", "middle_params", "train_s",
          "auroc", "auprc", "acc", "brier", "ece"]


def run(mine, gargs):
    os.makedirs(gargs.out, exist_ok=True)
    path = os.path.join(gargs.out, "capacity.csv")
    done = set()
    if mine.resume and os.path.exists(path):
        old = pd.read_csv(path)
        done = {(int(r.fold), int(r.seed), r.model, int(r.size)) for r in old.itertuples()}
        print(f"[resume] {len(done)} rows already done")
    elif os.path.exists(path):
        raise SystemExit(f"{path} exists. Use --resume to continue it or choose another --out.")

    df_raw, data_name, uci_targets = G.read_table(gargs)
    df, y_all, schema, info = G.build_schema(df_raw, gargs, data_name, uci_targets)
    G.set_schema(schema)
    print(f"[data] {data_name}: {len(df)} rows, {len(G.FEATURES)} features, {G.N_QUBITS} qubits/groups")

    layers = [int(x) for x in mine.layers.split(",") if x.strip()]
    widths = [int(x) for x in mine.widths.split(",") if x.strip()]
    kinds = [("hybrid", L) for L in layers]
    if mine.noent:
        kinds += [("hybrid_noent", L) for L in layers]
    kinds += [("twin", h) for h in widths]

    splits = list(RepeatedStratifiedKFold(n_splits=gargs.folds, n_repeats=gargs.repeats,
                                          random_state=42).split(df, y_all))   # same folds as the main study
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    thr = 0.5
    new_file = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    t0, n_models_done = time.time(), 0
    n_total = len(splits) * (gargs.seeds * len(kinds) + 1)
    for fold, (tr, te) in enumerate(splits):
        prep = G.Preprocessor().fit(df.iloc[tr])                     # fitted on the training fold only
        Xtr, Xte = prep.transform(df.iloc[tr]), prep.transform(df.iloc[te])
        ytr, yte = y_all[tr], y_all[te]
        col_feat = prep.col_feature_idx
        col_group = G.FEATURE_GROUP[col_feat]

        if (fold, -1, "logreg", 0) not in done:
            ts = time.time()
            p = LogisticRegression(max_iter=5000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            m = G.metrics(yte, p, thr)
            w.writerow({"fold": fold, "seed": -1, "model": "logreg", "size": 0,
                        "params_total": Xtr.shape[1] + 1, "middle_params": 0,
                        "train_s": round(time.time() - ts, 3),
                        **{k: m[k] for k in ("auroc", "auprc", "acc", "brier", "ece")}})
            fh.flush()

        for seed in range(gargs.seeds):
            for kind, size in kinds:
                if (fold, seed, kind, size) in done:
                    continue
                run_seed = 1000 * fold + seed          # same seed rule as gqa_any_data_v2.py
                G.set_seed(run_seed)
                model = build_model(kind, size, Xtr.shape[1], col_feat, col_group, gargs, mine.attention)
                ts = time.time()
                model = G.train_model(model, Xtr, ytr, seed=run_seed, epochs=gargs.epochs,
                                      lr=gargs.lr, batch=gargs.batch)
                train_s = time.time() - ts
                m = G.metrics(yte, G.predict(model, Xte), thr)
                w.writerow({"fold": fold, "seed": seed, "model": kind, "size": size,
                            "params_total": G.count_params(model), "middle_params": model.middle_params,
                            "train_s": round(train_s, 2),
                            **{k: m[k] for k in ("auroc", "auprc", "acc", "brier", "ece")}})
                fh.flush()
                n_models_done += 1
                print(f"  fold {fold} seed {seed} {kind:<12} size {size:>2}  AUROC {m['auroc']:.3f}  "
                      f"({train_s:.0f}s)")
        el = time.time() - t0
        frac = (fold + 1) / len(splits)
        print(f"[fold {fold + 1}/{len(splits)}] {el / 60:.0f} min so far, about "
              f"{el / frac * (1 - frac) / 60:.0f} min left")
    fh.close()


def corrected(d, ratio):
    """Corrected resampled t-test (Nadeau & Bengio 2003) on per-fold differences d."""
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
    t = d.mean() / se
    t95 = stats.t.ppf(0.975, J - 1)
    return d.mean(), d.mean() - t95 * se, d.mean() + t95 * se, 2 * stats.t.sf(abs(t), J - 1)


def summarise(mine, gargs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = pd.read_csv(os.path.join(gargs.out, "capacity.csv"))
    ratio = 1.0 / (gargs.folds - 1)                     # test/train size ratio in k-fold CV
    # average seeds within each fold, so each fold contributes one value per configuration
    fm = res.groupby(["model", "size", "fold"]).agg(auroc=("auroc", "mean"),
                                                   middle=("middle_params", "first"),
                                                   total=("params_total", "first"),
                                                   train_s=("train_s", "mean")).reset_index()
    J = fm.fold.nunique()
    t95 = stats.t.ppf(0.975, J - 1)

    rows = []
    for (model, size), g in fm.groupby(["model", "size"]):
        g = g.sort_values("fold")
        se = np.sqrt((1.0 / J + ratio) * g.auroc.var(ddof=1))
        rows.append({"model": model, "size": int(size), "middle_params": int(g.middle.iloc[0]),
                     "total_params": int(g.total.iloc[0]), "auroc": g.auroc.mean(),
                     "ci_lo": g.auroc.mean() - t95 * se, "ci_hi": g.auroc.mean() + t95 * se,
                     "train_s": g.train_s.mean()})
    tab = pd.DataFrame(rows).sort_values(["model", "size"])

    def per_fold(model, size):
        return fm[(fm.model == model) & (fm["size"] == size)].sort_values("fold").set_index("fold").auroc

    hyb = tab[tab.model == "hybrid"]
    twn = tab[tab.model == "twin"]
    best_h = hyb.loc[hyb.auroc.idxmax()]
    best_t = twn.loc[twn.auroc.idxmax()]
    lr = per_fold("logreg", 0)

    lines = ["# Capacity sweep: hybrid circuit depth vs classical twin width", "",
             f"Attention: {'on' if mine.attention else 'off'}. {J} folds, {gargs.seeds} seeds averaged within "
             "each fold. 95% intervals use the corrected resampled t-test (Nadeau & Bengio 2003).", "",
             "| Model | Size | Middle-block params | Total params | Mean AUROC | 95% CI | Train time (s) |",
             "|---|---|---|---|---|---|---|"]
    for r in tab.itertuples():
        size = {"hybrid": f"L={r.size}", "hybrid_noent": f"L={r.size}", "twin": f"h={r.size}"}.get(r.model, "-")
        lines.append(f"| {r.model} | {size} | {r.middle_params} | {r.total_params} | {r.auroc:.4f} | "
                     f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.train_s:.1f} |")

    lines += ["", "## Each hybrid depth against the best twin and against logistic regression", "",
              "| Hybrid | vs best twin (h=%d): diff [95%% CI], p | vs logistic regression: diff [95%% CI], p |"
              % best_t["size"], "|---|---|---|"]
    tb = per_fold("twin", best_t["size"])
    for r in hyb.itertuples():
        hb = per_fold("hybrid", r.size)
        idx = hb.index.intersection(tb.index)
        m1, l1, u1, p1 = corrected((hb[idx] - tb[idx]).to_numpy(), ratio)
        idx2 = hb.index.intersection(lr.index)
        m2, l2, u2, p2 = corrected((hb[idx2] - lr[idx2]).to_numpy(), ratio)
        lines.append(f"| L={r.size} | {m1:+.4f} [{l1:+.3f}, {u1:+.3f}], p={p1:.3f} | "
                     f"{m2:+.4f} [{l2:+.3f}, {u2:+.3f}], p={p2:.3f} |")
    hb = per_fold("hybrid", best_h["size"])
    idx = hb.index.intersection(tb.index)
    m, l, u, p = corrected((hb[idx] - tb[idx]).to_numpy(), ratio)
    lines += ["", f"**Best hybrid (L={int(best_h['size'])}) minus best twin (h={int(best_t['size'])}):** "
              f"{m:+.4f} AUROC, 95% CI [{l:+.3f}, {u:+.3f}], corrected p = {p:.3f}.",
              f"Logistic regression mean AUROC: {lr.mean():.4f}.", "",
              "Note: both best configurations are chosen after seeing the results, so read the "
              "best-vs-best line as descriptive, not as a confirmatory test."]
    with open(os.path.join(gargs.out, "capacity_summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure: AUROC vs middle-block parameters (log x), one line per model, LR as reference
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    style = {"hybrid": ("#257de0", "o", "Hybrid (quantum), depth L"),
             "hybrid_noent": ("#f47230", "s", "Hybrid, no entanglement, depth L"),
             "twin": ("#00b894", "D", "Classical twin, width h")}
    for model, (col, mk, lab) in style.items():
        t = tab[tab.model == model].sort_values("middle_params")
        if t.empty:
            continue
        ax.plot(t.middle_params, t.auroc, color=col, lw=2, marker=mk, ms=8, label=lab, zorder=3)
        ax.vlines(t.middle_params, t.ci_lo, t.ci_hi, color=col, lw=1.2, alpha=0.6, zorder=2)
        for r in t.itertuples():
            tag = f"h={r.size}" if model == "twin" else f"L={r.size}"
            ax.annotate(tag, (r.middle_params, r.auroc), textcoords="offset points",
                        xytext=(0, 9 if model == "twin" else -15), ha="center", fontsize=9, color="#333333")
    ax.axhline(lr.mean(), color="#555555", ls="--", lw=1.5, label="Logistic regression")
    ax.set_xscale("log")
    ticks = sorted(tab.loc[tab.model != "logreg", "middle_params"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(t)) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Parameters in the middle block (circuit or classical layer), log scale")
    ax.set_ylabel("Mean AUROC (95% CI)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(gargs.out, f"capacity_sweep.{ext}"), dpi=200)
    print(f"\nSaved {gargs.out}/capacity_summary.md and capacity_sweep.png/.pdf")


if __name__ == "__main__":
    mine, gargs = parse()
    if gargs.fast:
        gargs.folds, gargs.repeats, gargs.seeds, gargs.epochs = 3, 1, 1, 3
    if gargs.out == "results":
        gargs.out = "run_E6_capacity"
    if not mine.summary_only:
        run(mine, gargs)
    summarise(mine, gargs)
