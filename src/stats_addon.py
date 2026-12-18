"""
stats_addon.py - extra statistics for a GQA-Net results folder (gqa_any_data / gqa_any_data_v2 output).

Why this exists
  1. Equivalence, not just "no significant difference". A Wilcoxon p = 0.76 does not show that the hybrid
     and the twin are equal. Two one-sided tests (TOST) with a margin fixed in advance (default +-0.02 AUROC,
     the margin used by Siraj et al. 2026) can show it.
  2. Correct variance for repeated cross-validation. Fold results share training data, so they are not
     independent; treating 30 fold x seed runs as 30 independent pairs makes p-values too small. This script
     averages seeds within each fold and uses the corrected resampled t-test (Nadeau & Bengio 2003;
     Bouckaert & Frank 2004), the test used in the clinical QML benchmark the thesis cites.
  3. Subgroups for every model. Is the sex gap in sensitivity a property of the quantum model or of the
     data? Comparing it with logistic regression answers that (needs baseline predictions, which
     gqa_any_data_v2.py saves; the original script did not).
  4. Small-data regime: the same tests at each training-set size of the learning curve.

Usage
  python stats_addon.py --out results                      # one results folder
  python stats_addon.py --out results --margin 0.02 --group_cols Sex,missing:Cholesterol
  python stats_addon.py --out run_main run_noatt run_uci519  # several folders, one summary each

Writes in each folder: stats_tests.csv, stats_subgroups.csv, stats_learning_curve.csv, stats_summary.md
Requires: numpy, pandas, scipy, scikit-learn (no torch / pennylane needed)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PAIRS = [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin"),
         ("logreg", "hybrid"), ("logreg", "twin"), ("logreg", "random_forest")]
LABEL = {"hybrid": "Hybrid (quantum)", "hybrid_noent": "Hybrid, no entanglement", "twin": "Classical twin",
         "logreg": "Logistic regression", "random_forest": "Random forest"}


# ---------------------------------------------------------------------------- tests
def corrected_test(d, test_train_ratio, margin):
    """Corrected resampled t-test and TOST on per-fold differences d (length J = folds x repeats)."""
    d = np.asarray(d, float)
    J = len(d)
    mean = d.mean()
    var = d.var(ddof=1) if J > 1 else np.nan
    se = np.sqrt((1.0 / J + test_train_ratio) * var) if J > 1 else np.nan
    df = J - 1
    out = {"n_folds": J, "mean_diff": mean, "sd_diff": np.sqrt(var), "se_corrected": se}
    if not np.isfinite(se) or se == 0:
        return {**out, "t": np.nan, "p_corrected_t": np.nan, "ci90_lo": np.nan, "ci90_hi": np.nan,
                "ci95_lo": np.nan, "ci95_hi": np.nan, "p_tost": np.nan, "equivalent": False,
                "p_wilcoxon_folds": np.nan}
    t = mean / se
    p = 2 * stats.t.sf(abs(t), df)
    t90, t95 = stats.t.ppf(0.95, df), stats.t.ppf(0.975, df)
    p_lower = stats.t.sf((mean + margin) / se, df)        # H0: diff <= -margin
    p_upper = stats.t.cdf((mean - margin) / se, df)       # H0: diff >= +margin
    p_tost = max(p_lower, p_upper)
    try:
        p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p_w = np.nan
    return {**out, "t": t, "p_corrected_t": p, "ci90_lo": mean - t90 * se, "ci90_hi": mean + t90 * se,
            "ci95_lo": mean - t95 * se, "ci95_hi": mean + t95 * se, "p_tost": p_tost,
            "equivalent": bool(p_tost < 0.05), "p_wilcoxon_folds": p_w}


def verdict(r, margin):
    sig = r["p_corrected_t"] < 0.05
    if r["equivalent"] and sig:
        return (f"small but real difference, inside +-{margin} (corrected t p = {r['p_corrected_t']:.3f}, "
                f"TOST p = {r['p_tost']:.3f})")
    if r["equivalent"]:
        return f"equivalent within +-{margin} (TOST p = {r['p_tost']:.3f})"
    if sig:
        return f"different (corrected t p = {r['p_corrected_t']:.3f})"
    return "inconclusive (neither different nor shown equivalent)"


def fold_means(perf, variant, metric):
    d = perf[perf.variant == variant]
    return d.groupby("fold")[metric].mean()


# ---------------------------------------------------------------------------- subgroups
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def sens_spec(y, yh):
    pos, neg = y == 1, y == 0
    return (yh[pos] == 1).mean() if pos.any() else np.nan, (yh[neg] == 0).mean() if neg.any() else np.nan


def group_series(local, spec, schema):
    """Map row_id -> group label. spec: a feature name, or 'missing:<feature>'."""
    rows = local.drop_duplicates("row_id").set_index("row_id")
    if spec.startswith("missing:"):
        f = spec.split(":", 1)[1]
        col = _find_col(rows, f)
        x = pd.to_numeric(rows[col], errors="coerce")
        miss = x.isna()
        if f in schema.get("zero_as_missing", []) or col[4:] in schema.get("zero_as_missing", []):
            miss |= x == 0
        return miss.map({True: f"{f} missing", False: f"{f} measured"}), f"{f} recorded"
    col = _find_col(rows, spec)
    return rows[col].astype(str), spec


def _find_col(rows, f):
    cands = [c for c in rows.columns if c.startswith("raw_") and c[4:].lower() == f.lower()]
    if not cands:
        raise SystemExit(f"Column raw_{f} not in local_attributions.csv. Available: "
                         + ", ".join(c[4:] for c in rows.columns if c.startswith("raw_")))
    return cands[0]


def subgroup_table(preds, groups, k_folds, n_boot, rng):
    """Sensitivity / specificity / AUROC per group for every model.
    Point estimates average every (repeat, seed) pass; CIs bootstrap patients in the first pass."""
    preds = preds.copy()
    preds["grp"] = preds.row_id.map(groups)
    preds["repeat"] = preds.fold // k_folds if k_folds else 0
    out = []
    levels = sorted(preds.grp.dropna().unique())
    for v, dv in preds.groupby("variant"):
        passes = list(dv.groupby(["repeat", "seed"]))
        for g in levels:
            vals = []
            for _, d in passes:
                dg = d[d.grp == g]
                yh = (dg.p >= dg.thr).astype(int).to_numpy()
                s, sp = sens_spec(dg.y.to_numpy(), yh)
                auc = roc_auc_score(dg.y, dg.p) if dg.y.nunique() == 2 else np.nan
                vals.append((s, sp, auc, (yh == dg.y.to_numpy()).mean()))
            vals = np.array(vals, float)
            d0 = passes[0][1]
            dg = d0[d0.grp == g]
            y = dg.y.to_numpy()
            yh = (dg.p >= dg.thr).astype(int).to_numpy()
            npos, nneg = int((y == 1).sum()), int((y == 0).sum())
            s_lo, s_hi = wilson(int(((yh == 1) & (y == 1)).sum()), npos)
            p_lo, p_hi = wilson(int(((yh == 0) & (y == 0)).sum()), nneg)
            out.append({"variant": v, "group": g, "n": len(dg), "n_pos": npos, "n_neg": nneg,
                        "prevalence": y.mean(), "sens": np.nanmean(vals[:, 0]), "sens_ci95": f"{s_lo:.2f}-{s_hi:.2f}",
                        "spec": np.nanmean(vals[:, 1]), "spec_ci95": f"{p_lo:.2f}-{p_hi:.2f}",
                        "auroc": np.nanmean(vals[:, 2]), "acc": np.nanmean(vals[:, 3]), "passes": len(passes)})
    tab = pd.DataFrame(out)
    # bootstrap CI of the sensitivity gap between the first two groups, per model (first pass)
    gaps = []
    if len(levels) == 2:
        a, b = levels
        for v, dv in preds.groupby("variant"):
            d0 = list(dv.groupby(["repeat", "seed"]))[0][1].reset_index(drop=True)
            yh = (d0.p >= d0.thr).astype(int).to_numpy()
            y, gr = d0.y.to_numpy(), d0.grp.to_numpy()

            def gap(idx):
                ss = []
                for g in (a, b):
                    m = (gr[idx] == g) & (y[idx] == 1)
                    ss.append((yh[idx][m] == 1).mean() if m.any() else np.nan)
                return ss[0] - ss[1]
            point = gap(np.arange(len(y)))
            boots = [gap(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            gaps.append({"variant": v, "gap": f"sens({a}) - sens({b})", "value": point,
                         "ci95_lo": lo, "ci95_hi": hi})
    return tab, pd.DataFrame(gaps)


# ---------------------------------------------------------------------------- main
def run_folder(out, margin, group_cols, n_boot, metrics):
    perf = pd.read_csv(f"{out}/performance.csv")
    info = json.load(open(f"{out}/run_info.json")) if os.path.exists(f"{out}/run_info.json") else {}
    schema = json.load(open(f"{out}/schema.json")) if os.path.exists(f"{out}/schema.json") else {}
    rargs = info.get("args", {})
    site = bool(info.get("site_folds"))
    k = None if site else int(rargs.get("folds", 5))
    n_rows = info.get("data", {}).get("rows")
    preds = pd.read_csv(f"{out}/predictions.csv") if os.path.exists(f"{out}/predictions.csv") else None

    # test / train size ratio per fold
    if preds is not None and n_rows:
        n_te = preds[preds.variant == preds.variant.iloc[0]].groupby("fold").row_id.nunique()
        ratio = float((n_te / (n_rows - n_te)).mean())
    else:
        ratio = 1.0 / (k - 1) if k else 0.25
    md = [f"# Extra statistics: `{out}`", "",
          f"Margin for equivalence: +-{margin} AUROC (fixed before looking at results). "
          f"Seeds are averaged within each fold; tests use the {perf.fold.nunique()} folds with the corrected "
          f"resampled t-test (test/train ratio {ratio:.3f}). Positive difference = first model better "
          "(for Brier and ECE, lower is better, so a positive difference means the first model is worse).", ""]

    rows = []
    present = set(perf.variant)
    for metric in metrics:
        if metric not in perf:
            continue
        for a, b in PAIRS:
            if a not in present or b not in present:
                continue
            A, B = fold_means(perf, a, metric), fold_means(perf, b, metric)
            idx = A.index.intersection(B.index)
            r = corrected_test((A[idx] - B[idx]).to_numpy(), ratio, margin if metric == "auroc" else margin)
            rows.append({"metric": metric, "a": a, "b": b, **r})
    tests = pd.DataFrame(rows)
    tests.to_csv(f"{out}/stats_tests.csv", index=False)
    md.append("## Paired comparisons")
    md.append("| Metric | Comparison | Mean diff | 90% CI | Corrected-t p | TOST p | Verdict |")
    md.append("|---|---|---|---|---|---|---|")
    for _, r in tests.iterrows():
        md.append(f"| {r.metric} | {LABEL[r.a]} - {LABEL[r.b]} | {r.mean_diff:+.4f} | "
                  f"[{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | {r.p_corrected_t:.3f} | {r.p_tost:.3f} | "
                  f"{verdict(r, margin) if r.metric == 'auroc' else ('different' if r.p_corrected_t < 0.05 else 'no evidence of difference')} |")
    md.append("")

    # training time (sustainability evidence)
    if "train_s" in perf:
        t = perf.groupby("variant").train_s.agg(["mean", "std"])
        md.append("## Training time per model (s)")
        md += [f"- {LABEL.get(v, v)}: {t.loc[v, 'mean']:.2f} +- {t.loc[v, 'std']:.2f}" for v in t.index]
        e = info.get("energy")
        if e:
            md.append(f"- Whole run energy: {e}")
        md.append("")

    # subgroups
    local_path = f"{out}/local_attributions.csv"
    if preds is not None and os.path.exists(local_path) and group_cols:
        local = pd.read_csv(local_path, usecols=lambda c: c == "row_id" or c.startswith("raw_"))
        rng = np.random.default_rng(0)
        if not {"logreg", "random_forest"} & set(preds.variant):
            md.append("> Baseline predictions are not in predictions.csv (results from the original script). "
                      "Re-run with gqa_any_data_v2.py to compare subgroups against logistic regression.\n")
        allsub = []
        for spec in group_cols:
            try:
                groups, name = group_series(local, spec, schema)
            except SystemExit as e:
                md.append(f"> Subgroup `{spec}` skipped: {e}\n")
                continue
            tab, gaps = subgroup_table(preds, groups, k, n_boot, rng)
            tab.insert(0, "grouping", name)
            allsub.append(tab)
            md.append(f"## Subgroups by {name}")
            md.append("| Model | Group | n | Prevalence | Sensitivity (95% CI) | Specificity (95% CI) | AUROC |")
            md.append("|---|---|---|---|---|---|---|")
            for _, r in tab.iterrows():
                md.append(f"| {LABEL.get(r.variant, r.variant)} | {r.group} | {r.n} | {r.prevalence:.2f} | "
                          f"{r.sens:.2f} ({r.sens_ci95}) | {r.spec:.2f} ({r.spec_ci95}) | {r.auroc:.3f} |")
            if len(gaps):
                md.append("")
                md += [f"- {LABEL.get(g.variant, g.variant)}: {g.gap} = {g.value:+.2f} "
                       f"(bootstrap 95% CI {g.ci95_lo:+.2f} to {g.ci95_hi:+.2f})" for _, g in gaps.iterrows()]
                md.append("If the gap is similar for logistic regression and the neural models, it is a property "
                          "of the data (different prevalence and presentation), not of the quantum circuit.")
            md.append("")
        if allsub:
            pd.concat(allsub).to_csv(f"{out}/stats_subgroups.csv", index=False)

    # learning curve
    lc_path = f"{out}/learning_curve.csv"
    if os.path.exists(lc_path):
        lc = pd.read_csv(lc_path)
        if lc.train_frac.nunique() > 1:
            rows = []
            for fr, g in lc.groupby("train_frac"):
                n_tr = g.n_train.mean()
                n_test = n_rows * ratio / (1 + ratio) if n_rows else None   # test rows per fold
                rr = (n_test / n_tr) if n_test else ratio                    # smaller training set
                for a, b in [("hybrid", "twin"), ("hybrid", "logreg"), ("twin", "logreg")]:
                    if a not in set(g.variant) or b not in set(g.variant):
                        continue
                    A, B = g[g.variant == a].groupby("fold").auroc.mean(), g[g.variant == b].groupby("fold").auroc.mean()
                    idx = A.index.intersection(B.index)
                    res = corrected_test((A[idx] - B[idx]).to_numpy(), rr, margin)
                    rows.append({"train_frac": fr, "n_train": n_tr, "a": a, "b": b, **res})
            lct = pd.DataFrame(rows)
            lct.to_csv(f"{out}/stats_learning_curve.csv", index=False)
            md.append("## Small-data regime (learning curve)")
            md.append("| Training share | n train | Comparison | Mean diff | 90% CI | Verdict |")
            md.append("|---|---|---|---|---|---|")
            for _, r in lct.iterrows():
                md.append(f"| {r.train_frac:.0%} | {r.n_train:.0f} | {LABEL[r.a]} - {LABEL[r.b]} | "
                          f"{r.mean_diff:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | {verdict(r, margin)} |")
            md.append("")

    with open(f"{out}/stats_summary.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print(f"\n[stats] wrote {out}/stats_summary.md, stats_tests.csv"
          + (", stats_subgroups.csv" if os.path.exists(f"{out}/stats_subgroups.csv") else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", nargs="+", default=["results"], help="one or more results folders")
    ap.add_argument("--margin", type=float, default=0.02, help="equivalence margin in AUROC")
    ap.add_argument("--group_cols", default="auto",
                    help="comma list of features for subgroups; 'missing:<feature>' groups by missing status; "
                         "auto = a sex column if present plus missing status of flagged features")
    ap.add_argument("--metrics", default="auroc,brier,ece")
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    for out in a.out:
        gc = a.group_cols
        if gc == "auto":
            schema = json.load(open(f"{out}/schema.json")) if os.path.exists(f"{out}/schema.json") else {}
            feats = schema.get("features", [])
            gc = [f for f in feats if f.lower() in ("sex", "gender")]
            gc += [f"missing:{f}" for f in schema.get("missing_flag", [])]
            # skip missing-status groups too small to say anything (e.g. one patient with RestingBP = 0)
            if os.path.exists(f"{out}/local_attributions.csv"):
                loc = pd.read_csv(f"{out}/local_attributions.csv",
                                  usecols=lambda c: c == "row_id" or c.startswith("raw_"))
                keep = []
                for g in gc:
                    if g.startswith("missing:"):
                        try:
                            s, _ = group_series(loc, g, schema)
                        except SystemExit:
                            continue
                        if s.value_counts().min() < 10 or s.nunique() < 2:
                            print(f"[stats] skipping subgroup {g}: fewer than 10 rows in one group")
                            continue
                    keep.append(g)
                gc = keep
        else:
            gc = [g.strip() for g in gc.split(",") if g.strip()]
        run_folder(out, a.margin, gc, a.n_boot, [m.strip() for m in a.metrics.split(",")])


if __name__ == "__main__":
    main()
