"""
Shared helpers for the extra GQA-Net experiments (tests 1, 2, 3 and 5).

Data loading, schema, preprocessing and folds come from gqa_any_data_v2.py, so every extra test
uses exactly the same cleaning, encoding and 5-fold x 2 splits (shuffle seed 42) as the thesis.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

import gqa_any_data_v2 as G


def load(data_args):
    """data_args: list of gqa_any_data_v2 command-line options, e.g.
    ['--data', 'heart.csv', '--preset', 'heart_fedesoriano']. Returns (df, y, gargs, info)."""
    gargs = G.parse_args(data_args)
    df_raw, name, uci_targets = G.read_table(gargs)
    df, y, schema, info = G.build_schema(df_raw, gargs, name, uci_targets)
    G.set_schema(schema)
    df = df.reset_index(drop=True)
    print(f"[data] {name}: {len(df)} rows after cleaning, {len(G.FEATURES)} features, "
          f"{info['class_balance']} (duplicates found: {info['duplicates_found']})")
    return df, np.asarray(y), gargs, info


def thesis_folds(df, y, folds=5, repeats=2):
    """Identical to the thesis: RepeatedStratifiedKFold(5, 2, random_state=42)."""
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=42).split(df, y))


def encode(df, train_idx, test_idx):
    """Fit preprocessing on the training rows only (leakage-free) and transform both parts."""
    prep = G.Preprocessor().fit(df.iloc[train_idx])
    return prep.transform(df.iloc[train_idx]), prep.transform(df.iloc[test_idx]), prep


def encode_leaky(df):
    """Fit preprocessing on ALL rows (the leaky shortcut used by many papers)."""
    prep = G.Preprocessor().fit(df)
    return prep.transform(df), prep


def corrected_test(d, ratio):
    """Corrected resampled t-test (Nadeau & Bengio 2003). Returns mean, 95% CI and p."""
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
    if not np.isfinite(se) or se == 0:
        return d.mean(), np.nan, np.nan, np.nan
    t95 = stats.t.ppf(0.975, J - 1)
    p = 2 * stats.t.sf(abs(d.mean() / se), J - 1)
    return d.mean(), d.mean() - t95 * se, d.mean() + t95 * se, p


def smote(X, y, k=5, seed=0):
    """Plain SMOTE (Chawla et al. 2002): oversample the minority class to the size of the majority
    by interpolating between a minority point and one of its k nearest minority neighbours.
    Written out here so no extra package is needed."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y.astype(int), minlength=2)
    minority = int(np.argmin(counts))
    need = int(counts.max() - counts.min())
    if need == 0:
        return X, y
    Xm = X[y == minority]
    d = ((Xm[:, None, :] - Xm[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    i = rng.integers(0, len(Xm), need)
    j = nn[i, rng.integers(0, nn.shape[1], need)]
    lam = rng.random((need, 1))
    Xs = Xm[i] + lam * (Xm[j] - Xm[i])
    return np.vstack([X, Xs.astype(X.dtype)]), np.concatenate([y, np.full(need, minority)])


def write_md(path, lines):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {path}")
