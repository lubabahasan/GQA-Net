"""
GQA-Net twin study for ANY tabular binary-classification dataset:
hybrid quantum-classical model vs a parameter-matched classical twin, compared on
performance, on small-data behaviour (learning curve) and on explanations in the
ORIGINAL features.

Works with
  - CSV / TSV / TXT / Excel (.xlsx, .xls) / Parquet files      --data file.csv
  - any UCI dataset by id (needs `pip install ucimlrepo`)      --uci 519
  - built-in presets that fix target, groups, cleaning rules   --preset heart_failure_clinical
What it figures out by itself (all overridable)
  - target column (last column, or the UCI target) and the positive class
    (multi-class targets such as UCI heart "num" 0-4 become "> 0")
  - feature types: numeric / binary / categorical; ID-like and constant columns dropped
  - missing values ("?", blanks, NaN; optionally zeros) -> median + a missing-indicator column
  - feature groups = qubits: from a preset, a JSON file, or automatic correlation clustering;
    features not listed in a group file are attached to the group they correlate with most
  - decision threshold: 0.5, or the training prevalence for imbalanced data

Architecture (GQA-Net = Group-Qubit Attention Network)
  1. Feature attention over the ORIGINAL features (no PCA).
  2. Group projection: one angle per feature group -> one qubit per group.
  3. Middle block
       hybrid        : data re-uploading circuit, L layers, Rot + ring CNOT,
                       readout <Z_i> and <Z_i Z_i+1>
       hybrid_noent  : same circuit without CNOTs
       twin          : classical MLP G -> h -> 2G (tanh), h chosen to match the circuit's
                       trainable parameter count
  4. Linear head -> logit.
Everything except block 3 is identical, so differences are attributable to the middle block.

Protocol
  - Repeated stratified K-fold; ALL preprocessing fitted on the training fold only.
  - Several seeds per fold; model initialisation and training are seeded (reproducible).
  - Optional learning curve (--train_fractions): the same test folds, training on a
    stratified subsample of each training fold, to test whether the hybrid helps with little data.
  - Metrics: AUROC, AUPRC, accuracy, balanced accuracy, sensitivity, specificity, F1, MCC,
    Brier score, ECE.
  - Explanations: Integrated Gradients per original feature, optional KernelSHAP, attention;
    faithfulness (deletion), seed stability, hybrid-vs-twin agreement, group consistency
    (attention vs IG vs switching a qubit off), per-patient attributions, error profiles,
    missing-value artefact check, automated plain-language findings.

Examples
  python gqa_any_data.py --data heart.csv --preset heart_fedesoriano
  python gqa_any_data.py --uci 519 --preset heart_failure_clinical --train_fractions 0.1,0.25,0.5,1
  python gqa_any_data.py --data "Z-Alizadeh sani dataset.xlsx" --preset z_alizadeh_sani
  python gqa_any_data.py --data mydata.csv --target outcome --positive yes --n_groups 5
  python gqa_any_data.py --data mydata.csv --target outcome --groups my_groups.json
  python gqa_any_data.py --data mydata.csv --target outcome --fast          # smoke test
  python gqa_any_data.py --out results --report_only                        # rebuild report
  python gqa_any_data.py --data mydata.csv --target outcome --inspect       # show schema, no training
Group file format (JSON): {"Demographics": ["age", "sex"], "Labs": ["chol", "glucose"], ...}
Expected-direction file (JSON, optional): {"age": "+", "ejection_fraction": "-", "cp": ["4", "+"]}

Outputs (in --out): performance.csv, learning_curve.csv, importance.csv, faithfulness.csv,
  group_consistency.csv, predictions.csv, local_attributions.csv, circuit_*.json, schema.json,
  run_info.json, summary.json, xai_findings.md, report.pdf, figures/*.png and circuit_*.txt.
Requires: pennylane, torch, scikit-learn, scipy, pandas, numpy, matplotlib
  optional: openpyxl (Excel), ucimlrepo (--uci), pyarrow (Parquet), shap (--shap)
"""

import argparse
import itertools
import json
import os
import re
import textwrap
import time

import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from scipy.stats import kendalltau, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

# ----------------------------------------------------------------------------
# Presets: known datasets (names are matched case- and punctuation-insensitively)
# ----------------------------------------------------------------------------
PRESETS = {
    "heart_fedesoriano": {   # kaggle.com/datasets/fedesoriano/heart-failure-prediction
        "target": ["HeartDisease"], "outcome": "heart disease",
        "zero_as_missing": ["Cholesterol", "RestingBP"],
        "groups": {"Demographics": ["Age", "Sex"], "Symptoms": ["ChestPainType"],
                   "Metabolic_BP": ["RestingBP", "Cholesterol", "FastingBS"],
                   "Resting_ECG": ["RestingECG"],
                   "Exercise_test": ["MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]},
        "expected": {"Age": "+", "Oldpeak": "+", "MaxHR": "-", "RestingBP": "+", "Cholesterol": "+",
                     "Sex": ["M", "+"], "FastingBS": "+", "ExerciseAngina": ["Y", "+"],
                     "ChestPainType": ["ASY", "+"], "ST_Slope": ["Flat", "+"]}},
    "heart_failure_clinical": {   # UCI 519, Chicco & Jurman 2020
        "target": ["DEATH_EVENT"], "outcome": "death during follow-up",
        "drop": ["time"],         # follow-up time leaks the outcome
        "groups": {"Demographics": ["age", "sex", "smoking"],
                   "Comorbidities": ["anaemia", "diabetes", "high_blood_pressure"],
                   "Cardiac_function": ["ejection_fraction", "creatinine_phosphokinase"],
                   "Renal_electrolytes": ["serum_creatinine", "serum_sodium"],
                   "Blood": ["platelets"]},
        "expected": {"age": "+", "ejection_fraction": "-", "serum_creatinine": "+", "serum_sodium": "-"}},
    "z_alizadeh_sani": {   # UCI 412 (use only Cath as target; UCI 411 adds LAD/LCX/RCA -> dropped)
        "target": ["Cath"], "positive": "Cad", "outcome": "coronary artery disease",
        "drop": ["LAD", "LCX", "RCA"],
        "groups": {"Demographic": ["Age", "Weight", "Length", "Sex", "BMI", "DM", "HTN", "Current Smoker",
                                   "EX-Smoker", "FH", "Obesity", "CRF", "CVA", "Airway disease",
                                   "Thyroid Disease", "CHF", "DLP"],
                   "Symptom_exam": ["BP", "PR", "Edema", "Weak Peripheral Pulse", "Lung rales",
                                    "Systolic Murmur", "Diastolic Murmur", "Typical Chest Pain", "Dyspnea",
                                    "Function Class", "Atypical", "Nonanginal", "Exertional CP", "LowTH Ang"],
                   "ECG": ["Q Wave", "St Elevation", "St Depression", "Tinversion", "LVH",
                           "Poor R Progression", "BBB"],
                   "Lab_echo": ["FBS", "CR", "TG", "LDL", "HDL", "BUN", "ESR", "HB", "K", "Na", "WBC",
                                "Lymph", "Neut", "PLT", "EF-TTE", "Region RWMA", "VHD"]},
        "expected": {"Age": "+", "DM": "+", "HTN": "+", "Typical Chest Pain": "+", "EF-TTE": "-",
                     "Region RWMA": "+"}},
    "uci_heart": {   # UCI 45 (Cleveland / Hungarian / Swiss / VA, 14-attribute format) and UCI 145 Statlog
        "target": ["num", "heart-disease", "target", "condition"],
        "positive_rules": {"num": ">0", "heart-disease": "2"}, "outcome": "heart disease",
        "columns_if_no_header": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
                                 "oldpeak", "slope", "ca", "thal", "num"],
        "groups": {"Demographics": ["age", "sex"], "Symptoms": ["cp", "chest-pain"],
                   "Metabolic_BP": ["trestbps", "rest-bp", "chol", "serum-chol", "fbs", "fasting-blood-sugar"],
                   "Resting_ECG": ["restecg", "electrocardiographic"],
                   "Exercise_test": ["thalach", "max-heart-rate", "exang", "angina", "oldpeak", "slope"],
                   "Imaging": ["ca", "major-vessels", "thal"]},
        "expected": {"age": "+", "oldpeak": "+", "thalach": "-", "max-heart-rate": "-", "ca": "+",
                     "major-vessels": "+", "exang": "+", "angina": "+", "sex": "+"}},
}

POSITIVE_WORDS = {"1", "yes", "y", "true", "t", "positive", "pos", "present", "presence", "disease",
                  "abnormal", "cad", "death", "dead", "died", "event", "malignant", "m", "male", "case"}

# ----------------------------------------------------------------------------
# Data schema (filled at run time by set_schema; module-level names are used everywhere)
# ----------------------------------------------------------------------------
TARGET = None
FEATURES, NUMERIC, BINARY, CATEGORICAL = [], [], {}, {}
GROUPS, GROUP_NAMES, FEATURE_GROUP = {}, [], np.array([], dtype=int)
N_QUBITS = 0
EXPECTED_DIRECTION = {}
ZERO_MISSING, MISSING_FLAG = [], []     # features whose zeros mean missing / that get a missing flag
OUTCOME, UNIT = "outcome", "patients"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def set_schema(s):
    """Install a schema dict (see build_schema) as the module-level constants."""
    global TARGET, FEATURES, NUMERIC, BINARY, CATEGORICAL, GROUPS, GROUP_NAMES, FEATURE_GROUP, N_QUBITS
    global EXPECTED_DIRECTION, ZERO_MISSING, MISSING_FLAG, OUTCOME, UNIT
    TARGET = s["target"]
    FEATURES = list(s["features"])
    NUMERIC = list(s["numeric"])
    BINARY = dict(s["binary"])
    CATEGORICAL = {k: list(v) for k, v in s["categorical"].items()}
    GROUPS = {k: list(v) for k, v in s["groups"].items()}
    GROUP_NAMES = list(GROUPS)
    FEATURE_GROUP = np.array([next(gi for gi, fs in enumerate(GROUPS.values()) if f in fs) for f in FEATURES])
    N_QUBITS = len(GROUPS)
    EXPECTED_DIRECTION = dict(s.get("expected", {}))
    ZERO_MISSING = list(s.get("zero_as_missing", []))
    MISSING_FLAG = list(s.get("missing_flag", []))
    OUTCOME, UNIT = s.get("outcome", "outcome"), s.get("unit", "patients")


# ----------------------------------------------------------------------------
# Loading and schema inference
# ----------------------------------------------------------------------------
NA_VALUES = ["?", "", " ", "NA", "N/A", "na", "n/a", "NaN", "nan", "null", "NULL", "None", "-"]


def read_table(args):
    if args.uci is not None:
        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError:
            raise SystemExit("--uci needs the ucimlrepo package:  python -m pip install ucimlrepo")
        ds = fetch_ucirepo(id=int(args.uci))
        X, y = ds.data.features, ds.data.targets
        df = pd.concat([X, y], axis=1) if y is not None else X
        df = df.replace({v: np.nan for v in ["?"]})
        name = f"UCI {args.uci}: {ds.metadata.get('name', '') if hasattr(ds, 'metadata') else ''}"
        uci_targets = list(y.columns) if y is not None else []
        return df, name, uci_targets
    path = args.data
    if path is None:
        raise SystemExit("Give a data file with --data (or --csv), or a UCI id with --uci.")
    parts = [x.strip() for x in path.split(",")]
    if len(parts) > 1 and all(os.path.exists(x) for x in parts):     # several files -> one table
        frames = []
        for x in parts:
            a = argparse.Namespace(**{**vars(args), "data": x})
            d, _, _ = read_table(a)
            d["_source"] = os.path.splitext(os.path.basename(x))[0]
            frames.append(d)
        cols0 = list(frames[0].columns)
        if any(list(f.columns) != cols0 for f in frames[1:]):
            print("[data] warning: the files have different columns; missing ones become NaN")
        return pd.concat(frames, ignore_index=True), " + ".join(os.path.basename(x) for x in parts), []
    if not os.path.exists(path):
        raise SystemExit(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(path, sheet_name=args.sheet if args.sheet is not None else 0, na_values=NA_VALUES)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        sep = args.sep
        if sep is None:
            sep = "\t" if ext in (".tsv", ".tab") else None    # None -> sniff (comma, semicolon, ...)
        df = pd.read_csv(path, sep=sep, engine="python", na_values=NA_VALUES,
                         header=None if args.no_header else "infer")
        if args.no_header:
            names = [c.strip() for c in args.columns.split(",")] if args.columns else \
                PRESETS.get(args.preset or "", {}).get("columns_if_no_header")
            if names and len(names) == df.shape[1]:
                df.columns = names
            else:
                if names:
                    print(f"[data] {len(names)} column names given but the file has {df.shape[1]} columns")
                df.columns = [f"x{i}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed: \d+$")]
    for c in df.columns:                               # strip whitespace in text cells
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    return df, os.path.basename(path), []


def _resolve(names, columns):
    """Map user / preset column names onto the real columns (normalised match)."""
    lut = {norm(c): c for c in columns}
    out = []
    for n in names:
        if n in columns:
            out.append(n)
        elif norm(n) in lut:
            out.append(lut[norm(n)])
    return out


def _to_num(s):
    return pd.to_numeric(s, errors="coerce")


def _is_numeric_col(s):
    v = s.dropna()
    return len(v) > 0 and _to_num(v).notna().mean() > 0.98


def binarise_target(y_raw, rule=None):
    """Return (0/1 array, description). rule: a value, a comma list of values, or '>k'."""
    y = y_raw.copy()
    if y.isna().any():
        raise ValueError("target has missing values; those rows should have been removed")
    vals = sorted(y.astype(str).unique())
    if rule is not None:
        rule = str(rule).strip()
        if rule.startswith(">"):
            thr = float(rule[1:])
            return (_to_num(y) > thr).astype(int).to_numpy(), f"{y.name} {rule}"
        pos = {r.strip() for r in rule.split(",")}
        pos_n = {norm(p) for p in pos}
        yy = y.astype(str).map(lambda v: norm(v) in pos_n or norm(_clean_num(v)) in pos_n)
        if yy.sum() == 0:
            raise ValueError(f"--positive {rule!r} matches no target value; values are {vals}")
        return yy.astype(int).to_numpy(), f"{y.name} in {sorted(pos)}"
    if len(vals) == 2:
        num = _to_num(pd.Series(vals))
        if num.notna().all() and set(num) == {0.0, 1.0}:
            pos = vals[int(np.argmax(num))]
        else:
            hits = [v for v in vals if norm(v) in POSITIVE_WORDS]
            if len(hits) == 1:
                pos = hits[0]
            else:                                           # fall back to the minority class
                pos = y.astype(str).value_counts().idxmin()
                print(f"[target] positive class not obvious; using the minority class {pos!r}. "
                      "Set --positive to change it.")
        return (y.astype(str) == pos).astype(int).to_numpy(), f"{y.name} = {pos}"
    num = _to_num(y)
    if num.notna().all() and num.min() == 0:
        print(f"[target] {y.name} has {len(vals)} values {vals}; using '> 0' as positive "
              "(e.g. UCI heart 'num'). Set --positive to change it.")
        return (num > 0).astype(int).to_numpy(), f"{y.name} > 0"
    raise SystemExit(f"Target {y.name!r} has {len(vals)} classes {vals[:10]}. Say which count as positive, "
                     "e.g. --positive 2,3  or  --positive '>1'.")


def _clean_num(v):
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    except (TypeError, ValueError):
        return str(v)


def build_schema(df, args, data_name, uci_targets):
    """Infer target, feature types, missing handling and groups. Returns (clean df, y, schema, info)."""
    preset = PRESETS.get(args.preset, {}) if args.preset else {}
    if args.preset and args.preset not in PRESETS:
        raise SystemExit(f"Unknown preset {args.preset!r}. Choose from: {', '.join(PRESETS)}")
    cols = list(df.columns)
    # ---- target
    if args.target:
        t = _resolve([args.target], cols)
        if not t:
            raise SystemExit(f"Target {args.target!r} not found. Columns: {cols}")
        target = t[0]
    else:
        cand = _resolve(preset.get("target", []), cols) or _resolve(uci_targets, cols)
        target = cand[0] if cand else cols[-1]
        if not cand:
            print(f"[target] no --target given; using the last column {target!r}")
    n_raw = len(df)
    df = df[df[target].notna()].reset_index(drop=True)
    rule = args.positive
    if rule is None:
        pr = {norm(k): v for k, v in preset.get("positive_rules", {}).items()}
        rule = pr.get(norm(target), preset.get("positive"))
    y, target_desc = binarise_target(df[target], rule)
    # ---- drop columns
    drops = set(_resolve(preset.get("drop", []), cols))
    if args.drop:
        asked = [d.strip() for d in args.drop.split(",") if d.strip()]
        found = _resolve(asked, cols)
        miss = [a for a in asked if norm(a) not in {norm(f) for f in found}]
        if miss:
            print(f"[schema] --drop: not found {miss}")
        drops |= set(found)
    if args.preset == "z_alizadeh_sani":                    # keep only Cath as label
        drops |= {c for c in _resolve(["LAD", "LCX", "RCA"], cols) if c != target}
    feats, dropped = [], {}
    site = _resolve([args.site_col], cols)[0] if args.site_col and _resolve([args.site_col], cols) else None
    if args.site_col and site is None:
        raise SystemExit(f"--site_col {args.site_col!r} not found. Columns: {cols}")
    for c in cols:
        if c in ("_source", site) and c != target:
            dropped[c] = "site / source column (used for leave-one-site-out, not as a feature)"
            continue
        if c == target or c in drops:
            if c in drops:
                dropped[c] = "dropped (--drop / preset)"
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1:
            dropped[c] = "constant"
            continue
        if norm(c) in {"id", "index", "patientid", "subjectid", "recordid", "unnamed0", "rowid"}:
            dropped[c] = "ID column"
            continue
        if nun == len(df) and len(df) > 30 and not (_is_numeric_col(s) and (_to_num(s) % 1 != 0).any()):
            dropped[c] = "all values unique (looks like an ID)"
            continue
        if s.isna().mean() > args.max_missing:
            dropped[c] = f"{s.isna().mean():.0%} missing"
            continue
        feats.append(c)
    # ---- duplicates (after choosing columns)
    n_dup = int(df.duplicated(subset=feats + [target]).sum())
    if n_dup and not args.keep_duplicates:
        keep = ~df.duplicated(subset=feats + [target])
        df, y = df[keep].reset_index(drop=True), y[keep.to_numpy()]
    # ---- zero-as-missing
    zero_miss = _resolve(preset.get("zero_as_missing", []), feats)
    if args.zero_as_missing:
        zero_miss += [c for c in _resolve(args.zero_as_missing.split(","), feats) if c not in zero_miss]
    # ---- types
    force_cat = set(_resolve(args.categorical.split(","), feats)) if args.categorical else set()
    force_num = set(_resolve(args.numeric.split(","), feats)) if args.numeric else set()
    numeric, binary, categorical = [], {}, {}
    for c in feats:
        s = df[c]
        isnum = _is_numeric_col(s)
        vals = s.dropna()
        nun = vals.nunique()
        if c in force_num and isnum:
            numeric.append(c); continue
        if nun == 2 and not s.isna().any() and c not in force_cat:
            v = sorted(vals.astype(str).map(_clean_num).unique())
            if set(v) == {"0", "1"}:
                pos = "1"
            else:
                hits = [x for x in v if norm(x) in POSITIVE_WORDS]
                pos = hits[0] if len(hits) == 1 else v[-1]
            binary[c] = pos
            continue
        int_like = isnum and (_to_num(vals) % 1 == 0).all()
        if isnum and c not in force_cat and not (int_like and nun <= args.max_cat_levels):
            numeric.append(c); continue
        # categorical: keep the most frequent levels, the rest -> "Other"
        lv = vals.astype(str).map(_clean_num).value_counts()
        levels = list(lv.index[:args.max_levels])
        if len(lv) > args.max_levels:
            levels.append("Other")
        if s.isna().any():
            levels.append("NA")
        categorical[c] = levels
    for c in zero_miss:
        if c not in numeric:
            print(f"[schema] zero_as_missing ignored for non-numeric {c!r}")
    zero_miss = [c for c in zero_miss if c in numeric]
    miss_flag = [c for c in numeric if df[c].isna().any() or (c in zero_miss and (_to_num(df[c]) == 0).any())]
    # ---- groups
    groups, how = make_groups(df, feats, numeric, binary, categorical, preset, args)
    # ---- expected directions
    expected = {}
    raw_exp = dict(preset.get("expected", {}))
    if args.expected:
        raw_exp.update(json.load(open(args.expected)))
    for k, v in raw_exp.items():
        r = _resolve([k], feats)
        if r:
            expected[r[0]] = v
    schema = {"target": target, "target_rule": target_desc, "features": feats, "numeric": numeric,
              "binary": binary, "categorical": categorical, "groups": groups, "group_source": how,
              "expected": expected, "zero_as_missing": zero_miss, "missing_flag": miss_flag,
              "outcome": args.outcome_name or preset.get("outcome", f"{target_desc}"),
              "unit": args.unit, "dropped": dropped, "preset": args.preset, "site_col": site}
    n_pos = int(y.sum())
    info = {"file": data_name, "rows_raw": n_raw, "duplicates": n_dup if not args.keep_duplicates else 0,
            "duplicates_found": n_dup, "rows": len(df), "target": target_desc,
            "class_balance": {"positive": n_pos, "negative": int(len(y) - n_pos)},
            "minority_share": round(min(n_pos, len(y) - n_pos) / len(y), 3),
            "missing": {c: int(df[c].isna().sum()) for c in feats if df[c].isna().any()},
            "zero_as_missing": {c: int((_to_num(df[c]) == 0).sum()) for c in zero_miss},
            "n_features": len(feats), "n_columns_raw": len(cols)}
    return df, y, schema, info


def _codes(df, feats, numeric, binary, categorical):
    """Numeric codes for correlation-based grouping (unsupervised: the label is not used)."""
    out = {}
    for c in feats:
        if c in numeric:
            x = _to_num(df[c])
            out[c] = x.fillna(x.median())
        elif c in binary:
            out[c] = (df[c].astype(str).map(_clean_num) == binary[c]).astype(float)
        else:
            s = df[c].astype(str).map(_clean_num)
            freq = s.value_counts()
            out[c] = s.map({v: i for i, v in enumerate(freq.index)}).astype(float)
    return pd.DataFrame(out)


def make_groups(df, feats, numeric, binary, categorical, preset, args):
    C = _codes(df, feats, numeric, binary, categorical)
    R = C.corr(method="spearman").abs().fillna(0).to_numpy().copy()
    np.fill_diagonal(R, 1.0)
    idx = {f: i for i, f in enumerate(feats)}
    spec = None
    if args.groups:
        spec, how = json.load(open(args.groups)), f"file {os.path.basename(args.groups)}"
    elif preset.get("groups") and args.n_groups is None:
        spec, how = preset["groups"], f"preset {args.preset}"
    if spec is not None:
        groups, used = {}, set()
        for g, members in spec.items():
            m = [f for f in _resolve(members, feats) if f not in used]
            used |= set(m)
            if m:
                groups[str(g)] = m
        missing = [f for f in feats if f not in used]
        if missing:
            if args.unassigned == "other" or not groups:
                groups["Other"] = missing
                print(f"[groups] {len(missing)} features not in any group -> 'Other': {missing}")
            else:
                for f in missing:
                    best = max(groups, key=lambda g: np.mean([R[idx[f], idx[o]] for o in groups[g]]))
                    groups[best].append(f)
                    print(f"[groups] {f!r} not listed -> attached to {best!r} (highest mean |correlation|)")
        return groups, how
    # ---- automatic: hierarchical clustering on 1 - |Spearman|
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    k = args.n_groups or min(5, len(feats))
    k = max(1, min(k, len(feats)))
    if len(feats) == k:
        labels = np.arange(1, k + 1)
    else:
        D = squareform(1 - R, checks=False)
        labels = fcluster(linkage(D, method="average"), t=k, criterion="maxclust")
    groups = {}
    for lab in sorted(set(labels), key=lambda l: min(i for i, v in enumerate(labels) if v == l)):
        m = [f for f, l in zip(feats, labels) if l == lab]
        centre = max(m, key=lambda f: R[idx[f], [idx[o] for o in m]].sum())
        name = f"G{len(groups) + 1}_{re.sub(r'[^A-Za-z0-9]+', '', str(centre))[:12]}"
        groups[name] = m
    return groups, f"automatic (correlation clustering, {len(groups)} groups)"


class Preprocessor:
    """Fitted on the training fold only. Produces a column matrix plus the
    column -> original-feature map used to aggregate attributions."""

    def _numeric(self, df):
        d = pd.DataFrame({f: _to_num(df[f]) for f in NUMERIC}, index=df.index)
        zero = pd.DataFrame({f: (d[f] == 0) for f in ZERO_MISSING}, index=df.index)
        for f in ZERO_MISSING:
            d.loc[zero[f], f] = np.nan
        miss = d.isna()
        return d, miss

    def fit(self, df):
        d, _ = self._numeric(df)
        self.medians = d.median().fillna(0.0)
        d = d.fillna(self.medians)
        self.mean = d.mean()
        self.std = d.std().replace(0, 1.0).fillna(1.0)
        cols, owner, self.flag_col = [], [], {}
        for f in FEATURES:
            if f in NUMERIC:
                cols.append(f); owner.append(f)
                if f in MISSING_FLAG:
                    self.flag_col[f] = len(cols)
                    cols.append(f"{f}__missing"); owner.append(f)
            elif f in BINARY:
                cols.append(f); owner.append(f)
            else:
                for c in CATEGORICAL[f]:
                    cols.append(f"{f}={c}"); owner.append(f)
        self.columns, self.owner = cols, owner
        self.col_feature_idx = np.array([FEATURES.index(o) for o in owner])
        return self

    def transform(self, df):
        d, miss = self._numeric(df)
        d = d.fillna(self.medians)
        out = {}
        for f in FEATURES:
            if f in NUMERIC:
                out[f] = (d[f] - self.mean[f]) / self.std[f]
                if f in MISSING_FLAG:
                    out[f"{f}__missing"] = miss[f].astype(float)
            elif f in BINARY:
                out[f] = (df[f].astype(str).map(_clean_num) == BINARY[f]).astype(float)
            else:
                s = df[f].astype(str).map(_clean_num)
                s = s.where(df[f].notna(), "NA")
                known = set(CATEGORICAL[f]) - {"Other", "NA"}
                if "Other" in CATEGORICAL[f]:
                    s = s.where(s.isin(known) | (s == "NA"), "Other")
                for c in CATEGORICAL[f]:
                    out[f"{f}={c}"] = (s == c).astype(float)
        return pd.DataFrame(out, index=df.index)[self.columns].to_numpy(dtype=np.float32)



# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def make_qlayer(n_layers, entangle, noise=0.0):
    """noise > 0: density-matrix simulation with a depolarizing channel of strength `noise`
    on every qubit after each layer (a simple model of NISQ gate noise)."""
    dev = qml.device("default.mixed" if noise > 0 else "default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for l in range(n_layers):
            for q in range(N_QUBITS):                      # data re-uploading
                qml.RY(inputs[..., q], wires=q)
            for q in range(N_QUBITS):
                qml.Rot(weights[l, q, 0], weights[l, q, 1], weights[l, q, 2], wires=q)
            if entangle:
                for q in range(N_QUBITS):
                    qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
            if noise > 0:
                for q in range(N_QUBITS):
                    qml.DepolarizingChannel(noise, wires=q)
        z = [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]
        zz = [qml.expval(qml.PauliZ(q) @ qml.PauliZ((q + 1) % N_QUBITS)) for q in range(N_QUBITS)]
        return z + zz

    return qml.qnn.TorchLayer(circuit, {"weights": (n_layers, N_QUBITS, 3)})


def matched_hidden(target_params, d_in=None, d_out=None):
    """Hidden width h for MLP d_in -> h -> d_out whose parameter count is closest."""
    d_in = N_QUBITS if d_in is None else d_in
    d_out = 2 * N_QUBITS if d_out is None else d_out
    best = min(range(1, 64), key=lambda h: abs((d_in * h + h + h * d_out + d_out) - target_params))
    return best, d_in * best + best + best * d_out + d_out


class GQANet(nn.Module):
    def __init__(self, n_cols, col_feature_idx, col_group_idx, middle="hybrid",
                 n_layers=3, attention=True, bound_angles=False, noise=0.0):
        super().__init__()
        self.n_features = len(FEATURES)
        self.attention = attention
        self.bound_angles = bound_angles
        self.register_buffer("col_feat", torch.tensor(col_feature_idx, dtype=torch.long))
        mask = torch.zeros(N_QUBITS, n_cols)
        mask[torch.tensor(col_group_idx), torch.arange(n_cols)] = 1.0
        self.register_buffer("group_mask", mask)
        if attention:
            self.att = nn.Sequential(nn.Linear(n_cols, 16), nn.Tanh(), nn.Linear(16, self.n_features))
        self.proj_w = nn.Parameter(torch.randn(N_QUBITS, n_cols) * 0.3)
        self.proj_b = nn.Parameter(torch.zeros(N_QUBITS))
        q_params = n_layers * N_QUBITS * 3
        if middle in ("hybrid", "hybrid_noent"):
            self.middle = make_qlayer(n_layers, entangle=(middle == "hybrid"), noise=noise)
            self.middle_params = q_params
        elif middle == "twin":
            h, p = matched_hidden(q_params)
            self.middle = nn.Sequential(nn.Linear(N_QUBITS, h), nn.Tanh(),
                                        nn.Linear(h, 2 * N_QUBITS), nn.Tanh())
            self.middle_params = p
        else:
            raise ValueError(middle)
        self.head = nn.Linear(2 * N_QUBITS, 1)

    def feature_attention(self, x):
        if not self.attention:
            return torch.full((x.shape[0], self.n_features), 1.0 / self.n_features, device=x.device)
        return torch.softmax(self.att(x), dim=-1)

    def group_angles(self, x):
        """Per-group angles fed to the middle block (one per qubit / group unit)."""
        a = self.feature_attention(x)                          # (B, n_features)
        col_w = a[:, self.col_feat] * self.n_features          # mean weight 1
        xa = x * col_w
        angles = xa @ (self.proj_w * self.group_mask).T + self.proj_b   # (B, n_groups)
        if self.bound_angles:
            angles = np.pi * torch.tanh(angles)
        return angles, a

    def forward(self, x, return_attention=False, ablate_group=None, fill_value=None):
        """ablate_group: index of a qubit / group unit whose input angle is replaced by
        fill_value (the training-mean angle), i.e. that qubit's input is switched off."""
        angles, a = self.group_angles(x)
        if ablate_group is not None:
            angles = angles.clone()
            angles[:, ablate_group] = fill_value
        m = self.middle(angles).to(x.dtype)
        logit = self.head(m).squeeze(-1)
        return (logit, a) if return_attention else logit


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Training and metrics
# ----------------------------------------------------------------------------
def ece_score(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tp, tn = ((yh == 1) & (y == 1)).sum(), ((yh == 0) & (y == 0)).sum()
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "acc": accuracy_score(y, yh), "bal_acc": balanced_accuracy_score(y, yh),
            "sens": tp / max(1, (y == 1).sum()), "spec": tn / max(1, (y == 0).sum()),
            "f1": f1_score(y, yh, zero_division=0), "mcc": matthews_corrcoef(y, yh),
            "brier": brier_score_loss(y, p), "ece": ece_score(y, p), "thr": thr}


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)


def predict(model, X, batch=256):
    model.eval()
    with torch.no_grad():
        out = [torch.sigmoid(model(torch.tensor(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_model(model, X, y, seed, epochs, lr, batch, val_frac=0.15):
    """Adam + early-stopping on a stratified validation split (best validation AUROC).
    With very small training sets (fewer than 8 of a class) no split is made and the
    last epoch is kept."""
    set_seed(seed)
    counts = np.bincount(y.astype(int), minlength=2)
    use_val = counts.min() >= 8
    if use_val:
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=val_frac, stratify=y, random_state=seed)
    else:
        Xtr, ytr = X, y
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        if use_val:
            val_auc = roc_auc_score(yva, predict(model, Xva))
            if val_auc > best:
                best = val_auc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------
# Explanations
# ----------------------------------------------------------------------------
def integrated_gradients(model, X, baseline, col_feat, steps=32, return_cols=False):
    """IG in column space, summed to the original features. Returns (N, n_features)
    (and the column-level (N, n_cols) attributions when return_cols=True)."""
    model.eval()
    x = torch.tensor(X)
    b = torch.tensor(baseline).expand_as(x)
    total = torch.zeros_like(x)
    for alpha in torch.linspace(1.0 / steps, 1.0, steps):
        xs = (b + alpha * (x - b)).clone().requires_grad_(True)
        out = model(xs).sum()
        g, = torch.autograd.grad(out, xs)
        total += g
    ig_cols = ((x - b) * total / steps).detach().numpy()
    ig = np.zeros((len(X), len(FEATURES)))
    for c, f in enumerate(col_feat):
        ig[:, f] += ig_cols[:, c]
    return (ig, ig_cols) if return_cols else ig


def kernel_shap(model, Xbg, Xexp, col_feat, nsamples=200):
    import shap
    f = lambda Z: predict(model, Z.astype(np.float32))
    bg = shap.kmeans(Xbg, 20)
    sv = shap.KernelExplainer(f, bg).shap_values(Xexp, nsamples=nsamples, silent=True)
    out = np.zeros((len(Xexp), len(FEATURES)))
    for c, fi in enumerate(col_feat):
        out[:, fi] += sv[:, c]
    return out


def mean_attention(model, X):
    model.eval()
    with torch.no_grad():
        _, a = model(torch.tensor(X), return_attention=True)
    return a.numpy().mean(0)


def deletion_curve(model, X, y, attr, baseline, col_feat, ks=(1, 2, 3, 4, 5), n_random=5, seed=0):
    ks = [k for k in ks if k < len(FEATURES)] or [1]
    """AUROC after replacing each sample's top-k features (by |attr|) with the baseline,
    versus replacing k random features. Bigger drop for top-k = more faithful."""
    rng = np.random.default_rng(seed)
    base_auc = roc_auc_score(y, predict(model, X))
    order = np.argsort(-np.abs(attr), axis=1)
    res = {}
    for k in ks:
        Xt = X.copy()
        for i in range(len(X)):
            cols = np.isin(col_feat, order[i, :k])
            Xt[i, cols] = baseline[cols]
        top = base_auc - roc_auc_score(y, predict(model, Xt))
        rnd = []
        for _ in range(n_random):
            Xr = X.copy()
            for i in range(len(X)):
                cols = np.isin(col_feat, rng.choice(len(FEATURES), k, replace=False))
                Xr[i, cols] = baseline[cols]
            rnd.append(base_auc - roc_auc_score(y, predict(model, Xr)))
        res[k] = (top, float(np.mean(rnd)))
    return res


def to_groups(feature_vec):
    """Sum a per-feature vector into the feature groups (qubits)."""
    out = np.zeros(N_QUBITS)
    for fi, g in enumerate(FEATURE_GROUP):
        out[g] += feature_vec[fi]
    return out


def group_consistency(model, Xtr, Xte, yte, ig, attention_on):
    """Group importance measured three independent ways:
       (1) attention weights summed per group,
       (2) |integrated gradients| summed per group,
       (3) AUROC drop when one qubit's input angle is replaced by its training mean.
    Returns the three normalised group vectors and their pairwise rank agreement."""
    model.eval()
    with torch.no_grad():
        train_angles, _ = model.group_angles(torch.tensor(Xtr))
        fill = train_angles.mean(0)
        base_auc = roc_auc_score(yte, predict(model, Xte))
        drops = np.zeros(N_QUBITS)
        xt = torch.tensor(Xte)
        for g in range(N_QUBITS):
            p = torch.sigmoid(model(xt, ablate_group=g, fill_value=fill[g])).numpy()
            drops[g] = base_auc - roc_auc_score(yte, p)
    abl = np.clip(drops, 0, None)
    abl = abl / (abl.sum() + 1e-12)
    ig_g = to_groups(np.abs(ig).mean(0)); ig_g = ig_g / (ig_g.sum() + 1e-12)
    att_g = to_groups(mean_attention(model, Xte)) if attention_on else np.full(N_QUBITS, np.nan)

    def agree(a, b):
        if np.isnan(a).any() or np.isnan(b).any() or np.std(a) == 0 or np.std(b) == 0:
            return np.nan, np.nan, np.nan
        return spearmanr(a, b)[0], kendalltau(a, b)[0], float(np.argmax(a) == np.argmax(b))

    res = {}
    for name, (a, b) in {"att_vs_ig": (att_g, ig_g), "att_vs_ablation": (att_g, abl),
                         "ig_vs_ablation": (ig_g, abl)}.items():
        s, k, t1 = agree(a, b)
        res.update({f"{name}_spearman": s, f"{name}_kendall": k, f"{name}_top1_match": t1})
    for g, gname in enumerate(GROUP_NAMES):
        res[f"ATT_{gname}"] = att_g[g]
        res[f"IG_{gname}"] = ig_g[g]
        res[f"ABL_{gname}"] = abl[g]
        res[f"ABL_raw_auroc_drop_{gname}"] = drops[g]
    return res


def jaccard_topk(a, b, k=3):
    A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


# ----------------------------------------------------------------------------
# PDF report
# ----------------------------------------------------------------------------
NEURAL = ["hybrid", "hybrid_noent", "twin"]
ALL_MODELS = NEURAL + ["logreg", "random_forest"]
LABEL = {"hybrid": "Hybrid (quantum)", "hybrid_noent": "Hybrid, no entanglement",
         "twin": "Classical twin", "logreg": "Logistic regression", "random_forest": "Random forest"}
# Validated categorical slots (blue, orange, aqua); classical references in neutral grays.
COLOR = {"hybrid": "#257de0", "hybrid_noent": "#f47230", "twin": "#00b894",
         "logreg": "#8c8c8c", "random_forest": "#b3b3b3"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def _page(pdf, fig, note=None):
    if note:
        fig.text(0.06, 0.025, note, fontsize=8.5, color=INK2, wrap=True)
    pdf.savefig(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _dot_panel(ax, perf, metric, models, title, lower_better=False):
    """Every fold x seed run as a dot, mean ± SD as a bar-free error mark."""
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        vals = perf.loc[perf.variant == m, metric].dropna().to_numpy()
        if len(vals) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=22, color=COLOR[m],
                   alpha=0.55, edgecolor="white", linewidth=0.6, zorder=3)
        ax.errorbar(i + 0.28, vals.mean(), yerr=vals.std(), fmt="o", color=INK, ms=6,
                    capsize=4, lw=1.5, zorder=4)
        ax.text(i + 0.36, vals.mean(), f"{vals.mean():.3f}", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(models)))
    import textwrap
    ax.set_xticklabels([textwrap.fill(LABEL[m], 12) for m in models], fontsize=8)
    ax.set_xlim(-0.5, len(models) - 0.2)
    ax.set_title(title + ("  (lower is better)" if lower_better else ""), loc="left")


# ----------------------------------------------------------------------------
# Circuit snapshot and drawings
# ----------------------------------------------------------------------------
def save_circuit_snapshot(model, Xte, yte, p, raw_df, variant, args):
    """Store the trained circuit weights and the input angles of one example patient
    (fold 0, seed 0) so the report can draw the circuit with real numbers."""
    model.eval()
    with torch.no_grad():
        angles, _ = model.group_angles(torch.tensor(Xte))
    i = int(np.argmax(p * (yte == 1))) if (yte == 1).any() else 0
    w = model.middle.weights.detach().numpy() if hasattr(model.middle, "weights") else None
    snap = {"variant": variant, "layers": args.layers, "entangle": variant == "hybrid",
            "weights": None if w is None else w.tolist(),
            "example_angles": angles[i].numpy().tolist(),
            "example_patient": {k: (v.item() if hasattr(v, "item") else v)
                                for k, v in raw_df.iloc[i][FEATURES + [TARGET]].items()},
            "example_risk": float(p[i])}
    with open(f"{args.out}/circuit_{variant}.json", "w") as fh:
        json.dump(snap, fh, indent=2, default=str)


def draw_circuit(n_layers, entangle, weights=None, angles=None, decimals=None, title=""):
    """Draw the re-uploading circuit with one labelled wire per feature group."""
    import matplotlib.pyplot as plt
    wires = [f"q{i}" for i in range(N_QUBITS)]
    dev = qml.device("default.qubit", wires=wires)
    if weights is None:
        weights = np.zeros((n_layers, N_QUBITS, 3))
    if angles is None:
        angles = np.zeros(N_QUBITS)
    weights, angles = np.asarray(weights, float), np.asarray(angles, float)

    @qml.qnode(dev)
    def circ(a, w):
        for l in range(n_layers):
            for q in range(N_QUBITS):
                qml.RY(a[q], wires=wires[q])
            for q in range(N_QUBITS):
                qml.Rot(w[l, q, 0], w[l, q, 1], w[l, q, 2], wires=wires[q])
            if entangle:
                for q in range(N_QUBITS):
                    qml.CNOT(wires=[wires[q], wires[(q + 1) % N_QUBITS]])
            if l < n_layers - 1:
                qml.Barrier(wires=wires)
        return ([qml.expval(qml.PauliZ(wires[q])) for q in range(N_QUBITS)] +
                [qml.expval(qml.PauliZ(wires[q]) @ qml.PauliZ(wires[(q + 1) % N_QUBITS]))
                 for q in range(N_QUBITS)])

    fig, ax = qml.draw_mpl(circ, decimals=decimals, style="black_white")(angles, weights)
    x0, x1 = ax.get_xlim()
    names = [g.replace("_", " ")[:18] for g in GROUP_NAMES]
    pad = 0.13 * max(len(n) for n in names) + 0.4
    ax.set_xlim(x0 - pad, x1)          # room for the group names left of the q-labels
    for i, n in enumerate(names):
        ax.text(x0 - 0.15, i, n, ha="right", va="center", fontsize=11, color=INK2)
    w_in, h_in = fig.get_size_inches()
    fig.set_size_inches(max(w_in, 11), max(h_in, 4.5))
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=13, weight="bold")
    text = qml.draw(circ, decimals=decimals)(angles, weights)
    return fig, text


def draw_architecture(params_total=None, middle_params=None, twin_middle=None, n_cols=None):
    """Block diagram of GQA-Net and its classical twin."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    linewidth=1.5, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=10, weight="bold")
        ax.text(x + w / 2, y + h - 8.2, body, ha="center", va="top", fontsize=8.2, color=INK, linespacing=1.4)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.5})

    y0, h = 52, 34
    import textwrap
    G, F = N_QUBITS, len(FEATURES)
    box(1, y0, 15, h, "1. Inputs", f"{F} original features\n" + (f"({n_cols} columns after\nencoding;\nno PCA)" if n_cols else "(no PCA)"))
    box(19.5, y0, 15, h, "2. Feature attention", f"small network ->\nsoftmax weight per\nfeature ({F})\n\nintrinsic, readable\nexplanation")
    box(38, y0, 15, h, "3. Group projection", f"one learned angle per\nfeature group\n\n{G} groups -> {G} qubits")
    qtxt = f"{G} qubits, data\nre-uploading,\nRot + ring CNOT\nx layers"
    if middle_params:
        qtxt += f"\n\n{middle_params} trainable\nparameters"
    box(56.5, y0, 17, h, "4a. Quantum block", qtxt, edge=COLOR["hybrid"], fill="#eef5fd")
    box(77, y0, 9.5, h, "5. Readout", f"<Z_i> x{G}\n<Z_i Z_i+1> x{G}\n\n{2 * G} values\nin [-1, 1]")
    box(89.5, y0, 9.5, h, "6. Head", "linear ->\nprobability of\n" + textwrap.fill(OUTCOME, 12))
    for a, b in [(16.8, 19.2), (35.3, 37.7), (53.8, 56.2), (74.3, 76.7), (87.3, 89.2)]:
        arrow(a, b, y0 + h / 2)
    ttxt = f"MLP {G} -> h -> {2 * G} (tanh)\nsame inputs and outputs"
    if twin_middle:
        ttxt += f"\n{twin_middle} parameters"
    box(56.5, 30, 17, 16, "4b. Classical twin", ttxt, edge=COLOR["twin"], fill="#e8f8f4")
    ax.annotate("", xy=(65, 46.5), xytext=(65, 51.5),
                arrowprops={"arrowstyle": "<|-|>", "color": INK2, "lw": 1.2, "ls": "--"})
    ax.text(75, 40, "swapped in for the\nfair comparison", fontsize=8, color=INK2, va="center")
    rows = "\n".join(f"q{i}  {g.replace('_', ' ')[:16]:<16} " +
                     textwrap.shorten(", ".join(map(str, fs)) + f"  ({len(fs)})", 100, placeholder=" ...")
                     for i, (g, fs) in enumerate(GROUPS.items()))
    ax.text(1, 27, "Feature group -> qubit", fontsize=10, weight="bold", va="top")
    ax.text(1, 23, rows, fontsize=8.6 if G <= 6 else max(5.5, 8.6 - 0.35 * (G - 6)), va="top",
            family="monospace", linespacing=1.6 if G <= 6 else 1.3)
    note = "Everything except block 4 is identical in all variants (hybrid, hybrid without entanglement, twin)."
    if params_total:
        note += f" Total trainable parameters: hybrid {params_total}."
    ax.text(1, 4, note, fontsize=8.5, color=INK2)
    fig.suptitle("GQA-Net architecture (Group-Qubit Attention Network)", x=0.06, ha="left",
                 fontsize=15, weight="bold")
    return fig


# ----------------------------------------------------------------------------
# Explanation module: turns the numbers into plain-language findings
# ----------------------------------------------------------------------------
def _strength(t):
    return "strong" if t >= 0.6 else "moderate" if t >= 0.3 else "weak"


def _fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _raw_str(x):
    return x.map(lambda v: "NA" if pd.isna(v) else _clean_num(v))


def _present(f, x):
    """Numeric raw values with missing entries (NaN, or 0 for zero-as-missing features) removed mask."""
    xx = pd.to_numeric(x, errors="coerce")
    m = xx.notna()
    if f in ZERO_MISSING:
        m &= xx != 0
    return xx, m


def _thr(d):
    return d["thr"] if "thr" in d else 0.5


def feature_directions(local, variant):
    """Direction of each feature's effect from signed per-patient IG."""
    d = local[local.variant == variant]
    out = {}
    for f in FEATURES:
        x, a = d[f"raw_{f}"], d[f"IG_{f}"]
        if f in NUMERIC:
            xx, m = _present(f, x)
            rho = spearmanr(xx[m], a[m])[0] if m.sum() > 10 and xx[m].nunique() > 1 else np.nan
            out[f] = {"type": "numeric", "rho": rho,
                      "text": (f"higher {f} raises predicted risk" if rho > 0.3 else
                               f"higher {f} lowers predicted risk" if rho < -0.3 else
                               f"{f} has no consistent direction") + f" (rank corr. {rho:+.2f})"}
        else:
            means = a.groupby(_raw_str(x)).mean().sort_values()
            up, down = means.index[-1], means.index[0]
            out[f] = {"type": "categorical", "means": means.to_dict(), "up": up,
                      "text": f"{f} = {up} raises predicted risk ({means.iloc[-1]:+.3f}), "
                              f"{f} = {down} lowers it ({means.iloc[0]:+.3f})"}
    return out


def _plausibility(f, info):
    """True / False if the learned direction matches / contradicts the expected one; None if unknown."""
    exp = EXPECTED_DIRECTION.get(f)
    if exp is None:
        return None
    if info["type"] == "numeric":
        if not isinstance(exp, str) or np.isnan(info["rho"]) or abs(info["rho"]) <= 0.3:
            return None
        return (info["rho"] > 0) == (exp == "+")
    if isinstance(exp, str):                      # binary feature, "+" = the positive level raises risk
        if f not in BINARY:
            return None
        levels = list(info["means"])
        pos = BINARY[f]
        other = [l for l in levels if l != pos]
        target = pos if exp == "+" else (other[0] if other else None)
        return None if target is None else str(info["up"]) == str(target)
    cat, sign = exp
    if sign == "+":
        return norm(info["up"]) == norm(_clean_num(cat))
    return norm(min(info["means"], key=info["means"].get)) == norm(_clean_num(cat))


def _indicator_frame(local_rows):
    cols = {}
    for f in FEATURES:
        x = local_rows[f"raw_{f}"]
        if f in NUMERIC:
            xx, m = _present(f, x)
            if f in MISSING_FLAG:
                cols[f"{f} {'recorded as 0' if f in ZERO_MISSING else 'missing'}"] = (~m).astype(float)
            cols[f] = xx.where(m)
        elif f in BINARY:                         # one indicator is enough for a yes/no feature
            cols[f"{f} = {BINARY[f]}"] = (_raw_str(x) == BINARY[f]).astype(float)
        else:
            s = _raw_str(x)
            for c in sorted(s.unique()):
                cols[f"{f} = {c}"] = (s == c).astype(float)
    return pd.DataFrame(cols)


def error_profile(local, variant, seed=0):
    """Standardised differences between misclassified and correctly classified rows."""
    d = local[(local.variant == variant) & (local.seed == seed)].reset_index(drop=True)
    pred = (d.p >= _thr(d)).astype(int)
    ind = _indicator_frame(d)
    res = {}
    for name, err, ok in [("missed positives (false negatives vs true positives)",
                           (d.y == 1) & (pred == 0), (d.y == 1) & (pred == 1)),
                          ("false alarms (false positives vs true negatives)",
                           (d.y == 0) & (pred == 1), (d.y == 0) & (pred == 0))]:
        if err.sum() < 3 or ok.sum() < 3:
            continue
        a, b = ind[err], ind[ok]
        sd = np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
        smd = ((a.mean() - b.mean()) / sd).dropna()
        top = smd.reindex(smd.abs().sort_values(ascending=False).index)[:8]
        res[name] = {"n_err": int(err.sum()), "n_ok": int(ok.sum()), "smd": top,
                     "err_mean": a.mean(), "ok_mean": b.mean()}
    return res


def error_sets(local, variant, seed):
    d = local[(local.variant == variant) & (local.seed == seed)]
    wrong = d[(d.p >= _thr(d)).astype(int) != d.y]
    return set(zip(wrong.fold, wrong.row_id))


def _jac(a, b):
    return len(a & b) / len(a | b) if (a | b) else np.nan


def missingness_findings(local, info, variant="hybrid"):
    """For each feature with a missing indicator: how much of its attribution comes from the
    indicator, and how different the outcome rate is when the value is missing."""
    out = []
    d = local[local.variant == variant]
    for f in MISSING_FLAG:
        col = f"IGflag_{f}"
        if col not in d:
            continue
        flag = d[col].abs().mean()
        val = (d[f"IG_{f}"] - d[col]).abs().mean()
        share = flag / (flag + val + 1e-12)
        _, present = _present(f, d[f"raw_{f}"])
        dd = d[d.seed == d.seed.min()].drop_duplicates("row_id")      # one entry per row (repeats overlap)
        _, pr = _present(f, dd[f"raw_{f}"])
        n_miss = int((~pr).sum())
        if n_miss == 0:
            continue
        r_miss, r_ok = dd.y[~pr].mean(), dd.y[pr].mean()
        out.append({"feature": f, "share": share, "n_missing": n_miss, "rate_missing": r_miss,
                    "rate_present": r_ok, "zero": f in ZERO_MISSING})
    return sorted(out, key=lambda r: -r["share"])


def build_findings(perf, imp, faith, grp, local, info, lc=None):
    """Rule-based, number-backed plain-language findings. Returns [(heading, [paragraphs])]."""
    out = []
    neural = [m for m in NEURAL if m in set(perf.variant)]
    rargs = info.get("args", {})
    F = len(FEATURES)

    def paired(a, b):
        A = perf[perf.variant == a].sort_values(["fold", "seed"]).auroc.to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"]).auroc.to_numpy()
        d = A - B
        return d.mean(), (wilcoxon(A, B).pvalue if np.any(d != 0) else 1.0)

    mean_auc = perf.groupby("variant").auroc.mean()
    facts = {}
    # ---- 1. Does the quantum part help?
    paras = []
    if {"hybrid", "twin"} <= set(neural):
        d, p = paired("hybrid", "twin")
        facts["q"] = "better" if (p < 0.05 and d > 0) else "worse" if p < 0.05 else "same"
        verdict = ("The hybrid is significantly better" if (p < 0.05 and d > 0) else
                   "The hybrid is significantly worse" if (p < 0.05 and d < 0) else
                   "There is no evidence that the quantum block changes accuracy")
        paras.append(f"{verdict}: hybrid AUROC {mean_auc['hybrid']:.3f} vs classical twin "
                     f"{mean_auc['twin']:.3f} (mean paired difference {d:+.4f}, {_fmt_p(p)}, "
                     f"{len(perf[perf.variant == 'hybrid'])} paired runs).")
    if {"hybrid", "hybrid_noent"} <= set(neural):
        d, p = paired("hybrid", "hybrid_noent")
        facts["ent"] = p < 0.05
        paras.append(("Removing the entangling gates made no measurable difference" if p >= 0.05 else
                      "Entanglement had a measurable effect") +
                     f" (difference {d:+.4f}, {_fmt_p(p)})" +
                     (", so entanglement is not what drives performance." if p >= 0.05 else "."))
    refs = [r for r in ("logreg", "random_forest") if r in set(perf.variant)]
    if refs and neural:
        best_ref = max(refs, key=lambda r: mean_auc[r])
        R = perf[perf.variant == best_ref].set_index("fold").auroc
        res = []
        for m in neural:
            M = perf[perf.variant == m].groupby("fold").auroc.mean().reindex(R.index)
            res.append((m, int((R > M).sum()), wilcoxon(R, M).pvalue if np.any(R != M) else 1.0))
        txt = ", ".join(f"{LABEL[m]} in {w}/{len(R)} folds ({_fmt_p(pv)})" for m, w, pv in res)
        facts["ref_best"] = all(pv < 0.05 and w > len(R) / 2 for _, w, pv in res)
        facts["hyb_beats_ref"] = any(m == "hybrid" and pv < 0.05 and w < len(R) / 2 for m, w, pv in res)
        facts["ref_name"] = LABEL[best_ref].lower()
        paras.append(f"{LABEL[best_ref]} (AUROC {mean_auc[best_ref]:.3f}) beat {txt}. " +
                     ("On this dataset a simple classical model is at least as accurate as every neural variant."
                      if mean_auc[best_ref] >= mean_auc[neural].max() else
                      "At least one neural variant has a higher mean AUROC than the best classical reference; "
                      "check the per-fold p-value above before calling it better."))
    if info.get("data", {}).get("minority_share", 0.5) < 0.35:
        bm = perf.groupby("variant")[["bal_acc", "sens", "spec"]].mean() if "bal_acc" in perf else None
        if bm is not None:
            paras.append("The classes are imbalanced (minority share "
                         f"{info['data']['minority_share']:.0%}), so the decision threshold is the training "
                         "prevalence and balanced accuracy matters more than accuracy: " + ", ".join(
                             f"{LABEL[m]} {bm.loc[m, 'bal_acc']:.3f} (sensitivity {bm.loc[m, 'sens']:.2f}, "
                             f"specificity {bm.loc[m, 'spec']:.2f})" for m in neural + refs if m in bm.index) + ".")
    sf = info.get("site_folds") or {}
    if sf and neural:
        per = perf.groupby(["fold", "variant"]).auroc.mean().unstack()
        show = [m for m in ("hybrid", "twin", "logreg") if m in per]
        paras.append("Leave-one-site-out (train on the other sites, test on this one), AUROC: " + "; ".join(
            f"{sf.get(str(f), sf.get(f, f))}: " + ", ".join(f"{LABEL[m].split(' (')[0].lower()} {per.loc[f, m]:.3f}"
                                                        for m in show) for f in per.index) +
            ". A model that generalises across hospitals keeps its AUROC on every held-out site.")
    out.append(("1. Does the quantum part improve prediction?", paras))

    # ---- 1b. Small-data regime (learning curve)
    if lc is not None and len(lc) and lc.train_frac.nunique() > 1:
        paras, small_win = [], []
        for fr, g in lc.groupby("train_frac"):
            n_tr = int(g.n_train.mean())
            H = g[g.variant == "hybrid"].sort_values(["fold", "seed"]).auroc.to_numpy()
            parts = []
            for other in ("twin", "logreg"):
                if other == "twin":
                    O = g[g.variant == "twin"].sort_values(["fold", "seed"]).auroc.to_numpy()
                    Hm = H
                else:
                    O = g[g.variant == "logreg"].sort_values("fold").auroc.to_numpy()
                    Hm = g[g.variant == "hybrid"].groupby("fold").auroc.mean().sort_index().to_numpy()
                if len(O) == 0 or len(Hm) != len(O):
                    continue
                dd = Hm - O
                pv = wilcoxon(Hm, O).pvalue if np.any(dd != 0) and len(dd) > 1 else 1.0
                parts.append(f"vs {LABEL[other].lower()} {dd.mean():+.3f} ({_fmt_p(pv)})")
                if pv < 0.05 and dd.mean() > 0:
                    small_win.append((fr, other))
            paras.append(f"Training on {fr:.0%} of each training fold (about {n_tr} {UNIT}): hybrid AUROC "
                         f"{g[g.variant == 'hybrid'].auroc.mean():.3f}; difference " + ", ".join(parts) + ".")
        facts["small_win"] = small_win
        paras.append(("The hybrid is significantly better than " +
                      ", ".join(f"the {LABEL[o].lower()} at {f:.0%} of the data" for f, o in small_win) +
                      ". Confirm with more repeats before reporting it as a small-data advantage.")
                     if small_win else
                     "At no training-set size is the hybrid significantly better than the twin or logistic "
                     "regression, so there is no small-data advantage on this dataset.")
        out.append(("1b. Does the hybrid do better with less data?", paras))

    # ---- 2. What is causing this result?
    paras = []
    hp = perf[perf.variant == "hybrid"]
    if len(hp) and hp.params.notna().any():
        tot, mid = int(hp.params.iloc[0]), int(hp.middle_params.iloc[0])
        paras.append(f"Small share of the model: the quantum block holds {mid} of {tot} trainable parameters "
                     f"({100 * mid / tot:.1f}%). Attention, group projection and head do most of the learning, "
                     "and they are identical in the hybrid and the twin.")
    ig_cols = [f"IG_{f}" for f in FEATURES]
    if {"hybrid", "twin"} <= set(imp.variant):
        H = imp[imp.variant == "hybrid"].sort_values(["fold", "seed"])
        T = imp[imp.variant == "twin"].sort_values(["fold", "seed"])
        rhos = [spearmanr(a, b)[0] for a, b in zip(H[ig_cols].to_numpy(float), T[ig_cols].to_numpy(float))]
        sig = [f for f in FEATURES
               if np.any(H[f"IG_{f}"].to_numpy() != T[f"IG_{f}"].to_numpy())
               and wilcoxon(H[f"IG_{f}"], T[f"IG_{f}"]).pvalue < 0.05 / F]
        twin_mid = int(perf[perf.variant == 'twin'].middle_params.iloc[0]) if 'twin' in set(perf.variant) else None
        paras.append(f"Decision rule: the hybrid and the twin rank the {F} features with mean Spearman "
                     f"{np.nanmean(rhos):.2f}, and {len(sig)} of {F} features differ significantly in importance "
                     "after Bonferroni correction" + (f" ({', '.join(map(str, sig[:8]))}"
                                                     + (" ..." if len(sig) > 8 else "") + ")" if sig else "") +
                     (". The quantum block learns essentially the same function as a "
                      f"{twin_mid}-parameter classical layer." if np.nanmean(rhos) >= 0.5 and len(sig) <= F / 4 else
                      ". The two models weight the features noticeably differently."))
    if refs and neural and "logreg" in mean_auc and mean_auc["logreg"] >= mean_auc[neural].max():
        paras.append("Little room for extra expressivity: logistic regression, a linear model, scores at least as "
                     "high as every neural variant. The outcome seems to depend on the features in a largely "
                     "additive way, so a more expressive (quantum or non-linear) block has little to add.")
    sd = {m: perf[perf.variant == m].groupby("fold").auroc.std().mean() for m in neural}
    worst = {m: perf[perf.variant == m].auroc.min() for m in neural}
    if "hybrid" in sd and "twin" in sd and not np.isnan(sd["hybrid"]):
        paras.append(f"Training stability: across random seeds on the same fold, AUROC varies by "
                     f"{sd['hybrid']:.3f} (SD) for the hybrid vs {sd['twin']:.3f} for the twin; the worst single "
                     f"run was {worst['hybrid']:.3f} vs {worst['twin']:.3f}. "
                     + ("The quantum model is less stable to train." if sd["hybrid"] > 1.15 * sd["twin"]
                        else "The quantum model is more stable to train." if sd["hybrid"] < sd["twin"] / 1.15
                        else "Stability is similar."))
    ece = perf.groupby("variant").ece.mean()
    if refs:
        paras.append(f"Calibration: mean calibration error is {ece[neural].min():.3f}-{ece[neural].max():.3f} for "
                     f"the neural variants vs {ece[refs].min():.3f} for the best classical reference" +
                     (", so the neural models' probabilities are less reliable as risk estimates."
                      if ece[neural].min() > ece[refs].min() else "."))
    out.append(("2. What is causing these results?", paras))

    # ---- 3. Which factors drive predictions?
    paras = []
    mi = imp[imp.variant.isin(neural)][ig_cols].mean().sort_values(ascending=False)
    top = [c[3:] for c in mi.index[:4]]
    paras.append("Most influential features (share of total attribution, all neural variants): " +
                 ", ".join(f"{c[3:]} {v:.0%}" for c, v in mi.iloc[:6].items()) +
                 f". Least influential: {mi.index[-1][3:]} ({mi.iloc[-1]:.1%}).")
    gcols = [f"IG_{g}" for g in GROUP_NAMES]
    gm = grp[grp.variant.isin(neural)][gcols].mean().sort_values(ascending=False)
    paras.append(f"By feature group (qubit), the largest share goes to {gm.index[0][3:].replace('_', ' ')}: "
                 + ", ".join(f"{c[3:].replace('_', ' ')} {v:.0%}" for c, v in gm.items()) + ".")
    if local is not None and "hybrid" in set(local.variant):
        dirs = feature_directions(local, "hybrid")
        lines, implaus, checked = [], [], 0
        for f in list(mi.index[:6].str[3:]):
            lines.append(dirs[f]["text"])
            ok = _plausibility(f, dirs[f])
            checked += ok is not None
            if ok is False:
                implaus.append(f)
        paras.append("Direction of effect in the hybrid (from signed per-row attributions): " + "; ".join(lines) + ".")
        if checked:
            facts["plausible"] = not implaus
            paras.append(f"Of these, {checked} have an expected direction (from the preset or --expected); " +
                         ("all match it." if not implaus else
                          "these contradict it and need checking: " + ", ".join(implaus) + "."))
        else:
            paras.append("No expected directions were given for these features (use a preset or --expected), "
                         "so check them against domain knowledge yourself.")
        for r in missingness_findings(local, info)[:3]:
            what = "recorded as 0" if r["zero"] else "missing"
            artefact = r["share"] > 0.3 and abs(r["rate_missing"] - r["rate_present"]) > 0.15
            paras.append(f"Missing-value check, {r['feature']}: {r['n_missing']} rows have it {what}. Positive rate "
                         f"is {r['rate_missing']:.0%} when {what} vs {r['rate_present']:.0%} otherwise, and "
                         f"{r['share']:.0%} of {r['feature']}'s attribution comes from the '{what}' indicator. " +
                         ("The models are partly using HOW the data was recorded (e.g. which site or protocol), not "
                          "the measurement itself: report this as a data artefact and re-run with --drop "
                          f"\"{r['feature']}\" as a sensitivity check." if artefact else
                          "Most of its importance comes from the measured values."))
    else:
        paras.append("Per-row attributions (local_attributions.csv) are missing, so effect directions and the "
                     "missing-value check are skipped.")
    facts["top"] = top
    out.append(("3. Which features drive the predictions?", paras))

    # ---- 4. Can the explanations be trusted?
    paras = []
    kk = 3 if 3 in set(faith.k) else int(faith.k.max())
    f3 = faith[faith.k == kk].groupby("variant")[["auroc_drop_topk", "auroc_drop_randomk"]].mean()
    gap = (f3.auroc_drop_topk - f3.auroc_drop_randomk).min()
    paras.append(f"Faithfulness: removing each row's top-{kk} features cuts AUROC by " +
                 ", ".join(f"{f3.loc[m, 'auroc_drop_topk']:.3f} ({LABEL[m]})" for m in neural if m in f3.index) +
                 f" vs about {f3.auroc_drop_randomk.mean():.3f} for {kk} random features, " +
                 ("so the attributions point at features the models genuinely use." if gap > 0.01 else
                  "a small gap: the attributions are only weakly faithful."))
    stab = {}
    for m in neural:
        taus = []
        for f in imp.fold.unique():
            vecs = imp[(imp.variant == m) & (imp.fold == f)][ig_cols].to_numpy(float)
            taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
        stab[m] = np.nanmean(taus) if taus else np.nan
    if not all(np.isnan(v) for v in stab.values()):
        paras.append("Stability across seeds (Kendall tau): " + ", ".join(
            f"{LABEL[m]} {stab[m]:.2f} ({_strength(stab[m])})" for m in neural) +
            (". Top features are usually consistent; lower-ranked features shuffle between training runs."
             if np.nanmax(list(stab.values())) >= 0.3 else
             ". The feature rankings change a lot between training runs, so single-run explanations should not "
             "be trusted; report importances averaged over seeds."))
    if "att_vs_ig_spearman" in imp and imp.att_vs_ig_spearman.notna().any():
        av = imp.groupby("variant").att_vs_ig_spearman.mean()
        paras.append("Attention as an explanation: attention weights agree " + ", ".join(
            f"{_strength(av[m])}ly with the model's actual reliance in the {LABEL[m]} (Spearman {av[m]:.2f})"
            for m in neural if m in av.index) + ". Attention alone should not be presented as the explanation; "
            "use integrated gradients or SHAP, with attention as a secondary view.")
    out.append(("4. Can the explanations be trusted?", paras))

    # ---- 5. Is the circuit's group structure readable?
    paras = []
    k = grp.groupby("variant")[["ig_vs_ablation_kendall", "ig_vs_ablation_top1_match"]].mean()
    paras.append(f"Agreement between integrated gradients and switching each qubit off ({N_QUBITS} groups; Kendall tau, "
                 "share of runs naming the same top group): " + ", ".join(
                     f"{LABEL[m]} {k.loc[m, 'ig_vs_ablation_kendall']:.2f} / {k.loc[m, 'ig_vs_ablation_top1_match']:.0%}"
                     for m in neural if m in k.index) + ".")
    if {"hybrid", "twin"} <= set(k.index) and k.notna().all().all():
        better = k.loc["twin", "ig_vs_ablation_kendall"] > k.loc["hybrid", "ig_vs_ablation_kendall"]
        paras.append(("Mapping one qubit to each feature group did not make the quantum model easier to read: "
                      "its group importances are less consistent than the twin's." if better else
                      "The quantum model's group importances are at least as consistent as the twin's, so the "
                      "qubit-per-group design gives a readable structure."))
    out.append(("5. Is the qubit-per-group structure readable?", paras))

    # ---- 6. Where do the models fail?
    if local is not None and "hybrid" in set(local.variant):
        paras = []
        for name, r in error_profile(local, "hybrid").items():
            items = []
            for feat, v in r["smd"].iloc[:3].items():
                em, om = r["err_mean"][feat], r["ok_mean"][feat]
                if feat in NUMERIC:
                    items.append(f"{feat} {'higher' if v > 0 else 'lower'} (mean {em:.1f} vs {om:.1f})")
                else:
                    items.append(f"{feat} {'more' if v > 0 else 'less'} common ({em:.0%} vs {om:.0%})")
            paras.append(f"Hybrid, {name}: {r['n_err']} vs {r['n_ok']} {UNIT}. Most distinctive: " +
                         "; ".join(items) + ".")
        seeds = sorted(local.seed.unique())
        if "twin" in set(local.variant):
            between = [_jac(error_sets(local, "hybrid", s), error_sets(local, "twin", s)) for s in seeds]
            within = [_jac(error_sets(local, m, a), error_sets(local, m, b))
                      for m in ("hybrid", "twin") for a, b in itertools.combinations(seeds, 2)]
            jb = np.nanmean(between)
            if within:
                jw = np.nanmean(within)
                paras.append(f"Error overlap (Jaccard) between the hybrid and the twin is {jb:.2f}; the same model "
                             f"retrained with another seed overlaps with itself by {jw:.2f}. " +
                             ("The hybrid-vs-twin difference is no larger than ordinary retraining noise, so both "
                              "models fail on the same kinds of rows and the quantum layer does not change which "
                              "cases are hard." if jb >= jw - 0.05 else
                              "The hybrid and the twin disagree more than retraining noise explains, so the layer "
                              "type does change which cases are hard."))
            else:
                paras.append(f"Error overlap (Jaccard) between the hybrid and the twin is {jb:.2f} (run more than one "
                             "seed to compare it with retraining noise).")
        out.append(("6. Where do the models fail?", paras))

    # ---- Bottom line
    n_rows = info.get("data", {}).get("rows", "?")
    q = facts.get("q", "same")
    bl = [f"On this {n_rows}-{UNIT[:-1] if UNIT.endswith('s') else UNIT} dataset the quantum block "
          + {"same": "neither helps nor hurts accuracy", "better": "significantly improves accuracy",
             "worse": "significantly reduces accuracy"}[q]
          + " compared with a parameter-matched classical twin"
          + ("" if "ent" not in facts else
             (", and entanglement is not needed" if not facts["ent"] else ", and entanglement has a measurable effect"))
          + "."]
    if facts.get("ref_best"):
        bl.append(f"A plain {facts['ref_name']} is significantly more accurate than every neural variant.")
    if facts.get("small_win"):
        bl.append("With reduced training data the hybrid shows a significant advantage (section 1b) - the most "
                  "promising result to follow up.")
    bl.append("All models base their predictions mainly on " + ", ".join(map(str, facts.get("top", []))) + "."
              + (" Their directions of effect match the expected associations." if facts.get("plausible") else ""))
    bl.append("Report this as a careful negative result: the value of the study is the controlled comparison and the "
              "validated explanations, not a quantum accuracy gain." if q == "same" and not facts.get("small_win") else
              "Check that the difference holds on a second dataset before claiming it.")
    out.append(("Bottom line", [" ".join(bl)]))
    if rargs.get("fast"):
        out.insert(0, ("Warning", ["These results come from --fast smoke-test settings and must not be reported."]))
    return out


def findings_pages(findings, title="What the results mean (automated explanation)"):
    """Render findings as text pages; returns a list of figures."""
    import matplotlib.pyplot as plt
    import textwrap
    figs, fig, y = [], None, 0

    def new():
        f = plt.figure(figsize=(11, 8.5))
        f.text(0.06, 0.93, title, fontsize=16, weight="bold")
        return f, 0.88

    fig, y = new()
    for head, paras in findings:
        line_h = 0.0285
        first = line_h * len(textwrap.wrap(paras[0], 115)) if paras else 0
        if y - (0.045 + first) < 0.05:          # keep a heading with its first paragraph
            figs.append(fig); fig, y = new()
        fig.text(0.06, y, head, fontsize=12, weight="bold", va="top"); y -= 0.04
        for p in paras:
            lines = textwrap.wrap(p, 115)
            if y - line_h * len(lines) < 0.05:
                figs.append(fig); fig, y = new()
            fig.text(0.075, y, "\n".join(lines), fontsize=9.5, va="top", linespacing=1.45)
            y -= line_h * len(lines) + 0.012
        y -= 0.015
    figs.append(fig)
    return figs


def _short(x, n):
    x = str(x)
    return x if len(x) <= n else x[:n - 2] + ".."


def _fmt_val(v):
    if pd.isna(v):
        return "NA"
    try:
        f = float(v)
        return _clean_num(v) if f.is_integer() else f"{f:.4g}"
    except (TypeError, ValueError):
        return _short(v, 10)


def _local_pages(local, neural, page, imp):
    """Pages that need per-row attributions: direction of effects, example rows, errors."""
    import matplotlib.pyplot as plt
    import textwrap
    ig_cols = [f"IG_{f}" for f in FEATURES]
    show = [m for m in ("hybrid", "twin") if m in neural] or neural[:1]
    L0 = local[local.seed == local.seed.min()]
    top = list(imp[imp.variant.isin(neural)][ig_cols].mean().sort_values(ascending=False).index[:6].str[3:])

    # ---- direction of effects
    nr = 2 if len(top) > 3 else 1
    nc = int(np.ceil(len(top) / nr))
    fig, axs = plt.subplots(nr, nc, figsize=(11, 8.5), squeeze=False)
    for ax in axs.ravel()[len(top):]:
        ax.axis("off")
    for ax, f in zip(axs.ravel(), top):
        if f in NUMERIC:
            for m in show:
                d = L0[L0.variant == m]
                x, ok = _present(f, d[f"raw_{f}"])
                ax.scatter(x[ok], d[f"IG_{f}"][ok], s=9, alpha=0.35, color=COLOR[m], label=LABEL[m],
                           edgecolor="none")
            ax.set_xlabel(textwrap.shorten(str(f), 30) + (" (missing excluded)" if f in MISSING_FLAG else ""))
        else:
            cats = list(L0.groupby(_raw_str(L0[f"raw_{f}"])).size().sort_values(ascending=False).index[:8])
            w = 0.8 / len(show)
            for j, m in enumerate(show):
                d = L0[L0.variant == m]
                mm = d.groupby(_raw_str(d[f"raw_{f}"]))[f"IG_{f}"].mean().reindex(cats)
                ax.bar(np.arange(len(cats)) + (j - (len(show) - 1) / 2) * w, mm, width=w * 0.9,
                       color=COLOR[m], label=LABEL[m])
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([textwrap.shorten(c, 10, placeholder="..") for c in cats],
                               fontsize=8, rotation=30 if len(cats) > 4 else 0)
            ax.set_xlabel(textwrap.shorten(str(f), 30))
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(textwrap.shorten(str(f), 28), loc="left", fontsize=11)
        ax.set_ylabel("Attribution (+ raises risk)", fontsize=8.5)
    axs[0][0].legend(loc="best", fontsize=8)
    fig.suptitle(f"Direction of effect: how each of the {len(top)} most important features moves predicted risk",
                 x=0.06, ha="left", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    page(fig, "14_direction_of_effects", "Signed integrated gradients per row (first seed, all test folds). Above "
         f"zero = pushes the prediction towards {OUTCOME}. Bars = mean attribution per category.")

    # ---- example rows
    H = L0[L0.variant == show[0]]
    cases = []
    pos, neg = H[H.y == 1], H[H.y == 0]
    if len(pos):
        cases.append(("Correctly flagged (true positive)", pos.loc[pos.p.idxmax()]))
        cases.append(("Missed case (false negative)", pos.loc[pos.p.idxmin()]))
    if len(neg):
        cases.append(("False alarm (false positive)", neg.loc[neg.p.idxmax()]))
    fig, axs = plt.subplots(1, len(cases), figsize=(11, 8.5), sharex=True, squeeze=False)
    for ax, (title, r) in zip(axs[0], cases):
        rows = {m: L0[(L0.variant == m) & (L0.row_id == r.row_id) & (L0.fold == r.fold)] for m in show}
        # this row's most influential features (union over the models shown), at most 12
        mag = sum(np.abs(rr.iloc[0][ig_cols].to_numpy(float)) for rr in rows.values() if not rr.empty)
        sel = list(np.argsort(-mag)[:12])
        w = 0.8 / len(show)
        for j, m in enumerate(show):
            rr = rows[m]
            if rr.empty:
                continue
            vals = rr.iloc[0][ig_cols].to_numpy(float)[sel]
            ax.barh(np.arange(len(sel)) + (j - (len(show) - 1) / 2) * w, vals, height=w * 0.9,
                    color=COLOR[m], label=f"{LABEL[m]} (risk {rr.iloc[0].p:.2f})")
        ax.set_yticks(range(len(sel)))
        ax.set_yticklabels([_short(FEATURES[i], 16) + " = " + _fmt_val(r[f"raw_{FEATURES[i]}"]) for i in sel],
                           fontsize=8)
        ax.axvline(0, color=INK2, lw=1)
        ax.invert_yaxis()
        ax.set_title(f"{title}\nactual: {'positive' if r.y == 1 else 'negative'}", loc="left", fontsize=10)
        ax.set_xlabel("Attribution (+ raises risk)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=7.5)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Why did the model decide this? Three example rows", x=0.06, ha="left", fontsize=13,
                 weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    page(fig, "15_patient_explanations", "Each bar shows how much a value pushed this row's predicted "
         f"risk of {OUTCOME} up (right) or down (left), relative to an average row. Up to 12 most influential "
         "features shown; hybrid and twin side by side.")

    # ---- error profile
    prof = error_profile(local, show[0], seed=local.seed.min())
    if prof:
        fig, axs = plt.subplots(1, len(prof), figsize=(11, 8.5), squeeze=False)
        for ax, (name, r) in zip(axs[0], prof.items()):
            s = r["smd"].iloc[::-1]
            ax.barh(range(len(s)), s.values, color=[COLOR["hybrid"] if v > 0 else "#9dc8f7" for v in s.values])
            ax.set_yticks(range(len(s)))
            ax.set_yticklabels([textwrap.shorten(str(i), 28, placeholder="..") for i in s.index], fontsize=8.5)
            ax.axvline(0, color=INK2, lw=1)
            lo, hi = min(s.min(), 0), max(s.max(), 0)
            pad = 0.18 * (hi - lo + 1e-9)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_xlabel("Standardised difference (misclassified minus correct)")
            ax.set_title(f"{name[0].upper() + name[1:]}\n{r['n_err']} vs {r['n_ok']} {UNIT}", loc="left",
                         fontsize=10)
            ax.grid(axis="y", visible=False)
            for i, v in enumerate(s.values):
                ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8)
        fig.suptitle(f"What do misclassified rows have in common? ({LABEL[show[0]].lower()}, first seed)",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "16_error_profile", "Positive = more common / higher among misclassified rows. Values "
             "above about 0.5 in size are large differences.")


def make_report(outdir):
    """Build report.pdf from the CSVs written by a run (works with --report_only)."""
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    _style()

    if os.path.exists(f"{outdir}/schema.json"):
        set_schema(json.load(open(f"{outdir}/schema.json")))
    else:                                    # results folder from the earlier heart.csv-only script
        print("[report] no schema.json: assuming the fedesoriano heart.csv schema of the earlier script")
        pr = PRESETS["heart_fedesoriano"]
        set_schema({"target": "HeartDisease", "features": [f for g in pr["groups"].values() for f in g],
                    "numeric": ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"],
                    "binary": {"Sex": "M", "FastingBS": "1", "ExerciseAngina": "Y"},
                    "categorical": {"ChestPainType": ["ASY", "ATA", "NAP", "TA"],
                                    "RestingECG": ["Normal", "ST", "LVH"], "ST_Slope": ["Up", "Flat", "Down"]},
                    "groups": pr["groups"], "expected": pr["expected"], "zero_as_missing": ["Cholesterol"],
                    "missing_flag": ["Cholesterol"], "outcome": pr["outcome"]})
    perf = pd.read_csv(f"{outdir}/performance.csv")
    lc = pd.read_csv(f"{outdir}/learning_curve.csv") if os.path.exists(f"{outdir}/learning_curve.csv") else None
    imp = pd.read_csv(f"{outdir}/importance.csv")
    faith = pd.read_csv(f"{outdir}/faithfulness.csv")
    grp = pd.read_csv(f"{outdir}/group_consistency.csv")
    preds = pd.read_csv(f"{outdir}/predictions.csv")
    info = json.load(open(f"{outdir}/run_info.json")) if os.path.exists(f"{outdir}/run_info.json") else {}
    local = (pd.read_csv(f"{outdir}/local_attributions.csv")
             if os.path.exists(f"{outdir}/local_attributions.csv") else None)
    if local is not None and "IG_Cholesterol_missing_flag" in local:     # earlier script's column name
        local = local.rename(columns={"IG_Cholesterol_missing_flag": "IGflag_Cholesterol"})
    figdir = f"{outdir}/figures"
    os.makedirs(figdir, exist_ok=True)
    import glob
    for old in glob.glob(f"{figdir}/02_explanation_*.png"):   # page count can change between builds
        os.remove(old)

    def page(fig, name, note=None):
        """Save the page to the PDF and as a separate PNG image in figures/."""
        if note:
            fig.text(0.06, 0.025, note, fontsize=8.5, color=INK2, wrap=True)
        fig.savefig(f"{figdir}/{name}.png", dpi=200)
        pdf.savefig(fig)
        plt.close(fig)
    data, rargs = info.get("data", {}), info.get("args", {})
    attention_on = not rargs.get("no_attention", False)
    models = [m for m in ALL_MODELS if m in set(perf.variant)]
    neural = [m for m in NEURAL if m in set(perf.variant)]

    def paired(a, b, metric="auroc"):
        A = perf[perf.variant == a].sort_values(["fold", "seed"])[metric].to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"])[metric].to_numpy()
        d = A - B
        p = wilcoxon(A, B).pvalue if len(d) > 0 and np.any(d != 0) else 1.0
        return d, p

    ig_cols = [f"IG_{f}" for f in FEATURES]
    path = f"{outdir}/report.pdf"
    with PdfPages(path) as pdf:
        # ---------- 1. Title page ----------
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.90, "GQA-Net twin study: results report", fontsize=22, weight="bold")
        fig.text(0.06, 0.835, "Hybrid quantum-classical model vs parameter-matched classical twin,\n"
                 f"compared on performance and on explanations in the original features. Outcome: {OUTCOME}",
                 fontsize=11, color=INK2)
        import textwrap
        miss = data.get("missing", {})
        zmiss = data.get("zero_as_missing", {})
        lines = [
            textwrap.shorten(f"Data: {data.get('file', '?')}   rows read: {data.get('rows_raw', '?')}   "
                             f"duplicates removed: {data.get('duplicates', '?')}   rows used: {data.get('rows', '?')}   "
                             f"target: {data.get('target', TARGET)}", 150),
            f"Features: {len(FEATURES)} ({len(NUMERIC)} numeric, {len(BINARY)} binary, {len(CATEGORICAL)} categorical)"
            f"   groups / qubits: {N_QUBITS} ({info.get('schema_group_source', '')})   "
            f"class balance: {data.get('class_balance', '?')}",
            textwrap.shorten("Missing values: " + (", ".join(f"{k} {v}" for k, v in miss.items()) or "none") +
                             ("   zeros treated as missing: " + ", ".join(f"{k} {v}" for k, v in zmiss.items())
                              if zmiss else ""), 150),
            (f"Protocol: leave-one-site-out ({len(info['site_folds'])} sites) x " if info.get("site_folds") else
             f"Protocol: {rargs.get('folds', '?')}-fold stratified CV x {rargs.get('repeats', '?')} repeats x ") +
            f"{rargs.get('seeds', '?')} seeds   threshold: {info.get('threshold_mode', '0.5')}   circuit layers: {rargs.get('layers', '?')}   "
            f"epochs: {rargs.get('epochs', '?')}   attention: {'on' if attention_on else 'off'}   "
            f"bounded angles: {rargs.get('bound_angles', False)}   noise: {rargs.get('noise', 0.0)}",
            f"Runtime: {info.get('runtime_s', '?')} s" + ("   (FAST smoke-test settings - not for reporting)"
                                                          if rargs.get("fast") else ""),
        ]
        for i, t in enumerate(lines):
            fig.text(0.06, 0.79 - i * 0.035, t, fontsize=10)
        # key-numbers table
        rows = []
        for m in models:
            d = perf[perf.variant == m]
            rows.append([LABEL[m], f"{d.auroc.mean():.3f} ± {d.auroc.std():.3f}",
                         f"{d.auprc.mean():.3f}", f"{d.acc.mean():.3f}",
                         f"{d.bal_acc.mean():.3f}" if "bal_acc" in d else "-", f"{d.brier.mean():.3f}",
                         f"{d.ece.mean():.3f}",
                         "-" if pd.isna(d.params).all() else f"{int(d.params.iloc[0])}"])
        ax = fig.add_axes([0.06, 0.36, 0.88, 0.26]); ax.axis("off")
        tb = ax.table(cellText=rows, colLabels=["Model", "AUROC (mean ± SD)", "AUPRC", "Accuracy",
                                                "Bal. accuracy", "Brier", "ECE", "Trainable params"],
                      loc="upper left", cellLoc="left", colLoc="left",
                      colWidths=[0.22, 0.16, 0.09, 0.09, 0.11, 0.09, 0.09, 0.14])
        tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.6)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight="bold")
        tests = []
        for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]:
            if a in neural and b in neural:
                d, p = paired(a, b)
                tests.append(f"{LABEL[a]} minus {LABEL[b]}: mean AUROC difference {d.mean():+.4f}, "
                             f"Wilcoxon p = {p:.4f}")
        fig.text(0.06, 0.30, "Paired tests (same folds and seeds)", fontsize=12, weight="bold")
        for i, t in enumerate(tests):
            fig.text(0.06, 0.26 - i * 0.03, t, fontsize=10)
        fig.text(0.06, 0.12, "p >= 0.05 means no evidence of a difference, not evidence that the models are "
                 "equal. Report effect size and p together.", fontsize=9, color=INK2)
        page(fig, "01_summary")

        # ---------- 2. Automated explanation of the results ----------
        findings = build_findings(perf, imp, faith, grp, local, info, lc=lc)
        with open(f"{outdir}/xai_findings.md", "w", encoding="utf-8") as fh:
            fh.write("# What the results mean (automated explanation)\n\n")
            for head, paras in findings:
                fh.write(f"## {head}\n\n" + "\n\n".join(paras) + "\n\n")
        for i, f in enumerate(findings_pages(findings)):
            page(f, f"02_explanation_{i + 1}")

        # ---------- 3. Architecture ----------
        hp = perf[perf.variant == "hybrid"]
        tp = perf[perf.variant == "twin"]
        page(draw_architecture(int(hp.params.iloc[0]) if len(hp) else None,
                               int(hp.middle_params.iloc[0]) if len(hp) else None,
                               int(tp.middle_params.iloc[0]) if len(tp) else None,
                               info.get("n_cols")), "03_architecture")

        # ---------- 4. Circuit diagrams ----------
        layers = int(rargs.get("layers", 3))
        for v, ent in [("hybrid", True), ("hybrid_noent", False)]:
            snap_path = f"{outdir}/circuit_{v}.json"
            if os.path.exists(snap_path):
                snap = json.load(open(snap_path))
                pt = snap["example_patient"]
                title = (f"{LABEL[v]}: trained circuit (fold 0, seed 0) for one patient, predicted risk "
                         f"{snap['example_risk']:.2f}")
                fig, txt = draw_circuit(snap["layers"], ent, snap["weights"], snap["example_angles"], decimals=2,
                                        title=title)
                note = textwrap.shorten("Example row: " + ", ".join(f"{k}={_clean_num(pt.get(k))}" for k in FEATURES),
                                        330, placeholder=" ...") + \
                    ". RY angles = this row's group inputs; Rot angles = trained weights."
            else:
                fig, txt = draw_circuit(layers, ent, title=f"{LABEL[v]}: circuit structure ({layers} layers)")
                note = ("RY(x_g): input angle of feature group g, re-uploaded every layer. Rot: trainable rotation "
                        "(3 parameters). " + ("CNOT ring entangles neighbouring groups." if ent else
                                              "No entangling gates.") + " Barriers separate layers.")
            with open(f"{figdir}/circuit_{v}.txt", "w", encoding="utf-8") as fh:
                fh.write(txt)
            page(fig, f"04_circuit_{v}", note)

        # ---------- 2. Performance ----------
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
        _dot_panel(axs[0, 0], perf, "auroc", models, "AUROC")
        _dot_panel(axs[0, 1], perf, "auprc", models, "AUPRC")
        _dot_panel(axs[1, 0], perf, "brier", models, "Brier score", lower_better=True)
        _dot_panel(axs[1, 1], perf, "ece", models, "Expected calibration error", lower_better=True)
        fig.suptitle("Test-fold performance (dots = individual fold x seed runs; black = mean ± SD)",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "05_performance", "Logistic regression and random forest are performance references only; they have "
                        "one run per fold.")

        # ---------- 3. Paired differences ----------
        pairs = [(a, b) for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]
                 if a in neural and b in neural]
        if pairs:
            fig, ax = plt.subplots(figsize=(11, 8.5))
            rng = np.random.default_rng(1)
            for i, (a, b) in enumerate(pairs):
                d, p = paired(a, b)
                ax.scatter(d, i + rng.uniform(-0.12, 0.12, len(d)), s=26, color=COLOR[a], alpha=0.6,
                           edgecolor="white", linewidth=0.6, zorder=3)
                ax.errorbar(d.mean(), i + 0.3, xerr=d.std(), fmt="o", color=INK, ms=6, capsize=4, lw=1.5)
                ax.text(d.mean(), i + 0.42, f"mean {d.mean():+.4f}   p = {p:.4f}", ha="center", fontsize=9)
            ax.axvline(0, color=INK2, lw=1.2, ls="--")
            ax.set_yticks(range(len(pairs)))
            ax.set_yticklabels([f"{LABEL[a]}\nminus {LABEL[b]}" for a, b in pairs])
            ax.set_ylim(-0.6, len(pairs) - 0.3)
            ax.set_xlabel("AUROC difference (positive = first model better)")
            ax.set_title("Does the quantum part change AUROC? Paired differences per fold x seed", loc="left")
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            page(fig, "06_paired_auroc_differences", "Dots right of the dashed line favour the first model. The twin replaces only the "
                            "quantum block, with a matched parameter count.")

        # ---------- 4. Calibration ----------
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.plot([0, 1], [0, 1], color=INK2, lw=1.2, ls="--", label="Perfect calibration")
        bins = np.linspace(0, 1, 11)
        for m in neural:
            d = preds[preds.variant == m]
            idx = np.clip(np.digitize(d.p, bins) - 1, 0, 9)
            mp = [d.p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            fy = [d.y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ax.plot(mp, fy, marker="o", ms=6, color=COLOR[m], label=LABEL[m],
                    markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability (bin)"); ax.set_ylabel(f"Observed share with {OUTCOME}")
        ax.set_title("Calibration (reliability diagram, all test folds and seeds pooled)", loc="left")
        ax.legend(loc="upper left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "07_calibration", "Bins with fewer than 5 predictions are omitted. Points below the diagonal mean the "
                        "model overestimates risk.")

        # ---------- 5. Global feature importance ----------
        order = imp[imp.variant == neural[0]][ig_cols].mean().sort_values().index[-20:]
        fig, ax = plt.subplots(figsize=(11, 8.5))
        h = 0.8 / len(neural)
        for j, m in enumerate(neural):
            d = imp[imp.variant == m][order]
            y = np.arange(len(order)) + (j - (len(neural) - 1) / 2) * h
            ax.barh(y, d.mean(), height=h * 0.9, xerr=d.std(), color=COLOR[m], label=LABEL[m],
                    error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2})
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([textwrap.shorten(c[3:], 30, placeholder="..") for c in order],
                           fontsize=10 if len(order) <= 12 else 8)
        ax.set_xlabel("Share of total |integrated gradients| (mean ± SD over runs)")
        ax.set_title("Which features each model relies on" +
                     (f" (top {len(order)} of {len(FEATURES)})" if len(FEATURES) > len(order) else ""), loc="left")
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "08_feature_importance", f"Attributions are computed on the {len(FEATURES)} original features "
                        "(encoded columns summed back to their feature), so they can be read directly.")

        # ---------- 6. Hybrid vs twin explanation agreement ----------
        if "hybrid" in neural and "twin" in neural:
            H = imp[imp.variant == "hybrid"].sort_values(["fold", "seed"])
            T = imp[imp.variant == "twin"].sort_values(["fold", "seed"])
            ag = []
            for (_, hr), (_, tr) in zip(H.iterrows(), T.iterrows()):
                a, b = hr[ig_cols].to_numpy(float), tr[ig_cols].to_numpy(float)
                ag.append({"Spearman": spearmanr(a, b)[0], "Kendall": kendalltau(a, b)[0],
                           "Top-3 Jaccard": jaccard_topk(a, b)})
            ag = pd.DataFrame(ag)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5), gridspec_kw={"width_ratios": [1.25, 1]})
            hm, tm = H[ig_cols].mean(), T[ig_cols].mean()
            lim = max(hm.max(), tm.max()) * 1.15
            a1.plot([0, lim], [0, lim], color=INK2, ls="--", lw=1.2)
            a1.scatter(tm, hm, s=60, color=COLOR["hybrid"], edgecolor="white", linewidth=1.5, zorder=3)
            lab = (hm + tm).sort_values(ascending=False).index[:12]
            for c in lab:
                a1.annotate(textwrap.shorten(c[3:], 22, placeholder=".."), (tm[c], hm[c]), xytext=(5, 4),
                            textcoords="offset points", fontsize=8.5, color=INK)
            a1.set_xlim(0, lim); a1.set_ylim(0, lim)
            a1.set_xlabel("Classical twin: importance share"); a1.set_ylabel("Hybrid: importance share")
            a1.set_title("Mean importance per feature", loc="left")
            rng = np.random.default_rng(2)
            for i, c in enumerate(ag.columns):
                v = ag[c].dropna().to_numpy()
                a2.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=24, color=COLOR["hybrid"], alpha=0.55,
                           edgecolor="white", linewidth=0.6)
                a2.errorbar(i + 0.28, v.mean(), yerr=v.std(), fmt="o", color=INK, ms=6, capsize=4, lw=1.5)
                a2.text(i + 0.36, v.mean(), f"{v.mean():.2f}", va="center", fontsize=8.5)
            a2.set_xticks(range(len(ag.columns))); a2.set_xticklabels(ag.columns)
            a2.set_ylim(-1.05, 1.05); a2.axhline(0, color=INK2, lw=1)
            a2.set_title("Rank agreement per run", loc="left")
            fig.suptitle("Do the hybrid and its classical twin rely on the same features?", x=0.06,
                         ha="left", fontsize=13, weight="bold")
            fig.tight_layout(rect=(0, 0.04, 1, 0.95))
            page(fig, "09_hybrid_vs_twin_explanations", "Left: features on the dashed line are equally important to both models. "
                            "Right: 1 = identical ranking, 0 = unrelated; same fold and seed compared.")

        # ---------- 7. Faithfulness ----------
        fig, axs = plt.subplots(1, len(neural), figsize=(11, 8.5), sharey=True, squeeze=False)
        for ax, m in zip(axs[0], neural):
            d = faith[faith.variant == m].groupby("k")[["auroc_drop_topk", "auroc_drop_randomk"]].mean()
            ax.plot(d.index, d.auroc_drop_topk, marker="o", ms=6, color=COLOR[m], label="Top-k features removed")
            ax.plot(d.index, d.auroc_drop_randomk, marker="o", ms=6, color=INK2, ls="--",
                    label="Random k features removed")
            ax.set_title(LABEL[m], loc="left", fontsize=11)
            ax.set_xlabel("k features replaced by the training mean")
            ax.set_xticks(d.index)
            ax.legend(loc="upper left", fontsize=8.5)
        axs[0][0].set_ylabel("AUROC drop")
        fig.suptitle("Faithfulness: removing the features the explanation ranks highest should hurt most",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "10_faithfulness", "A wide gap between the solid and dashed lines means the explanation points at features "
                        "the model genuinely uses.")

        # ---------- 8. Stability + attention agreement ----------
        stab = {}
        for m in neural:
            taus = []
            for f in imp.fold.unique():
                vecs = imp[(imp.variant == m) & (imp.fold == f)][ig_cols].to_numpy(float)
                taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
            stab[m] = (np.nanmean(taus) if taus else np.nan, np.nanstd(taus) if taus else np.nan)
        ncol = 2 if attention_on else 1
        fig, axs = plt.subplots(1, ncol, figsize=(11, 8.5), squeeze=False)
        ax = axs[0][0]
        ax.bar(range(len(neural)), [stab[m][0] for m in neural], yerr=[stab[m][1] for m in neural],
               color=[COLOR[m] for m in neural], width=0.55, error_kw={"ecolor": INK2, "capsize": 4})
        for i, m in enumerate(neural):
            ax.text(i, stab[m][0] + np.nan_to_num(stab[m][1]) + 0.03, f"{stab[m][0]:.2f}", ha="center",
                    fontsize=9)
        ax.set_xticks(range(len(neural))); ax.set_xticklabels([LABEL[m] for m in neural], fontsize=8.5)
        ax.set_ylim(-0.1, 1.05); ax.set_ylabel("Mean pairwise Kendall tau across seeds")
        ax.set_title("Explanation stability across seeds", loc="left")
        if attention_on:
            ax = axs[0][1]
            d = imp.groupby("variant")["att_vs_ig_spearman"].agg(["mean", "std"]).reindex(neural)
            ax.bar(range(len(neural)), d["mean"], yerr=d["std"], color=[COLOR[m] for m in neural], width=0.55,
                   error_kw={"ecolor": INK2, "capsize": 4})
            for i, m in enumerate(neural):
                top = d.loc[m, "mean"] + np.nan_to_num(d.loc[m, "std"])
                ax.text(i, top + 0.03, f"{d.loc[m, 'mean']:.2f}", ha="center", fontsize=9)
            ax.axhline(0, color=INK2, lw=1)
            ax.set_xticks(range(len(neural))); ax.set_xticklabels([LABEL[m] for m in neural], fontsize=8.5)
            ax.set_ylim(-1.05, 1.05); ax.set_ylabel("Spearman correlation")
            ax.set_title("Do attention weights agree with integrated gradients?", loc="left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        page(fig, "11_stability_and_attention", "Stability: 1 = the same feature ranking from every seed. Attention agreement: whether "
                        "attention can be read as an explanation (attention alone is not proof).")

        # ---------- 9. Group importance heatmaps ----------
        methods = ([("ATT", "Attention per group")] if attention_on else []) + \
                  [("IG", "|Integrated gradients| per group"), ("ABL", "AUROC drop, qubit input switched off")]
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
        fig, axs = plt.subplots(len(methods), 1, figsize=(11, 8.5), squeeze=False)
        for ax, (code, title) in zip(axs[:, 0], methods):
            M = grp.groupby("variant")[[f"{code}_{g}" for g in GROUP_NAMES]].mean().reindex(neural).to_numpy()
            ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.01, np.nanmax(M)), aspect="auto")
            for r in range(M.shape[0]):
                for c in range(M.shape[1]):
                    v = M[r, c]
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.6 * np.nanmax(M) else INK)
            ax.set_yticks(range(len(neural))); ax.set_yticklabels([LABEL[m] for m in neural], fontsize=8.5)
            ax.set_xticks(range(N_QUBITS))
            ax.set_xticklabels([f"q{i} {g.replace('_', ' ')[:16]}" for i, g in enumerate(GROUP_NAMES)],
                               fontsize=8.5 if N_QUBITS <= 6 else 7, rotation=0 if N_QUBITS <= 5 else 25,
                               ha="center" if N_QUBITS <= 5 else "right")
            ax.set_title(title, loc="left", fontsize=11)
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle("Importance of each feature group (one qubit each), measured three independent ways",
                     x=0.06, ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "12_group_importance", "Each row is normalised to sum to 1. If the circuit's structure is readable, the three "
                        "panels should rank the groups the same way.")

        # ---------- 10. Group consistency ----------
        pnames = (["att_vs_ig", "att_vs_ablation"] if attention_on else []) + ["ig_vs_ablation"]
        plabel = {"att_vs_ig": "Attention vs IG", "att_vs_ablation": "Attention vs qubit-off",
                  "ig_vs_ablation": "IG vs qubit-off"}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5))
        w = 0.8 / len(neural)
        for j, m in enumerate(neural):
            d = grp[grp.variant == m]
            x = np.arange(len(pnames)) + (j - (len(neural) - 1) / 2) * w
            a1.bar(x, [d[f"{p}_kendall"].mean() for p in pnames], width=w * 0.9, color=COLOR[m], label=LABEL[m],
                   yerr=[d[f"{p}_kendall"].std() for p in pnames], error_kw={"ecolor": INK2, "capsize": 3})
            a2.bar(x, [d[f"{p}_top1_match"].mean() for p in pnames], width=w * 0.9, color=COLOR[m],
                   label=LABEL[m])
        for ax in (a1, a2):
            ax.set_xticks(range(len(pnames))); ax.set_xticklabels([plabel[p] for p in pnames], fontsize=9)
        a1.axhline(0, color=INK2, lw=1); a1.set_ylim(-1.05, 1.05)
        a1.set_ylabel(f"Kendall tau over the {N_QUBITS} groups"); a1.set_title("Rank agreement", loc="left")
        a2.set_ylim(0, 1.05); a2.set_ylabel("Share of runs")
        a2.set_title("Same most-important group?", loc="left")
        a2.legend(loc="upper right", fontsize=8.5)
        fig.suptitle("Group consistency: do the three measures of group importance agree?", x=0.06,
                     ha="left", fontsize=13, weight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        page(fig, "13_group_consistency", f"With only {N_QUBITS} groups, rank correlations are coarse; read them together "
                        "with the top-1 match rate and the heatmaps.")

        if local is not None:
            _local_pages(local, neural, page, imp)

        # ---------- Learning curve ----------
        if lc is not None and lc.train_frac.nunique() > 1:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5))
            lm = [m for m in ALL_MODELS if m in set(lc.variant)]
            for m in lm:
                g = lc[lc.variant == m].groupby("train_frac")
                n = g.n_train.mean()
                mu = g.auroc.mean()
                se = g.auroc.std() / np.sqrt(g.size())
                a1.errorbar(n, mu, yerr=se, marker="o", ms=6, capsize=3, color=COLOR[m], label=LABEL[m],
                            ls="-" if m in NEURAL else "--")
            a1.set_xscale("log")
            nt = sorted(lc.groupby("train_frac").n_train.mean().round().astype(int).unique())
            a1.set_xticks(nt); a1.set_xticklabels([str(v) for v in nt])
            a1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            a1.set_xlabel(f"Training {UNIT} per fold (log scale)"); a1.set_ylabel("Test AUROC (mean ± SE)")
            a1.set_title("Learning curve", loc="left"); a1.legend(loc="lower right", fontsize=8.5)
            rng = np.random.default_rng(3)
            fr = sorted(lc.train_frac.unique())
            for other, off in (("twin", -0.12), ("logreg", 0.12)):
                if other not in set(lc.variant) or "hybrid" not in set(lc.variant):
                    continue
                for i, f in enumerate(fr):
                    g = lc[lc.train_frac == f]
                    if other == "twin":
                        H = g[g.variant == "hybrid"].sort_values(["fold", "seed"]).auroc.to_numpy()
                        O = g[g.variant == "twin"].sort_values(["fold", "seed"]).auroc.to_numpy()
                    else:
                        H = g[g.variant == "hybrid"].groupby("fold").auroc.mean().sort_index().to_numpy()
                        O = g[g.variant == "logreg"].sort_values("fold").auroc.to_numpy()
                    if len(H) != len(O) or not len(H):
                        continue
                    d = H - O
                    a2.scatter(i + off + rng.uniform(-0.04, 0.04, len(d)), d, s=16, alpha=0.5, color=COLOR[other],
                               edgecolor="white", linewidth=0.5,
                               label=f"hybrid minus {LABEL[other].lower()}" if i == 0 else None)
                    a2.errorbar(i + off, d.mean(), yerr=d.std(), fmt="o", color=INK, ms=5, capsize=3, lw=1.2)
            a2.axhline(0, color=INK2, ls="--", lw=1.2)
            a2.set_xticks(range(len(fr))); a2.set_xticklabels([f"{f:.0%}" for f in fr])
            a2.set_xlabel("Share of each training fold used"); a2.set_ylabel("AUROC difference (positive = hybrid better)")
            a2.set_title("Is the hybrid better with less data?", loc="left"); a2.legend(loc="best", fontsize=8.5)
            fig.suptitle("Small-data regime: same test folds, smaller training sets", x=0.06, ha="left",
                         fontsize=13, weight="bold")
            fig.tight_layout(rect=(0, 0.04, 1, 0.95))
            page(fig, "17_learning_curve", "Training sets are stratified subsamples of each training fold; test folds "
                 "are unchanged. Dots = individual runs; black = mean ± SD.")
    print(f"[report] wrote {path}")
    return path


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="GQA-Net hybrid vs classical-twin study for any tabular dataset",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--data", "--csv", dest="data", help="CSV/TSV/TXT/XLSX/Parquet file")
    g.add_argument("--uci", type=int, help="UCI dataset id (needs ucimlrepo), e.g. 519, 412, 45, 145")
    g.add_argument("--sheet", help="Excel sheet name or index (default: first)")
    g.add_argument("--sep", help="CSV separator (default: auto-detect)")
    g.add_argument("--no_header", action="store_true",
                   help="file has no header row (names from --columns, the preset, or x0, x1, ...)")
    g.add_argument("--columns", help="comma-separated column names for a file without a header")
    g.add_argument("--site_col", help="column naming the site / hospital / source; switches to leave-one-site-out "
                                      "validation. With several --data files use _source")
    g.add_argument("--preset", help=f"one of: {', '.join(PRESETS)}")
    g.add_argument("--target", help="target column (default: preset / UCI target / last column)")
    g.add_argument("--positive", help="positive class: a value, a comma list, or '>k' for numeric targets")
    g.add_argument("--drop", help="comma-separated columns to drop (e.g. leaky or ID columns)")
    g.add_argument("--zero_as_missing", help="comma-separated numeric columns where 0 means 'not measured'")
    g.add_argument("--categorical", help="force these columns to categorical")
    g.add_argument("--numeric", help="force these columns to numeric")
    g.add_argument("--max_cat_levels", type=int, default=4,
                   help="integer columns with at most this many values are treated as categorical")
    g.add_argument("--max_levels", type=int, default=12, help="keep this many levels per categorical, rest -> Other")
    g.add_argument("--max_missing", type=float, default=0.5, help="drop features with more missing than this share")
    g.add_argument("--keep_duplicates", action="store_true", help="do not remove exact duplicate rows")
    g.add_argument("--outcome_name", help="plain name of the positive outcome for the report, e.g. 'heart disease'")
    g.add_argument("--unit", default="patients", help="what a row is, plural (patients, samples, ...)")
    g.add_argument("--expected", help="JSON file of expected effect directions")
    g = ap.add_argument_group("groups / qubits")
    g.add_argument("--groups", help="JSON file {group: [features]}; one qubit per group")
    g.add_argument("--n_groups", type=int, help="number of automatic groups (overrides preset groups)")
    g.add_argument("--unassigned", choices=["auto", "other"], default="auto",
                   help="features missing from a group file: attach to most-correlated group, or an 'Other' group")
    g.add_argument("--max_qubits", type=int, default=10, help="refuse to simulate more qubits than this")
    g = ap.add_argument_group("experiment")
    g.add_argument("--folds", type=int, default=5)
    g.add_argument("--repeats", type=int, default=2)
    g.add_argument("--seeds", type=int, default=3)
    g.add_argument("--layers", type=int, default=3)
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--lr", type=float, default=0.01)
    g.add_argument("--batch", type=int, default=32)
    g.add_argument("--ig_steps", type=int, default=32)
    g.add_argument("--threshold", default="auto", choices=["auto", "0.5", "prevalence"],
                   help="decision threshold for accuracy-type metrics; auto = prevalence if minority < 35%%")
    g.add_argument("--train_fractions", default="1",
                   help="learning curve, e.g. 0.1,0.25,0.5,1 (performance only below 1)")
    g.add_argument("--bound_angles", action="store_true", help="angles = pi*tanh(.) (ablation)")
    g.add_argument("--noise", type=float, default=0.0,
                   help="depolarizing noise per qubit per layer, e.g. 0.01 (density-matrix simulation, slower)")
    g.add_argument("--track_energy", action="store_true",
                   help="measure energy / CO2 of the whole run with codecarbon (pip install codecarbon)")
    g.add_argument("--no_attention", action="store_true", help="ablation: uniform feature weights")
    g.add_argument("--shap", action="store_true", help="also compute KernelSHAP on 40 test rows")
    g.add_argument("--fast", action="store_true", help="tiny run for checking the pipeline")
    g.add_argument("--inspect", action="store_true", help="print the inferred schema and groups, then stop")
    g.add_argument("--out", default="results")
    g.add_argument("--report_only", action="store_true",
                   help="skip training; rebuild report.pdf from the files already in --out")
    return ap.parse_args(argv)


def print_schema(schema, info):
    print(f"\n[schema] target: {info['target']}   rows: {info['rows']}   class balance: {info['class_balance']}"
          f"   minority share: {info['minority_share']:.0%}")
    print(f"[schema] {len(schema['features'])} features: {len(schema['numeric'])} numeric, "
          f"{len(schema['binary'])} binary, {len(schema['categorical'])} categorical")
    for c, why in schema["dropped"].items():
        print(f"[schema]   dropped {c!r}: {why}")
    if schema["binary"]:
        print("[schema]   binary (value counted as 1): " +
              ", ".join(f"{k}={v}" for k, v in schema["binary"].items()))
    if schema["categorical"]:
        print("[schema]   categorical: " + ", ".join(f"{k} {v}" for k, v in schema["categorical"].items()))
    if info["missing"]:
        print("[schema]   missing values: " + ", ".join(f"{k} {v}" for k, v in info["missing"].items()))
    if schema["zero_as_missing"]:
        print("[schema]   zeros treated as missing: " +
              ", ".join(f"{k} {v}" for k, v in info["zero_as_missing"].items()))
    print(f"[groups] {len(schema['groups'])} groups -> {len(schema['groups'])} qubits ({schema['group_source']})")
    for i, (gname, fs) in enumerate(schema["groups"].items()):
        print(f"[groups]   q{i} {gname}: {', '.join(map(str, fs))}")
    if schema["expected"]:
        print(f"[schema] expected directions for: {', '.join(schema['expected'])}")
    print()


def stratified_subsample(y, frac, seed, min_per_class=4):
    rng = np.random.default_rng(seed)
    keep = []
    for c in (0, 1):
        idx = np.where(y == c)[0]
        n = min(len(idx), max(min_per_class, int(round(frac * len(idx)))))
        keep.append(rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(keep))


def main():
    args = parse_args()
    if args.fast:
        args.folds, args.repeats, args.seeds, args.epochs, args.ig_steps = 3, 1, 2, 3, 8
    os.makedirs(args.out, exist_ok=True)
    if args.report_only:
        make_report(args.out)
        return

    df_raw, data_name, uci_targets = read_table(args)
    print(f"[data] {data_name}: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
    df, y_all, schema, info = build_schema(df_raw, args, data_name, uci_targets)
    set_schema(schema)
    print_schema(schema, info)
    if info["duplicates_found"]:
        print(f"[data] exact duplicate rows: {info['duplicates_found']}"
              + ("" if args.keep_duplicates else " (removed; use --keep_duplicates to keep them)"))
    if N_QUBITS > args.max_qubits:
        raise SystemExit(f"{N_QUBITS} groups would need {N_QUBITS} qubits (limit {args.max_qubits}). "
                         "Use --n_groups 5 or a smaller group file, or raise --max_qubits.")
    if args.inspect:
        return
    if not schema.get("site_col") and min(info["class_balance"].values()) < args.folds:
        raise SystemExit(f"The minority class has fewer rows than --folds ({args.folds}).")
    with open(f"{args.out}/schema.json", "w") as fh:
        json.dump(schema, fh, indent=2, default=str)
    thr_mode = args.threshold
    if thr_mode == "auto":
        thr_mode = "prevalence" if info["minority_share"] < 0.35 else "0.5"
    fracs = sorted({float(f) for f in str(args.train_fractions).split(",") if f.strip()} | {1.0})
    if any(f <= 0 or f > 1 for f in fracs):
        raise SystemExit("--train_fractions must be in (0, 1]")

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    variants = ["hybrid", "hybrid_noent", "twin"]
    fold_rows, imp_rows, faith_rows, group_rows, pred_rows, local_rows, lc_rows = [], [], [], [], [], [], []
    importances = {}  # (variant, fold, seed) -> mean |IG| vector
    site = schema.get("site_col")
    if site:
        sites = df[site].astype(str).to_numpy()
        splits = []
        for sname in pd.unique(sites):
            te_i = np.where(sites == sname)[0]
            tr_i = np.where(sites != sname)[0]
            if len(set(y_all[te_i])) < 2 or len(set(y_all[tr_i])) < 2:
                print(f"[cv] skipping site {sname!r}: only one class in the held-out or training part")
                continue
            splits.append((tr_i, te_i))
            print(f"[cv] fold {len(splits) - 1} = test on site {sname!r} ({len(te_i)} rows, "
                  f"{y_all[te_i].mean():.0%} positive)")
        site_names = {i: str(sites[te_i[0]]) for i, (_, te_i) in enumerate(splits)}
        if len(splits) < 2:
            raise SystemExit("Leave-one-site-out needs at least two usable sites.")
    else:
        splits = list(RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats,
                                              random_state=42).split(df, y_all))
        site_names = {}
    n_splits = len(splits)
    t0 = time.time()
    n_cols = None

    def refs(Xtr, ytr, Xte, yte, fold, thr, te_idx=None):
        """Baselines. With te_idx given, their per-row predictions are saved too
        (needed for subgroup and calibration comparisons with the neural models)."""
        rows = []
        for name, clf in [("logreg", LogisticRegression(max_iter=5000)),
                          ("random_forest", RandomForestClassifier(n_estimators=300, random_state=fold))]:
            ts = time.time()
            p = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            rows.append({"fold": fold, "seed": -1, "variant": name, "params": np.nan,
                         "train_s": time.time() - ts, **metrics(yte, p, thr)})
            if te_idx is not None:
                pred_rows.extend({"fold": fold, "seed": -1, "variant": name, "row_id": int(r), "y": int(a),
                                  "p": float(b), "thr": thr} for r, a, b in zip(te_idx, yte, p))
        return rows

    tracker = None
    if args.track_energy:
        try:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(output_dir=args.out, project_name="gqa_net", log_level="error")
            tracker.start()
        except ImportError:
            print("[energy] codecarbon not installed (pip install codecarbon); energy not tracked")

    for fold, (tr, te) in enumerate(splits):
        prep = Preprocessor().fit(df.iloc[tr])
        Xtr, Xte = prep.transform(df.iloc[tr]), prep.transform(df.iloc[te])
        ytr, yte = y_all[tr], y_all[te]
        n_cols = Xtr.shape[1]
        thr = float(ytr.mean()) if thr_mode == "prevalence" else 0.5
        col_feat = prep.col_feature_idx
        col_group = FEATURE_GROUP[col_feat]
        baseline = Xtr.mean(0).astype(np.float32)
        raw = df.iloc[te][FEATURES].reset_index(drop=True)

        rr = refs(Xtr, ytr, Xte, yte, fold, thr, te_idx=te)
        fold_rows += rr
        lc_rows += [{**r, "train_frac": 1.0, "n_train": len(tr)} for r in rr]

        for seed in range(args.seeds):
            for v in variants:
                run_seed = 1000 * fold + seed
                set_seed(run_seed)                       # seeds the weight initialisation too
                model = GQANet(Xtr.shape[1], col_feat, col_group, middle=v, n_layers=args.layers,
                               attention=not args.no_attention, bound_angles=args.bound_angles,
                               noise=args.noise)
                ts = time.time()
                model = train_model(model, Xtr, ytr, seed=run_seed, epochs=args.epochs,
                                    lr=args.lr, batch=args.batch)
                train_s = time.time() - ts
                p = predict(model, Xte)
                pred_rows += [{"fold": fold, "seed": seed, "variant": v, "row_id": int(r), "y": int(a),
                               "p": float(b), "thr": thr} for r, a, b in zip(te, yte, p)]
                m = metrics(yte, p, thr)
                row = {"fold": fold, "seed": seed, "variant": v, "params": count_params(model),
                       "middle_params": model.middle_params, "train_s": train_s, **m}
                fold_rows.append(row)
                lc_rows.append({**row, "train_frac": 1.0, "n_train": len(tr)})
                ig, ig_c = integrated_gradients(model, Xte, baseline, col_feat, steps=args.ig_steps,
                                                return_cols=True)
                for i in range(len(te)):
                    local_rows.append({"fold": fold, "seed": seed, "variant": v, "row_id": int(te[i]),
                                       "y": int(yte[i]), "p": float(p[i]), "thr": thr,
                                       **{f"raw_{f}": raw.at[i, f] for f in FEATURES},
                                       **{f"IG_{f}": float(ig[i, j]) for j, f in enumerate(FEATURES)},
                                       **{f"IGflag_{f}": float(ig_c[i, c]) for f, c in prep.flag_col.items()}})
                if fold == 0 and seed == 0 and v in ("hybrid", "hybrid_noent"):
                    save_circuit_snapshot(model, Xte, yte, p, df.iloc[te], v, args)
                gimp = np.abs(ig).mean(0)
                gimp = gimp / (gimp.sum() + 1e-12)
                importances[(v, fold, seed)] = gimp
                att = mean_attention(model, Xte)
                irow = {"fold": fold, "seed": seed, "variant": v,
                        **{f"IG_{f}": gimp[i] for i, f in enumerate(FEATURES)},
                        **{f"ATT_{f}": att[i] for i, f in enumerate(FEATURES)},
                        "att_vs_ig_spearman": spearmanr(att, gimp)[0] if not args.no_attention else np.nan}
                if args.shap:
                    sub = np.random.default_rng(seed).choice(len(Xte), min(40, len(Xte)), replace=False)
                    sv = np.abs(kernel_shap(model, Xtr, Xte[sub], col_feat)).mean(0)
                    sv = sv / (sv.sum() + 1e-12)
                    irow.update({f"SHAP_{f}": sv[i] for i, f in enumerate(FEATURES)})
                    irow["shap_vs_ig_spearman"] = spearmanr(sv, gimp)[0]
                imp_rows.append(irow)
                group_rows.append({"fold": fold, "seed": seed, "variant": v,
                                   **group_consistency(model, Xtr, Xte, yte, ig,
                                                       attention_on=not args.no_attention)})
                dc = deletion_curve(model, Xte, yte, ig, baseline, col_feat, seed=seed)
                for k, (top, rnd) in dc.items():
                    faith_rows.append({"fold": fold, "seed": seed, "variant": v, "k": k,
                                       "auroc_drop_topk": top, "auroc_drop_randomk": rnd})

        # ---- learning curve: same test fold, smaller training set (performance only)
        for frac in [f for f in fracs if f < 1.0]:
            sub = stratified_subsample(ytr, frac, seed=10_000 + fold)
            Xs, ys = Xtr[sub], ytr[sub]
            # refit preprocessing on the subsample only, so nothing leaks from the unused rows
            prep_s = Preprocessor().fit(df.iloc[tr[sub]])
            Xs, Xte_s = prep_s.transform(df.iloc[tr[sub]]), prep_s.transform(df.iloc[te])
            thr_s = float(ys.mean()) if thr_mode == "prevalence" else 0.5
            lc_rows += [{**r, "train_frac": frac, "n_train": len(sub)}
                        for r in refs(Xs, ys, Xte_s, yte, fold, thr_s)]
            for seed in range(args.seeds):
                for v in variants:
                    run_seed = 1000 * fold + seed + int(frac * 1e6)
                    set_seed(run_seed)
                    model = GQANet(Xs.shape[1], prep_s.col_feature_idx, FEATURE_GROUP[prep_s.col_feature_idx],
                                   middle=v, n_layers=args.layers, attention=not args.no_attention,
                                   bound_angles=args.bound_angles, noise=args.noise)
                    model = train_model(model, Xs, ys, seed=run_seed, epochs=args.epochs, lr=args.lr,
                                        batch=args.batch)
                    lc_rows.append({"fold": fold, "seed": seed, "variant": v, "params": count_params(model),
                                    "middle_params": model.middle_params, "train_frac": frac,
                                    "n_train": len(sub), **metrics(yte, predict(model, Xte_s), thr_s)})
        print(f"[fold {fold + 1}/{n_splits}] done  ({time.time() - t0:.0f}s)")

    energy = None
    if tracker is not None:
        kg = tracker.stop()
        try:
            energy = {"co2_kg": float(kg), "energy_kwh": float(tracker.final_emissions_data.energy_consumed)}
        except Exception:
            energy = {"co2_kg": float(kg) if kg is not None else None}
        print(f"[energy] {energy}")
    perf = pd.DataFrame(fold_rows); imp = pd.DataFrame(imp_rows); faith = pd.DataFrame(faith_rows)
    perf.to_csv(f"{args.out}/performance.csv", index=False)
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(f"{args.out}/learning_curve.csv", index=False)
    imp.to_csv(f"{args.out}/importance.csv", index=False)
    faith.to_csv(f"{args.out}/faithfulness.csv", index=False)
    grp = pd.DataFrame(group_rows)
    grp.to_csv(f"{args.out}/group_consistency.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(f"{args.out}/predictions.csv", index=False)
    pd.DataFrame(local_rows).to_csv(f"{args.out}/local_attributions.csv", index=False)
    with open(f"{args.out}/run_info.json", "w") as fh:
        json.dump({"data": info, "args": vars(args), "threshold_mode": thr_mode, "n_cols": n_cols,
                   "site_folds": site_names,
                   "schema_group_source": schema["group_source"],
                   "runtime_s": round(time.time() - t0), "energy": energy}, fh, indent=2, default=str)

    # ---------------- console summaries ----------------
    print("\n=== Performance (mean ± SD over folds x seeds) ===")
    print(perf.groupby("variant")[["auroc", "auprc", "acc", "bal_acc", "brier", "ece", "params"]]
          .agg(["mean", "std"]).round(4).to_string())

    def paired(a, b, metric="auroc"):
        A = perf[perf.variant == a].sort_values(["fold", "seed"])[metric].to_numpy()
        B = perf[perf.variant == b].sort_values(["fold", "seed"])[metric].to_numpy()
        d = A - B
        p = wilcoxon(A, B).pvalue if np.any(d != 0) else 1.0
        return d.mean(), p

    stats = {}
    print("\n=== Paired Wilcoxon on AUROC ===")
    for a, b in [("hybrid", "twin"), ("hybrid", "hybrid_noent"), ("hybrid_noent", "twin")]:
        md, p = paired(a, b)
        stats[f"{a}_vs_{b}_auroc"] = {"mean_diff": md, "p": p}
        print(f"{a:>13} - {b:<13} mean diff = {md:+.4f}   p = {p:.4f}")

    if len(fracs) > 1:
        print("\n=== Learning curve: mean AUROC by share of training data ===")
        print(lc.pivot_table(index="train_frac", columns="variant", values="auroc", aggfunc="mean")
              .round(3).to_string())

    print("\n=== Explanation agreement: hybrid vs twin (same fold, same seed) ===")
    agree = []
    for (v, f, s), g in importances.items():
        if v == "hybrid" and ("twin", f, s) in importances:
            t = importances[("twin", f, s)]
            agree.append({"spearman": spearmanr(g, t)[0], "kendall": kendalltau(g, t)[0],
                          "top3_jaccard": jaccard_topk(g, t)})
    agree = pd.DataFrame(agree)
    print(agree.agg(["mean", "std"]).round(3).to_string())

    print("\n=== Explanation stability across seeds (mean pairwise Kendall tau, same fold) ===")
    stab = {}
    for v in variants:
        taus = []
        for f in perf["fold"].unique():
            vecs = [importances[(v, f, s)] for s in range(args.seeds) if (v, f, s) in importances]
            taus += [kendalltau(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
        stab[v] = float(np.nanmean(taus)) if taus else np.nan
        print(f"{v:>13}: {stab[v]:.3f}")

    print("\n=== Faithfulness: AUROC drop when top-k vs random-k features are removed ===")
    print(faith.groupby(["variant", "k"])[["auroc_drop_topk", "auroc_drop_randomk"]]
          .mean().round(4).to_string())

    if not args.no_attention:
        print("\n=== Attention vs IG rank agreement (Spearman) ===")
        print(imp.groupby("variant")["att_vs_ig_spearman"].agg(["mean", "std"]).round(3).to_string())

    print("\n=== Global feature importance (mean normalised |IG|, top 15) ===")
    cols = [f"IG_{f}" for f in FEATURES]
    gi = imp.groupby("variant")[cols].mean().T
    print(gi.loc[gi.mean(axis=1).sort_values(ascending=False).index[:15]].round(3).to_string())

    print("\n=== Group (qubit) importance measured three ways (mean, normalised) ===")
    for method, label in [("ATT", "attention summed per group"), ("IG", "|IG| summed per group"),
                          ("ABL", "AUROC drop when the qubit's input is switched off")]:
        if method == "ATT" and args.no_attention:
            continue
        print(f"-- {label}")
        print(grp.groupby("variant")[[f"{method}_{g}" for g in GROUP_NAMES]].mean()
              .rename(columns=lambda c: c.split("_", 1)[1]).round(3).to_string())

    print("\n=== Group consistency: do the three measures agree? (mean over folds x seeds) ===")
    pairs = ["ig_vs_ablation"] if args.no_attention else ["att_vs_ig", "att_vs_ablation", "ig_vs_ablation"]
    cons_cols = [f"{p}_{m}" for p in pairs for m in ("spearman", "kendall", "top1_match")]
    cons = grp.groupby("variant")[cons_cols].mean().round(3)
    print(cons.T.to_string())

    with open(f"{args.out}/summary.json", "w") as fh:
        json.dump({"tests": stats, "stability_kendall": stab,
                   "group_consistency": cons.to_dict(),
                   "hybrid_vs_twin_agreement": agree.mean().to_dict(),
                   "args": vars(args)}, fh, indent=2, default=float)
    print(f"\nSaved results to ./{args.out}/  (total {time.time() - t0:.0f}s)")
    make_report(args.out)


if __name__ == "__main__":
    main()
