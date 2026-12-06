"""
New analyses required by review round 2.

A. Per-feature single-feature AUROC  -> can purity alone support "tautology"?
B. Missingness-only probe            -> the Katarynczuk test the paper motivates itself with
C. Values-only vs values+missingness -> the layered attenuation sequence
D. Label-shuffle negative control    -> is the probe calibrated?
E. Minimal feature pair for Samiksha_Dalvi -> XOR/parity evidence

Writes Works/atlas/atlas_probe_v2.csv and atlas_probe_v2_detail.json
"""
from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORKS = Path(__file__).resolve().parent
OUT = WORKS / "atlas"
RAW = WORKS / "Tabular" / "Tabular Datasets"
OUT.mkdir(parents=True, exist_ok=True)

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

CLF = lambda: ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
CV = lambda: StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# (key, filename, sheet, target column, binary?)
SETS = [
    ("Samiksha_Dalvi",      "1.PCOS Diagnosis Dataset by Samiksha Dalvi.csv", None, "PCOS_Diagnosis", True),
    ("Ankush_Panday",       "2.PCOS Prediction Dataset(Top 75 Countries) by Ankush Panday.csv", None, "Diagnosis", True),
    ("Mendiola_Sy",         "3.PCOS Clinical Dataset by Michael Mendiola Sy.xlsx", "Sheet1", "PCOS_Diagnosis", True),
    ("Kottarathil",         "4.Polycystic ovary syndrome (PCOS) by prasoon kottarathil_without_infertility.xlsx", "Full_new", "PCOS (Y/N)", True),
    ("hasaanrana",          "5.Diet, Exercise, and PCOS Insights by hasaanrana er al.csv", None, "PCOS", False),
    ("Sahil_Koli",          "6.PCOS 2023 Dataset by Sahil Koli and others.csv", None, "Have you been diagnosed with PCOS/PCOD?", True),
    ("Saba_Zafar",          "8.PCOS data by Saba Zafar.xlsx", "Sheet2", "Phenotype", True),
    ("Chaabouni",           "9.polycystic ovary syndrome by Khansa Chaabouni.xlsx", "vitD09_02_18donnees.spv", "SOPK", True),
    ("MD_Abdul_Kaium",      "11.PCOS DataSet by MD. Abdul Kaium.xlsx", "Sheet1", "PCOS", True),
    ("Shaurya_Srivastava",  "13.Fertility Health Dataset by Shaurya Srivastava.csv", None, "PCOS", True),
    ("Puspita",             "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_User_Profile.csv", None, "pcos_diagnosed", True),
    ("Lucas_Souza_Soares",  "15.Polycystic Ovary Syndrome PCOS by Lucas Souza Soares.csv", None, "PCOS_Diagnosis", True),
    ("Talukder",            "17.A Non-Invasive Diagnostic Screening Framework for Polycystic Ovary Syndrome (PCOS) Using Menstrual History and Me.xlsx", "Sheet1", "pcos_diagnosis_cat", True),
]


def load(fn, sheet):
    p = RAW / fn
    if not p.exists():
        cands = list(RAW.glob(fn.split(".")[0] + "*"))
        if not cands:
            return None
        p = cands[0]
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet or 0)
    return pd.read_csv(p)


def to_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def single_feature_aurocs(df, y):
    """Univariate AUROC per feature. Uses direction-free max(AUC, 1-AUC)."""
    out = []
    for c in df.columns:
        x = to_numeric(df[c])
        m = x.notna() & y.notna()
        if m.sum() < 50:
            continue
        if x[m].nunique() < 2:
            continue
        try:
            a = roc_auc_score(y[m].astype(int), x[m])
        except Exception:
            continue
        out.append((c, round(max(a, 1 - a), 4), int(m.sum()), int(x[m].nunique())))
    out.sort(key=lambda t: -t[1])
    return out


def probe(X, y, label=""):
    """5-fold stratified ExtraTrees AUROC with a label-shuffle control."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return None
    try:
        s = cross_val_score(CLF(), X, y, cv=CV(), scoring="roc_auc")
        a, sd = float(np.mean(s)), float(np.std(s))
    except Exception:
        return None
    rng = np.random.default_rng(0)
    yp = rng.permutation(y)
    try:
        null = float(np.mean(cross_val_score(CLF(), X, yp, cv=CV(), scoring="roc_auc")))
    except Exception:
        null = float("nan")
    return {"probe": label, "auroc": round(a, 4), "sd": round(sd, 4),
            "label_shuffle_control": round(null, 4), "n": int(len(y))}


def main():
    rows, detail = [], {}
    for key, fn, sheet, target, binary in SETS:
        df = load(fn, sheet)
        if df is None or target not in df.columns:
            print(f"[skip] {key}: target {target!r} not found")
            continue
        y = to_numeric(df[target])
        feats = df.drop(columns=[target])
        d = {"n_rows": int(len(df)), "n_cols": int(feats.shape[1]), "target": target,
             "binary": binary}

        # ---- A. per-feature single AUROC -------------------------------
        if binary and y.nunique() == 2:
            sf = single_feature_aurocs(feats, y)
            d["single_feature_auroc_top5"] = sf[:5]
            d["max_single_feature_auroc"] = sf[0][1] if sf else None
            d["max_single_feature_name"] = sf[0][0] if sf else None
            d["n_features_auroc_ge_095"] = sum(1 for t in sf if t[1] >= 0.95)
        else:
            d["single_feature_auroc_top5"] = []
            d["max_single_feature_auroc"] = None

        # ---- B/C. missingness-only vs values ---------------------------
        mask = feats.isna().astype(float).values
        vals = feats.apply(to_numeric)
        vals_imp = vals.fillna(vals.median(numeric_only=True)).fillna(0).values
        combined = np.hstack([vals_imp, mask])

        if binary and y.nunique() == 2 and y.notna().sum() >= 60:
            yy = y.fillna(0).astype(int).values
            # restrict to rows with a real label
            keep = y.notna().values
            for lab, X in (("missingness_only", mask),
                           ("values_only", vals_imp),
                           ("values_plus_missingness", combined)):
                r = probe(X[keep], yy[keep], lab)
                if r:
                    d[lab] = r
            # ---- D. negative control is inside probe() -----------------

        # ---- E. minimal feature pair (XOR test) ------------------------
        if key == "Samiksha_Dalvi" and binary:
            sub = feats.apply(to_numeric)
            cols = [c for c in sub.columns if sub[c].nunique() > 1]
            best = []
            for r in (1, 2, 3):
                hit = None
                for combo in combinations(cols, r):
                    Xc = sub[list(combo)].fillna(0).values
                    if not np.isfinite(Xc).all():
                        continue
                    try:
                        a = float(np.mean(cross_val_score(CLF(), Xc, yy if 'yy' in dir() else y.fillna(0).astype(int).values,
                                                          cv=CV(), scoring="roc_auc")))
                    except Exception:
                        continue
                    if hit is None or a > hit[1]:
                        hit = (combo, round(a, 4))
                if hit:
                    best.append({"size": r, "best_combo": list(hit[0]), "auroc": hit[1]})
                if hit and hit[1] >= 0.99:
                    break
            d["minimal_feature_subset"] = best

        rows.append({"dataset": key, **{k: v for k, v in d.items()
                                        if k in ("n_rows", "n_cols", "target", "binary",
                                                 "max_single_feature_auroc", "max_single_feature_name")}})
        detail[key] = d
        msf = d.get("max_single_feature_auroc")
        mo = d.get("missingness_only", {}).get("auroc")
        vo = d.get("values_only", {}).get("auroc")
        ns = d.get("label_shuffle_control")
        print(f"{key:22} n={d['n_rows']:>6}  maxFeatAUC={msf}  missOnly={mo}  valuesOnly={vo}")

    pd.DataFrame(rows).to_csv(OUT / "atlas_probe_v2.csv", index=False)
    (OUT / "atlas_probe_v2_detail.json").write_text(json.dumps(detail, indent=2, default=str), encoding="utf-8")
    print("\nwrote", OUT / "atlas_probe_v2.csv")
    print("wrote", OUT / "atlas_probe_v2_detail.json")


if __name__ == "__main__":
    main()
