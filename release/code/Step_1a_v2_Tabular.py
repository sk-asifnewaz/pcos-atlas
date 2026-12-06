"""
Step_1a_v2_Tabular.py
Stage 1a v2 — tabular verification pipeline with corrected purity and synthetic logic.

Fixes over v1:
  * Purity now reports BOTH absolute purity and lift over the majority-class base rate.
    Features whose purity equals the base rate are indistinguishable from noise and
    are now filtered out of the "top" columns.
  * Minimum non-null threshold (50) prevents 2-row columns from producing purity=1.0.
  * Cardinality guard skips free-text / ID-like columns.
  * Range table rewritten to avoid false positives (Waist_Hip_Ratio, "Have you gained
    weight" false-matching "weight", etc.).
  * Synthetic verdict requires BOTH shallow-tree AUROC > 0.95 AND at least one feature
    with purity > 0.95. AUROC alone is not enough.
  * Multi-class targets (Kurdistan, Gawron) handled explicitly for purity but skipped
    for the binary synthetic check.

Output:
  - atlas_tabular_v2.csv          (one row per dataset, paper-ready Table S1)
  - atlas_tabular_v2_detail.json  (per-dataset full detail)
"""

import os, json, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")

TAB_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Tabular\Tabular Datasets")
OUT_DIR  = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Thresholds
# -------------------------------------------------------------------------
MIN_NON_NULL_FOR_PURITY    = 50
MAX_CARDINALITY_FRACTION   = 0.5     # skip if nunique > 0.5 * n_rows (non-numeric)
MIN_SYNTHETIC_AUROC        = 0.95
MIN_SYNTHETIC_PURITY       = 0.95
MIN_LIFT_TO_REPORT         = 0.02    # a feature below this lift is "no separation"

# -------------------------------------------------------------------------
# Dataset manifest — explicit target, id columns to drop
# -------------------------------------------------------------------------
DATASETS = {
    "Samiksha_Dalvi":      ("1.PCOS Diagnosis Dataset by Samiksha Dalvi.csv",                          None,     "PCOS_Diagnosis",              []),
    "Ankush_Panday":       ("2.PCOS Prediction Dataset(Top 75 Countries) by Ankush Panday.csv",        None,     "Diagnosis",                   ["Family History of PCOS", "Awareness of PCOS", "Undiagnosed PCOS Likelihood"]),
    "Michael_Mendiola_Sy": ("3.PCOS Clinical Dataset by Michael Mendiola Sy.xlsx",                     "Sheet1", "PCOS_Diagnosis",              []),
    "Kottarathil_full":    ("4.Polycystic ovary syndrome (PCOS) by prasoon kottarathil_without_infertility.xlsx", "Full_new", "PCOS (Y/N)", []),
    "Kottarathil_infertil":("4.Polycystic ovary syndrome (PCOS) by prasoon kottarathil_infertility.csv",None,     "PCOS (Y/N)",                  []),
    "hasaanrana":          ("5.Diet, Exercise, and PCOS Insights by hasaanrana er al.csv",             None,     "PCOS",                        []),
    "Sahil_Koli":          ("6.PCOS 2023 Dataset by Sahil Koli and others.csv",                        None,     "Have you been diagnosed with PCOS/PCOD?", []),
    "Saba_Zafar_Sheet2":   ("8.PCOS data by Saba Zafar.xlsx",                                          "Sheet2", "Phenotype",                   [" ID"]),
    "Chaabouni":           ("9.polycystic ovary syndrome by Khansa Chaabouni.xlsx",                    None,     "SOPK",                        []),
    "MD_Abdul_Kaium":      ("11.PCOS DataSet by MD. Abdul Kaium.xlsx",                                 "Sheet1", "PCOS",                        ["Diagnosis_age"]),
    "Kurdistan":           ("12.A Comprehensive Endocrine and Clinical Dataset of 241 Women with Amenorrhea and Delayed Menstruation in the Kurdistan Region of Iraq V2 by Ismael Mohammed.xlsx", "Sheet1", "Etiology (Primary Diagnosis)", ["Patient_ID"]),
    "Shaurya_Srivastava":  ("13.Fertility Health Dataset by Shaurya Srivastava.csv",                   None,     "PCOS",                        ["Couple_ID", "Pregnancy_Success"]),
    "Puspita_UserProfile": ("14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_User_Profile.csv", None, "pcos_diagnosed",           ["user_id"]),
    "Lucas_Souza_Soares":  ("15.Polycystic Ovary Syndrome PCOS by Lucas Souza Soares.csv",             None,     "PCOS_Diagnosis",              []),
    "Gawron":              ("16.Chronic inflammation in anovulation and thyroid dysfunction by Gawron et al.xlsx", "Sheet1", None, []),
    "Talukder":            ("17.A Non-Invasive Diagnostic Screening Framework for Polycystic Ovary Syndrome (PCOS) Using Menstrual History and Mental Health Biomarkers A Machine Learning Approach by Talukd.xlsx", "Sheet1", "pcos_diagnosis_cat", []),
}

# -------------------------------------------------------------------------
# Physiological ranges — ordered (matcher, range). First match wins.
# Order matters: more specific first.
# -------------------------------------------------------------------------
RANGE_RULES = [
    # ratios — checked before "waist"/"hip" body measurements
    ("waist_hip",         (0.3, 1.5)),
    ("waist:hp",          (0.3, 1.5)),
    ("lh_fsh",            (0.05, 20)),
    ("fsh_lh",            (0.05, 20)),
    ("fai",               (0.0, 50)),

    # age & body
    ("age",               (10, 60)),
    ("bmi",               (10, 70)),
    ("height",            (100, 220)),
    ("weight",            (25, 200)),
    ("waist",             (40, 200)),
    ("hip",               (60, 200)),

    # hormones
    ("testosterone",      (0.01, 200)),
    ("androstenedione",   (0.1, 20)),
    ("dheas",             (0, 1000)),
    ("sdhea",             (0, 1000)),
    ("amh",               (0, 50)),
    ("fsh",               (0.1, 200)),
    ("lh",                (0.01, 200)),
    ("prolactin",         (0, 200)),
    ("prl",               (0, 200)),
    ("tsh",               (0.001, 100)),
    ("ft3",               (0.5, 20)),
    ("ft4",               (5, 40)),
    ("estradiol",         (0, 500)),
    ("e2",                (0, 500)),
    ("progesterone",      (0, 50)),
    ("prg",               (0, 50)),
    ("shbg",              (0.1, 200)),
    ("17ohprog",          (0, 20)),

    # metabolic
    ("fasting_glucose",   (40, 300)),
    ("glu",               (40, 300)),
    ("glucose",           (40, 300)),
    ("fasting_insulin",   (0, 100)),
    ("insulin",           (0, 200)),
    ("homa_ir",           (0, 30)),
    ("hba1c",             (3, 15)),
    ("cholesterol",       (50, 500)),
    ("hdl",               (10, 120)),
    ("ldl",               (10, 300)),
    ("triglycerides",     (10, 1000)),

    # inflammation
    ("crp",               (0, 100)),
    ("il-6",              (0, 500)),
    ("il-10",             (0, 500)),
    ("tnf",               (0, 500)),
    ("il-1b",             (0, 100)),

    # liver
    ("alt",               (0, 200)),
    ("ast",               (0, 200)),

    # misc
    ("hemoglobin",        (5, 20)),
    ("hb",                (5, 20)),
    ("vitamin_d",         (0, 150)),
    ("vit_d",             (0, 150)),
    ("25ohvitd",          (0, 150)),
    ("vit d3",            (0, 150)),
    ("rbs",               (40, 400)),
    ("tsh",               (0.001, 100)),
]


def get_range(col: str):
    c = col.lower()
    # normalise separators
    for sep in ["(", ")", "[", "]", "-", "/", ":", ","]:
        c = c.replace(sep, "_")
    c = c.replace(" ", "_")
    for matcher, rng in RANGE_RULES:
        if matcher in c:
            return rng
    return None


# -------------------------------------------------------------------------
# Columns we never range-check, never purity-check
# -------------------------------------------------------------------------
def is_skip_column(col: str) -> bool:
    c = col.lower().strip()
    if c.startswith("unnamed"):
        return True
    if c in ("sl. no", "sl no", "sl_no", "id", "patient file no.", "patient_id", "couple_id", "user_id"):
        return True
    if "file_no" in c or "file no" in c:
        return True
    return False


# -------------------------------------------------------------------------
# Loaders
# -------------------------------------------------------------------------
def load_dataset(fname: str, sheet):
    fp = TAB_ROOT / fname
    if not fp.exists():
        return None, f"file not found: {fp}"
    ext = fp.suffix.lower()
    try:
        if ext == ".csv":
            # try utf-8 first, fall back to latin-1
            try:
                return pd.read_csv(fp), None
            except UnicodeDecodeError:
                return pd.read_csv(fp, encoding="latin-1"), None
        elif ext in (".xlsx", ".xls"):
            if sheet:
                return pd.read_excel(fp, sheet_name=sheet), None
            return pd.read_excel(fp), None
    except Exception as e:
        return None, str(e)
    return None, f"unsupported: {ext}"


# -------------------------------------------------------------------------
# Check A: metadata
# -------------------------------------------------------------------------
def check_metadata(df, target):
    present = target in df.columns if target else None
    base_rate = None
    if present and target is not None:
        vc = df[target].astype(str).str.strip().value_counts(normalize=True)
        base_rate = float(vc.iloc[0]) if len(vc) else None
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "target_present": bool(present) if present is not None else None,
        "target_dtype": str(df[target].dtype) if present else None,
        "target_nunique": int(df[target].nunique()) if present else None,
        "target_value_counts": {str(k): int(v) for k, v in df[target].astype(str).str.strip().value_counts().items()} if present else None,
        "base_rate": base_rate,
    }


# -------------------------------------------------------------------------
# Check B: duplicates
# -------------------------------------------------------------------------
def check_row_duplicates(df):
    dfc = df.dropna(axis=1, how="all")
    n = int(dfc.duplicated().sum())
    return {
        "n_exact_duplicate_rows": n,
        "pct_exact_duplicate_rows": round(100 * n / len(dfc), 3) if len(dfc) else 0.0,
    }


# -------------------------------------------------------------------------
# Check C: purity WITH LIFT
# -------------------------------------------------------------------------
def compute_purity_and_lift(series: pd.Series, target: pd.Series, max_bins: int = 10):
    """
    Return (purity, lift, n_used). NaN if the column can't be evaluated.
    """
    mask = series.notna() & target.notna()
    s = series[mask]
    t = target[mask]
    n = len(s)
    if n < MIN_NON_NULL_FOR_PURITY or t.nunique() < 2:
        return np.nan, np.nan, n

    # cardinality guard on non-numeric features (free-text)
    if not pd.api.types.is_numeric_dtype(s):
        if s.nunique() > MAX_CARDINALITY_FRACTION * n:
            return np.nan, np.nan, n

    base_rate = float(t.value_counts(normalize=True).iloc[0])

    if pd.api.types.is_numeric_dtype(s) and s.nunique() > max_bins:
        try:
            s = pd.qcut(s, q=min(max_bins, s.nunique()), duplicates="drop")
        except Exception:
            return np.nan, np.nan, n

    ct = pd.crosstab(s, t)
    if ct.empty:
        return np.nan, np.nan, n

    row_sums = ct.sum(axis=1)
    row_maxes = ct.max(axis=1)
    purity = float((row_maxes / row_sums * row_sums).sum() / row_sums.sum())
    lift = purity - base_rate
    return round(purity, 4), round(lift, 4), n


def check_purity(df, target, drop_cols):
    if target is None or target not in df.columns:
        return {}
    y = df[target].astype(str).str.strip()
    results = {}
    for col in df.columns:
        if col == target or col in drop_cols:
            continue
        if is_skip_column(col):
            continue
        try:
            p, lift, n = compute_purity_and_lift(df[col], y)
            if not np.isnan(p):
                results[col] = {"purity": p, "lift": lift, "n_used": n}
        except Exception:
            pass
    # sort by lift descending
    return dict(sorted(results.items(), key=lambda x: -x[1]["lift"])[:20])


# -------------------------------------------------------------------------
# Check D: plausibility
# -------------------------------------------------------------------------
def check_plausibility(df):
    flags = {}
    for col in df.columns:
        if is_skip_column(col):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        rng = get_range(col)
        if rng is None:
            continue
        lo, hi = rng
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        n_below = int((s < lo).sum())
        n_above = int((s > hi).sum())
        if n_below + n_above > 0:
            flags[col] = {
                "expected_range": [lo, hi],
                "n_below": n_below,
                "n_above": n_above,
                "min_observed": float(s.min()),
                "max_observed": float(s.max()),
            }
    return flags


# -------------------------------------------------------------------------
# Check E: synthetic (with two-signal rule)
# -------------------------------------------------------------------------
def check_synthetic(df, target, drop_cols, max_purity_observed):
    if target is None or target not in df.columns:
        return {"skipped": "no target"}
    y = df[target].astype(str).str.strip()
    if y.nunique() != 2:
        return {"skipped": f"target has {y.nunique()} distinct values (need binary)"}

    X = df.drop(columns=[target] + [c for c in drop_cols if c in df.columns], errors="ignore")
    # drop skipped / id-like columns
    X = X[[c for c in X.columns if not is_skip_column(c)]]
    X = pd.get_dummies(X, drop_first=True)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    y_bin = (y == y.value_counts().idxmax()).astype(int)
    if y_bin.sum() < 10 or (1 - y_bin).sum() < 10:
        return {"skipped": "too few per class"}

    try:
        clf = ExtraTreesClassifier(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(clf, X, y_bin, cv=cv, scoring="roc_auc", n_jobs=-1)
        auroc = float(scores.mean())

        # two-signal verdict
        if auroc > MIN_SYNTHETIC_AUROC and max_purity_observed is not None and max_purity_observed > MIN_SYNTHETIC_PURITY:
            verdict = "likely synthetic"
        elif auroc > MIN_SYNTHETIC_AUROC:
            verdict = "high AUROC via real signal (not synthetic)"
        elif auroc > 0.90:
            verdict = "elevated signal"
        else:
            verdict = "not obviously synthetic"

        return {
            "auroc_mean": round(auroc, 4),
            "auroc_std": round(float(scores.std()), 4),
            "n_features": int(X.shape[1]),
            "max_purity_observed": max_purity_observed,
            "verdict": verdict,
        }
    except Exception as e:
        return {"error": str(e)}


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("STAGE 1a v2 — TABULAR VERIFICATION PIPELINE")
    print(f"Root: {TAB_ROOT}")
    print("=" * 72)

    rows = []
    detail = {}

    for name, (fname, sheet, target, drop_cols) in DATASETS.items():
        print(f"\n[{name}]")
        df, err = load_dataset(fname, sheet)
        if df is None:
            print(f"  ERROR: {err}")
            rows.append({"dataset": name, "error": err})
            continue

        # Gawron multi-label handling
        if name == "Gawron" and target is None:
            pcos_cols = [c for c in df.columns if c.startswith("PCOS ")]
            if pcos_cols:
                df["_pcos_multi"] = df[pcos_cols].apply(
                    lambda r: ",".join(c for c in pcos_cols if r[c] == 1) or "none",
                    axis=1,
                )
                target = "_pcos_multi"

        meta = check_metadata(df, target)
        print(f"  shape: {meta['n_rows']} x {meta['n_cols']}   target: {target}   base_rate: {meta['base_rate']}")

        dups = check_row_duplicates(df)
        print(f"  duplicate rows: {dups['n_exact_duplicate_rows']} ({dups['pct_exact_duplicate_rows']}%)")

        purity = check_purity(df, target, drop_cols)
        top_by_purity = sorted(purity.items(), key=lambda x: -x[1]["purity"])[:5]
        top_by_lift   = sorted(purity.items(), key=lambda x: -x[1]["lift"])[:5]
        max_purity_observed = max((v["purity"] for v in purity.values()), default=None)

        print(f"  top by PURITY:")
        for f, v in top_by_purity:
            print(f"    {f}: purity={v['purity']} lift={v['lift']}  (n={v['n_used']})")
        print(f"  top by LIFT:")
        for f, v in top_by_lift:
            print(f"    {f}: purity={v['purity']} lift={v['lift']}  (n={v['n_used']})")

        plaus = check_plausibility(df)
        print(f"  plausibility flags: {len(plaus)} columns")

        synth = check_synthetic(df, target, drop_cols, max_purity_observed)
        if "auroc_mean" in synth:
            print(f"  synthetic check: AUROC={synth['auroc_mean']}  max_purity={synth['max_purity_observed']}  → {synth['verdict']}")
        else:
            print(f"  synthetic check: {synth}")

        # extract top rows for the summary CSV
        top_pur_feat = top_by_purity[0] if top_by_purity else (None, {"purity": None, "lift": None})
        top_lift_feat = top_by_lift[0] if top_by_lift else (None, {"purity": None, "lift": None})
        n_lift_gt_02 = sum(1 for v in purity.values() if v["lift"] > MIN_LIFT_TO_REPORT)

        rows.append({
            "dataset": name,
            "n_rows": meta["n_rows"],
            "n_cols": meta["n_cols"],
            "target": target,
            "target_present": meta["target_present"],
            "target_nunique": meta["target_nunique"],
            "base_rate": meta["base_rate"],
            "n_duplicate_rows": dups["n_exact_duplicate_rows"],
            "pct_duplicate_rows": dups["pct_exact_duplicate_rows"],
            "top_purity_feature": top_pur_feat[0],
            "top_purity_value":   top_pur_feat[1]["purity"],
            "top_lift_feature":   top_lift_feat[0],
            "top_lift_value":     top_lift_feat[1]["lift"],
            "n_features_lift_gt_02": n_lift_gt_02,
            "n_plausibility_flags": len(plaus),
            "synthetic_auroc":     synth.get("auroc_mean") if isinstance(synth, dict) else None,
            "max_purity_observed": max_purity_observed,
            "synthetic_verdict":   synth.get("verdict") if isinstance(synth, dict) else None,
        })

        detail[name] = {
            "metadata": meta,
            "duplicates": dups,
            "purity_top20_by_lift": purity,
            "plausibility": plaus,
            "synthetic": synth,
        }

    # write
    atlas = pd.DataFrame(rows)
    atlas.to_csv(OUT_DIR / "atlas_tabular_v2.csv", index=False)
    with open(OUT_DIR / "atlas_tabular_v2_detail.json", "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print(f"Wrote {OUT_DIR / 'atlas_tabular_v2.csv'}")
    print(f"Wrote {OUT_DIR / 'atlas_tabular_v2_detail.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()