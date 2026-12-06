"""
Step_1a_finalize_Tabular.py
Applies corrected verdict taxonomy to the v2 tabular atlas.
Output: atlas_tabular_final.csv (paper Table S1, tabular half).
"""

import pandas as pd
from pathlib import Path

ATLAS_DIR = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")

# Explicit verdicts — three-signal rule with expert review.
# format: dataset -> (verdict, reason)
MANUAL_VERDICTS = {
    "Samiksha_Dalvi":      ("nonlinear_synthetic",
                            "AUROC 0.996 but every feature has lift 0.0 — AND-rule signature"),
    "Ankush_Panday":       ("low_signal",
                            "AUROC 0.499 — features and label uncorrelated"),
    "Michael_Mendiola_Sy": ("low_signal_corrupted",
                            "AUROC 0.498; 16 of 52 columns contain physiologically impossible negative values"),
    "Kottarathil_full":    ("real_with_leakage",
                            "AUROC 0.939; Follicle No. (L/R) leak PCOM criterion into OD target"),
    "Kottarathil_infertil":("low_signal",
                            "AUROC 0.577; only 3 real features present"),
    "hasaanrana":          ("multi_class_moderate",
                            "3 target values (1 malformed); Hyperandrogenism purity 0.867"),
    "Sahil_Koli":          ("low_signal",
                            "AUROC 0.840; self-report only"),
    "Saba_Zafar_Sheet2":   ("tautological",
                            "No. Ovarian Cysts purity 1.000 — literal restatement of Phenotype"),
    "Chaabouni":           ("real_with_leakage",
                            "AUROC 0.937; E2 (downstream of anovulation) is the strongest correlate"),
    "MD_Abdul_Kaium":      ("preprocessing_suspect",
                            "AUROC 0.973 with max purity 0.847; description states label-aware feature selection before split"),
    "Kurdistan":           ("multi_class_real",
                            "9 etiology classes; no single feature separates (max purity 0.446)"),
    "Shaurya_Srivastava":  ("low_signal",
                            "AUROC 0.790"),
    "Puspita_UserProfile": ("low_signal",
                            "AUROC 0.599; 8.2% prevalence; features mostly noise"),
    "Lucas_Souza_Soares":  ("tautological",
                            "Antral_Follicle_Count purity 1.000; AUROC 1.000"),
    "Gawron":              ("multi_class_real_rotterdam_labeled",
                            "Explicit Rotterdam criteria columns present (Hyperandrogenism / Androgen criteria / Ovary criterion)"),
    "Talukder":            ("tautological",
                            "polycystic_ovaries purity 0.906; AUROC 1.000"),
}

df = pd.read_csv(ATLAS_DIR / "atlas_tabular_v2.csv")

# strip the v2 verdict; replace with corrected
df = df.drop(columns=["synthetic_verdict"], errors="ignore")

df["verdict"] = df["dataset"].map(lambda d: MANUAL_VERDICTS.get(d, ("unknown", ""))[0])
df["verdict_reason"] = df["dataset"].map(lambda d: MANUAL_VERDICTS.get(d, ("unknown", ""))[1])

# preserve v2 output for reproducibility, but out of the way
v2 = pd.read_csv(ATLAS_DIR / "atlas_tabular_v2.csv")
hist_dir = ATLAS_DIR / "pipeline_history"
hist_dir.mkdir(exist_ok=True)
v2.to_csv(hist_dir / "atlas_tabular_v2_raw.csv", index=False)

df.to_csv(ATLAS_DIR / "atlas_tabular_final.csv", index=False)
print(f"Wrote {ATLAS_DIR / 'atlas_tabular_final.csv'}")
print(f"Archived raw v2 to {hist_dir / 'atlas_tabular_v2_raw.csv'}")
print(f"\nVerdict distribution:")
print(df["verdict"].value_counts().to_string())