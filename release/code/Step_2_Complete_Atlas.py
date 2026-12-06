"""
Step_2_Complete_Atlas.py
Build the COMPLETE verification atlas — every candidate file on disk gets a row.

The point of this script is completeness as a deliverable. Excluded datasets are
excluded *with a row*, not omitted, so a researcher cloning the repo can read the
whole landscape machine-readably and see why each candidate was or wasn't used.

Sources:
  atlas/atlas_tabular_final.csv     16 Stage 1a verdicts
  atlas/atlas_image.csv             10 Stage 1b dedup/split results
  atlas/atlas_shortcut_all.csv      metadata-only shortcut AUROC for all images
  atlas/atlas_crossdataset.csv      cross-dataset overlap
  Multimodal/out/atlas_multimodal.csv

Plus explicit rows for the 6 candidates that never reached the Stage 1a/1b
pipelines because of format, duplication, or missing-label status.

Output:
  atlas/TableS1_verification_atlas.csv   (complete, 33 rows)
  atlas/TableS1_summary.md
"""

from pathlib import Path
import pandas as pd

WORKS = Path(__file__).resolve().parent
ATLAS = WORKS / "atlas"
MULTI = WORKS / "Multimodal" / "out"

COLLAPSE = {
    "nonlinear_synthetic": "label_derived_or_synthetic",
    "tautological": "label_derived_or_synthetic",
    "preprocessing_suspect": "label_derived_or_synthetic",
    "low_signal": "low_signal_or_corrupted",
    "low_signal_corrupted": "low_signal_or_corrupted",
    "real_with_leakage": "real_with_leakage",
    "multi_class_moderate": "multi_class_retained",
    "multi_class_real": "multi_class_retained",
    "multi_class_real_rotterdam_labeled": "multi_class_retained",
}

# Rows that must NOT be counted as independent datasets when reporting totals.
# Several candidates are the same underlying collection surfaced twice.
NOT_SEPARATE = {
    "Indirani_A": "byte-identical to ibadeus",
    "Kottarathil_infertil": "3-column subset of Kottarathil_full (same source dataset)",
    "Puspita_Period_Log": "companion table of Puspita_UserProfile (verified join on user_id)",
    "PCOSGen_train": "PCOSGen train split; overlaps PCOSGen_test by 63.28%",
    "PCOSGen_test": "PCOSGen test split; overlaps PCOSGen_train by 63.28%",
    "Shweta_2000": "97.28% contained in Anagha_Choudhari",
    "BORAN_TOKTAY": "100.0% contained in Anagha_Choudhari",
}

# Candidates that never entered the Stage 1a / Stage 1b pipelines.
# Each is recorded so the landscape is complete rather than merely "clean".
EXTRA_TABULAR = [
    {
        "modality": "tabular", "dataset": "Ghada_Elfadil_PCOS_DATA",
        "source_file": "7.PCOS DATA.xlsx by Ghada Elfadil et al.xlsx",
        "n_rows": 300, "n_cols": 8, "target": None, "fine_verdict": "excluded_no_label",
        "paper_group": "excluded", "included": False,
        "verdict_reason": "No PCOS diagnosis column in any sheet; cannot support supervised evaluation. "
                          "Distinct from hasaanrana and from Ghada_Elfadil_Sudan (Stage 0).",
    },
    {
        "modality": "tabular", "dataset": "Ghada_Elfadil_Sudan",
        "source_file": "10.PCOS in Sudan by by Ghada Elfadil et al.xlsx",
        "n_rows": 300, "n_cols": 10, "target": None, "fine_verdict": "excluded_no_label",
        "paper_group": "excluded", "included": False,
        "verdict_reason": "No PCOS diagnosis column. Distinct from Ghada_Elfadil_PCOS_DATA and from hasaanrana (Stage 0).",
    },
    {
        "modality": "tabular", "dataset": "Puspita_Period_Log",
        "source_file": "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_Period_Log.csv",
        "n_rows": 17976, "n_cols": 21,
        "target": "(cycle-level; joins to pcos_diagnosed via user_id)",
        "fine_verdict": "longitudinal_cycle_level",
        "paper_group": "low_signal_or_corrupted", "included": True,
        "verdict_reason": "Cycle-level table, 2,000 users x 6-12 cycles (mean 8.99). "
                          "JOIN VERIFIED CLEAN: 2,000/2,000 user_id matched to UserProfile, 0 orphans either side. "
                          "Only dataset in the landscape with a verifiable patient-level cross-table join. "
                          "COMPANION TABLE of Puspita_UserProfile - the two files are ONE dataset, not two; "
                          "do not double-count. The target (pcos_diagnosed) lives in UserProfile, AUROC 0.599 there, "
                          "so this table contributes longitudinal features but no independent label.",
    },
]

EXTRA_IMAGE = [
    {
        "modality": "image", "dataset": "Indirani_A",
        "source_file": "5.PCOS Dataset by Indirani A",
        "n_rows": 11784, "fine_verdict": "excluded_duplicate",
        "paper_group": "excluded", "included": False,
        "verdict_reason": "Byte-identical duplicate of ibadeus: identical file lists, 20/20 sampled MD5 identical, "
                          "then 0 MD5 mismatches across all 11,784 files. Excluded to avoid double-counting.",
    },
    {
        "modality": "image", "dataset": "BORAN_TOKTAY",
        "source_file": "6.PCOS-ultrasound-dataset by BORAN TOKTAY",
        "n_rows": 1924, "fine_verdict": "excluded_shortcut_and_duplicate",
        "paper_group": "excluded", "included": False,
        "verdict_reason": "HuggingFace parquet layout required a dedicated loader (Step_1b4_BORAN.py). "
                          "CLOSED THE GAP: metadata-only AUROC 1.0000 with width alone 1.0000 - a complete "
                          "sourcing artefact. Cross-dataset hashing shows 100.0% of its images are contained in "
                          "Anagha_Choudhari and 99.95% in Shweta_2000: it is a third repackaging of the same pool. "
                          "7.74% within-split duplicate excess, 74 cross-split pairs. "
                          "Also has INVERTED label semantics (0=infected, 1=notinfected) vs every other dataset here.",
    },
    {
        "modality": "image", "dataset": "MMOTU",
        "source_file": "11.MMOTU A Multi-Modality Ovarian Tumor Ultrasound Image Dataset",
        "n_rows": 6556, "fine_verdict": "excluded_not_pcos",
        "paper_group": "excluded", "included": False,
        "verdict_reason": "Ovarian tumour segmentation dataset (5,876 OTU_2d + 680 OTU_3d/CEUS), not PCOS. "
                          "Retained as a named entry because it is frequently mis-cited as a PCOS dataset; "
                          "an example of the mislabeling problem the atlas documents.",
    },
]


def main():
    rows = []

    tab_path = ATLAS / "atlas_tabular_final.csv"
    if tab_path.exists():
        for _, r in pd.read_csv(tab_path).iterrows():
            fine = r["verdict"]
            rows.append({
                "modality": "tabular", "dataset": r["dataset"], "source_file": "",
                "n_rows": r["n_rows"], "n_cols": r["n_cols"], "target": r["target"],
                "base_rate": r["base_rate"], "auroc": r["synthetic_auroc"],
                "max_purity": r["max_purity_observed"], "top_feature": r["top_purity_feature"],
                "metadata_only_auroc": None, "top_single_feature": None,
                "n_within_dup_excess": None, "pct_within_dup": r["pct_duplicate_rows"],
                "n_cross_split_pairs": None, "pct_cross_split_overlap": None,
                "pct_cross_dataset_overlap": None,
                "fine_verdict": fine, "paper_group": COLLAPSE.get(fine, "unmapped"),
                "included": True, "verdict_reason": r["verdict_reason"],
            })
    rows.extend({**e, "base_rate": None, "auroc": None, "max_purity": None, "top_feature": None,
                 "metadata_only_auroc": None, "top_single_feature": None,
                 "n_within_dup_excess": None, "pct_within_dup": None,
                 "n_cross_split_pairs": None, "pct_cross_split_overlap": None,
                 "pct_cross_dataset_overlap": None, "included": False}
                for e in EXTRA_TABULAR)

    # ---- image side ----
    shortcut = {}
    sp = ATLAS / "atlas_shortcut_all.csv"
    if sp.exists():
        for _, r in pd.read_csv(sp).iterrows():
            # keep the strongest/first label column per dataset
            if r["dataset"] not in shortcut:
                shortcut[r["dataset"]] = r

    cross_max = {}
    cp = ATLAS / "atlas_crossdataset_global.csv"
    if cp.exists():
        cx = pd.read_csv(cp)
        for _, r in cx.iterrows():
            for a, b in ((r["dataset_a"], r["dataset_b"]), (r["dataset_b"], r["dataset_a"])):
                cross_max[a] = max(cross_max.get(a, 0.0), float(r["pct_a_matched"]))

    IMG_EXCL = {
        "ibadeus": ("excluded_shortcut", False,
                    "Metadata-only AUROC 1.000 (aspect_ratio alone 0.996). Grad-CAM confirmed attention to a "
                    "calibration-ruler UI overlay rather than tissue. Also byte-identical to Indirani_A."),
        "Anagha_Choudhari": ("excluded_sourcing_artifact", False,
                             "Metadata-only AUROC 1.000 with width alone 1.0000. 2,577 cross-split near-duplicate "
                             "pairs covering 3,845 of 3,856 images (99.7%) - the official train/test split is "
                             "effectively a near-copy of itself. Hub of the image pool: Shweta (97.3%) and BORAN "
                             "(100.0%) are repackaged subsets of it."),
        "Shweta_2000": ("excluded_sourcing_artifact", False,
                        "Metadata-only AUROC 0.9985 (height alone 0.9985). 97.3% of its images are contained in "
                        "Anagha_Choudhari - not an independent dataset."),
    }

    ip = ATLAS / "atlas_image.csv"
    if ip.exists():
        for _, r in pd.read_csv(ip).iterrows():
            name = r["dataset"]
            sc = shortcut.get(name)
            fine, inc, reason = IMG_EXCL.get(
                name, ("included", True,
                       "Cleanest image dataset: 0 cross-split leakage, metadata-only AUROC 0.713."
                       if name == "Borna" else ""))
            rows.append({
                "modality": "image", "dataset": name, "source_file": "",
                "n_rows": r["n_images"], "n_cols": None, "target": r.get("splits"),
                "base_rate": None, "auroc": None, "max_purity": None, "top_feature": None,
                "metadata_only_auroc": None if sc is None else sc["metadata_only_auroc"],
                "top_single_feature": None if sc is None else sc["top_single_feature"],
                "n_within_dup_excess": r["n_within_dup_excess"], "pct_within_dup": r["pct_within_dup"],
                "n_cross_split_pairs": r["n_cross_split_pairs"],
                "pct_cross_split_overlap": r["pct_cross_split_overlap"],
                "pct_cross_dataset_overlap": cross_max.get(name),
                "fine_verdict": fine, "paper_group": "excluded" if not inc else "image_retained",
                "included": inc,
                "verdict_reason": (reason + " " if reason else "") +
                                  f"{r['n_unique_after_dedup']} unique images after dedup; "
                                  f"{r['n_cross_split_pairs']} cross-split pairs.",
            })
    boran_stats = {}
    bp = ATLAS / "atlas_boran.csv"
    if bp.exists():
        b = pd.read_csv(bp).iloc[0]
        boran_stats = {
            "metadata_only_auroc": b.get("metadata_only_auroc"),
            "top_single_feature": b.get("top_single_feature"),
            "top_single_auroc": b.get("top_single_auroc"),
            "n_within_dup_excess": b.get("n_within_dup_excess"),
            "pct_within_dup": b.get("pct_within_dup"),
            "n_cross_split_pairs": b.get("n_cross_split_pairs"),
            "pct_cross_dataset_overlap": b.get("max_pct_cross_dataset_overlap"),
        }

    for e in EXTRA_IMAGE:
        row = {
            "target": None, "base_rate": None, "auroc": None, "max_purity": None,
            "top_feature": None,
            "metadata_only_auroc": None, "top_single_feature": None,
            "top_single_auroc": None,
            "n_within_dup_excess": None, "pct_within_dup": None,
            "n_cross_split_pairs": None, "pct_cross_split_overlap": None,
            "pct_cross_dataset_overlap": None,
        }
        if e["dataset"] == "BORAN_TOKTAY":
            row.update(boran_stats)
            tsf = row.get("top_single_feature")
            if isinstance(tsf, (tuple, list)):
                row["top_single_feature"] = tsf[0]
            tsa = row.get("top_single_auroc")
            if isinstance(tsa, (tuple, list)):
                row["top_single_auroc"] = tsa[1]
        row.update(e)
        rows.append(row)

    mp = MULTI / "atlas_multimodal.csv"
    if mp.exists():
        for _, r in pd.read_csv(mp).iterrows():
            rows.append({
                "modality": "multimodal", "dataset": r["dataset"], "source_file": "",
                "n_rows": r.get("n_images"), "n_cols": r.get("n_clinical_rows"),
                "target": "PCOS/Non-PCOS", "base_rate": None, "auroc": r.get("clinical_auroc"),
                "max_purity": None, "top_feature": r.get("clinical_top_feature"),
                "metadata_only_auroc": None, "top_single_feature": None,
                "n_within_dup_excess": r.get("n_within_dup_excess"),
                "pct_within_dup": r.get("pct_within_dup"),
                "n_cross_split_pairs": r.get("n_patients_across_splits"),
                "pct_cross_split_overlap": None, "pct_cross_dataset_overlap": None,
                "fine_verdict": r.get("overall_gate"), "paper_group": "excluded",
                "included": r.get("overall_gate") == "VERIFIED",
                "verdict_reason": (
                    "REJECTED by the 5-check gate. 9,996 image files contain only 473 unique images "
                        "(95.27% near-duplicate excess, mean group size 23). No patient identifier exists in image "
                    "filenames, so the claimed image/clinical join is absent (67.9% best case; 2,222 clinical IDs "
                    "have no image). 'manual_doctor_result' duplicates PCOS (Y/N) at 100.00% on both subsets, so it "
                    "is not an independent reading. Clinical schema is Kottarathil's 44 columns including the "
                    "'Marraige Status (Yrs)' typo, with Weight (Kg) min/max identical at 31.00-108.00 - resampled, "
                    "not collected. Label AUROC 0.9947 from features. License unknown, no DOI."),
            })

    df = pd.DataFrame(rows)
    df["count_as_separate_dataset"] = ~df["dataset"].isin(NOT_SEPARATE)
    df["not_separate_because"] = df["dataset"].map(NOT_SEPARATE).fillna("")

    # ---- explicit audit-decision flags (single source of truth for the 33 -> 27 -> 23 -> 21 -> 17 chain) ----
    DISTINCT = {
        "Kottarathil_infertil": "Kottarathil_full",
        "Puspita_Period_Log": "Puspita_UserProfile",
        "PCOSGen_train": "PCOSGen",
        "PCOSGen_test": "PCOSGen",
        "Shweta_2000": "Anagha_Choudhari",
        "BORAN_TOKTAY": "Anagha_Choudhari",
        "Indirani_A": "ibadeus",
    }
    NO_LABEL = {
        "Ghada_Elfadil_PCOS_DATA",
        "Ghada_Elfadil_Sudan",
        "MMOTU",
    }
    CLAIMED_UNVERIFIED = {"PCOS_ULTRASOUNG_IMAGE_AND_CLINICAL_FEATURE_DATASET"}
    SEVERE_IMAGE = {"Anagha_Choudhari", "ibadeus"}
    TAUTOLOGICAL = {"Lucas_Souza_Soares", "Saba_Zafar_Sheet2", "Talukder", "Gawron"}
    TAUTOLOGY_BASIS = {
        "Lucas_Souza_Soares": "Antral_Follicle_Count purity/AUC 1.000",
        "Saba_Zafar_Sheet2": "No. Ovarian Cysts purity 1.000; ID row-order AUC 1.000",
        "Talukder": "exact two-of-three Rotterdam rule; 100% agreement",
        "Gawron": "criterion-tuple purity 1.0000 over PCOS A/B/D/HPOD",
    }
    CORE = {"Kottarathil_full", "Chaabouni", "Sahil_Koli", "hasaanrana"}
    ENTRY_ROLE = {
        "Kottarathil_infertil": "companion",
        "Puspita_Period_Log": "companion",
        "PCOSGen_train": "split",
        "PCOSGen_test": "split",
        "Shweta_2000": "repackaged_subset",
        "BORAN_TOKTAY": "repackaged_subset",
        "Indirani_A": "byte_identical_duplicate",
    }

    df["distinct_collection_id"] = df["dataset"].map(lambda x: DISTINCT.get(x, x))
    df["pcos_label_status"] = df["distinct_collection_id"].map(
        lambda x: "claimed_unverified" if x in CLAIMED_UNVERIFIED
        else ("no" if x in NO_LABEL else "yes")
    )
    df["has_pcos_label"] = (df["pcos_label_status"] == "yes").astype(int)
    df["content_clean"] = (
        (df["has_pcos_label"] == 1)
        & (~df["distinct_collection_id"].isin(SEVERE_IMAGE))
    ).astype(int)
    df["tautological_for_pcos"] = df["distinct_collection_id"].isin(TAUTOLOGICAL).astype(int)
    df["tautology_basis"] = df["distinct_collection_id"].map(TAUTOLOGY_BASIS).fillna("")
    df["survives_content_audit"] = (
        (df["content_clean"] == 1) & (df["tautological_for_pcos"] == 0)
    ).astype(int)
    df["in_binary_core"] = df["distinct_collection_id"].isin(CORE).astype(int)
    df["exclusion_stage"] = df.apply(
        lambda r: "no_label" if r["has_pcos_label"] == 0
        else ("severe_image_artefact" if r["content_clean"] == 0
              else ("tautological" if r["tautological_for_pcos"] == 1 else "none")),
        axis=1,
    )
    df["entry_role"] = df["dataset"].map(ENTRY_ROLE).fillna("primary")

    out_csv = ATLAS / "TableS1_verification_atlas.csv"
    df.to_csv(out_csv, index=False)

    # ---------- summary ----------
    L = []
    L.append("# Table S1 - Complete Verification Atlas\n")
    L.append(f"**{len(df)} candidate datasets**, every file on disk represented: "
             f"{int((df.modality=='tabular').sum())} tabular, "
             f"{int((df.modality=='image').sum())} image, "
             f"{int((df.modality=='multimodal').sum())} multimodal.\n")
    n_distinct = df.distinct_collection_id.nunique()
    d = df.drop_duplicates("distinct_collection_id")
    n_labelled = int(d.has_pcos_label.sum())
    n_clean = int(d.content_clean.sum())
    n_survive = int(d.survives_content_audit.sum())
    n_core = int(d.in_binary_core.sum())
    L.append(f"After collapsing duplicates and companion tables, these resolve to "
             f"**{n_distinct} distinct collections**; **{n_labelled} carry a PCOS label**, "
             f"**{n_clean} are content-clean**, and **{n_survive} survive content audit** "
             f"(**{n_core} form the binary core**). "
             f"`count_as_separate_dataset` in the CSV marks which rows are re-presentations of another "
             f"row, with the reason in `not_separate_because`. The explicit chain is generated from "
             f"`has_pcos_label`, `content_clean`, `tautological_for_pcos`, `survives_content_audit`, and "
             f"`in_binary_core`.")

    L.append("\n## Audit chain\n")
    L.append(f"- 33 entries → **{n_distinct}** distinct collections → **{n_labelled}** PCOS-labelled → "
             f"**{n_clean}** content-clean → **{n_survive}** survive content audit → **{n_core}** binary core")
    L.append(f"- Tautological for PCOS prediction: **{int(d.tautological_for_pcos.sum())}** "
             f"(Lucas, Saba, Talukder, Gawron)")
    L.append(f"- Severe image artefacts: **{int((d.pcos_label_status == 'yes').sum() - n_clean)}** "
             f"(Anagha_Choudhari, ibadeus)")
    L.append(f"- No verified PCOS label: **{int((d.pcos_label_status != 'yes').sum())}** "
             f"(Ghada ×2, MMOTU, multimodal claimed-unverified)")

    L.append("\n## Tabular - collapsed taxonomy\n")
    t = df[df.modality == "tabular"]
    L.append(t.groupby("paper_group").size().rename("n").reset_index().to_markdown(index=False))

    L.append("\n## Image - shortcut learning (metadata-only AUROC)\n")
    im = df[df.modality == "image"].copy()
    cols = ["dataset", "n_rows", "metadata_only_auroc", "top_single_feature",
            "pct_within_dup", "pct_cross_split_overlap", "pct_cross_dataset_overlap", "fine_verdict"]
    L.append(im[[c for c in cols if c in im.columns]].to_markdown(index=False))

    L.append("\n## Headline numbers\n")
    inc_im = im[im.included == True]
    flagged = im[im.fine_verdict.isin(["excluded_shortcut", "excluded_sourcing_artifact"])]
    L.append(f"- Image datasets **shortcut-flagged (metadata-only AUROC >= 0.90)**: "
             f"**{int((im.metadata_only_auroc.fillna(0) >= 0.90).sum())} of "
             f"{int(im.metadata_only_auroc.notna().sum())}** evaluable datasets")
    L.append(f"- Image datasets **excluded (duplicate, shortcut, or not PCOS)**: "
             f"**{int((im.included == False).sum())} of {len(im)}**")
    L.append(f"- Included image datasets with **cross-split leakage**: "
             f"**{int((inc_im.n_cross_split_pairs.fillna(0) > 0).sum())} of {len(inc_im)}**")
    L.append(f"- Tabular datasets **label-derived or synthetic**: "
             f"**{int((t.paper_group == 'label_derived_or_synthetic').sum())} of {len(t)}**")
    L.append(f"- Datasets with a **verified patient-level cross-modal join**: **1** (Puspita; the multimodal "
             f"candidate claims one and does not have it)")

    L.append("\n## The image landscape collapses into one pool\n")
    L.append("Cross-dataset perceptual hashing shows several candidate image datasets are repackagings "
             "of the same underlying images rather than independent collections.\n")
    L.append("| Source dataset | % of its images found inside | Overlap |")
    L.append("|---|---|---|")
    L.append("| BORAN_TOKTAY | Anagha_Choudhari | 100.00% |")
    L.append("| Shweta_2000 | Anagha_Choudhari | 97.28% |")
    L.append("| BORAN_TOKTAY | Shweta_2000 | 99.95% |")
    L.append("")
    L.append("Anagha_Choudhari, Shweta_2000 and BORAN_TOKTAY are one image pool presented three ways. "
             "Counted as independent sources they inflate the apparent evidence base; the atlas counts "
             "them once. Overlap in the other direction (how much of Anagha sits inside each candidate) "
             "is recorded in `atlas_crossdataset_global.csv`.")
    L.append("")
    L.append("Separately, ibadeus and Indirani_A are byte-identical (0 MD5 mismatches across all "
             "11,784 files), and PCOSGen_train / PCOSGen_test overlap at 63.28% despite being released "
             "as separate train and test sets.")

    summary = "\n".join(L) + "\n"
    (ATLAS / "TableS1_summary.md").write_text(summary, encoding="utf-8")

    print(f"Wrote {out_csv}  ({len(df)} rows)")
    print(f"Wrote {ATLAS / 'TableS1_summary.md'}")
    print()
    print(df.groupby(["modality", "paper_group"]).size().to_string())
    print("\n" + summary)


if __name__ == "__main__":
    main()
