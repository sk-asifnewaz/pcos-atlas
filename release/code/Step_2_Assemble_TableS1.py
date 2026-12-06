"""
Step_2_Assemble_TableS1.py
Assemble the combined verification atlas (paper Table S1) from the tabular and
image halves, plus any multimodal entry the gate produces.

Inputs (all optional except the first two):
  atlas/atlas_tabular_final.csv          Stage 1a verdicts
  atlas/atlas_image.csv                  Stage 1b image verification
  atlas/atlas_crossdataset.csv           Step_1b2 cross-dataset overlap
  Multimodal/out/atlas_multimodal.csv    Step_1c gate row, when available

Output:
  atlas/TableS1_verification_atlas.csv
  atlas/TableS1_summary.md

The paper reports the collapsed 4-way tabular taxonomy; the fine-grained
verdict stays in this CSV.
"""

import json
from pathlib import Path

import pandas as pd

ATLAS = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
MULTI = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Multimodal\out")

# 9 fine verdicts -> 4 paper-level groups (handoff section 8.3)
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

# Image datasets excluded on evidence from Stage 0.5-0.85.
IMAGE_EXCLUSIONS = {
    "ibadeus": ("excluded_shortcut", "metadata-only AUROC 0.989; width AUROC 0.940; "
                                    "Grad-CAM on UI overlay; byte-identical to Indirani"),
    "Anagha_Choudhari": ("excluded_sourcing_artifact", "metadata-only AUROC 1.000; "
                                                      "aspect_ratio AUROC 1.000"),
}


def main():
    rows = []

    tab_path = ATLAS / "atlas_tabular_final.csv"
    if tab_path.exists():
        tab = pd.read_csv(tab_path)
        for _, r in tab.iterrows():
            fine = r["verdict"]
            rows.append({
                "modality": "tabular",
                "dataset": r["dataset"],
                "n_rows": r["n_rows"],
                "n_cols": r["n_cols"],
                "target": r["target"],
                "base_rate": r["base_rate"],
                "auroc": r["synthetic_auroc"],
                "max_purity": r["max_purity_observed"],
                "top_feature": r["top_purity_feature"],
                "n_within_dup_excess": None,
                "pct_within_dup": r["pct_duplicate_rows"],
                "n_cross_split_pairs": None,
                "pct_cross_split_overlap": None,
                "fine_verdict": fine,
                "paper_group": COLLAPSE.get(fine, "unmapped"),
                "included": True,
                "exclusion_reason": "",
                "verdict_reason": r["verdict_reason"],
            })
        print(f"tabular: {len(tab)} rows")
    else:
        print("WARNING: atlas_tabular_final.csv not found")

    img_path = ATLAS / "atlas_image.csv"
    cross_path = ATLAS / "atlas_crossdataset.csv"
    cross = {}
    if cross_path.exists():
        cx = pd.read_csv(cross_path)
        for _, r in cx.iterrows():
            cross[(r["dataset_a"], r["dataset_b"])] = r
            cross[(r["dataset_b"], r["dataset_a"])] = r

    if img_path.exists():
        img = pd.read_csv(img_path)
        for _, r in img.iterrows():
            name = r["dataset"]
            status, reason = IMAGE_EXCLUSIONS.get(name, ("included", ""))
            if name == "Borna" and not reason:
                reason = "cleanest image dataset; 0 cross-split leakage"
            rows.append({
                "modality": "image",
                "dataset": name,
                "n_rows": r["n_images"],
                "n_cols": None,
                "target": r.get("splits"),
                "base_rate": None,
                "auroc": None,
                "max_purity": None,
                "top_feature": None,
                "n_within_dup_excess": r["n_within_dup_excess"],
                "pct_within_dup": r["pct_within_dup"],
                "n_cross_split_pairs": r["n_cross_split_pairs"],
                "pct_cross_split_overlap": r["pct_cross_split_overlap"],
                "fine_verdict": status,
                "paper_group": ("excluded" if status.startswith("excluded")
                                else "image_retained"),
                "included": not status.startswith("excluded"),
                "exclusion_reason": reason,
                "verdict_reason": (
                    f"{r['n_unique_after_dedup']} unique after dedup; "
                    f"{r['n_cross_split_pairs']} cross-split pairs"
                ),
            })
        print(f"image: {len(img)} rows")

    multi_path = MULTI / "atlas_multimodal.csv"
    if multi_path.exists():
        mm = pd.read_csv(multi_path)
        for _, r in mm.iterrows():
            rows.append({
                "modality": "multimodal",
                "dataset": r["dataset"],
                "n_rows": r.get("n_images"),
                "n_cols": r.get("n_clinical_rows"),
                "target": "PCOS/Non-PCOS",
                "base_rate": None,
                "auroc": r.get("clinical_auroc"),
                "max_purity": None,
                "top_feature": r.get("clinical_top_feature"),
                "n_within_dup_excess": r.get("n_within_dup_excess"),
                "pct_within_dup": r.get("pct_within_dup"),
                "n_cross_split_pairs": r.get("n_patients_across_splits"),
                "pct_cross_split_overlap": None,
                "fine_verdict": r.get("overall_gate"),
                "paper_group": "multimodal_pending",
                "included": r.get("overall_gate") == "VERIFIED",
                "exclusion_reason": "" if r.get("overall_gate") == "VERIFIED" else r.get("overall_gate"),
                "verdict_reason": f"license={r.get('license')}; join={r.get('join_status')}",
            })
        print(f"multimodal: {len(mm)} rows")
    else:
        print("multimodal: not yet available (Step_1c gate not run)")

    df = pd.DataFrame(rows)
    out_csv = ATLAS / "TableS1_verification_atlas.csv"
    df.to_csv(out_csv, index=False)

    # ---- summary markdown ----
    tab_df = df[df.modality == "tabular"]
    img_df = df[df.modality == "image"]

    lines = []
    lines.append("# Table S1 — Verification Atlas Summary\n")
    lines.append(f"Generated by `Step_2_Assemble_TableS1.py`. "
                 f"Rows: **{len(df)}** ({len(tab_df)} tabular, {len(img_df)} image, "
                 f"{len(df) - len(tab_df) - len(img_df)} multimodal).\n")

    lines.append("\n## Tabular — 4-way collapsed taxonomy\n")
    if len(tab_df):
        lines.append(tab_df.groupby("paper_group").size().rename("n").reset_index()
                     .to_markdown(index=False))

    lines.append("\n## Image — deduplication and split leakage\n")
    if len(img_df):
        cols = ["dataset", "n_rows", "n_within_dup_excess", "pct_within_dup",
                "n_cross_split_pairs", "pct_cross_split_overlap", "fine_verdict"]
        lines.append(img_df[cols].to_markdown(index=False))

    lines.append("\n## Headline numbers\n")
    if len(img_df):
        inc = img_df[img_df.included == True]
        leaked = inc[inc.n_cross_split_pairs.fillna(0) > 0]
        lines.append(f"- Image datasets with **cross-split leakage**: "
                     f"**{len(leaked)} of {len(inc)}** included datasets")
        lines.append(f"- Total **cross-split near-duplicate pairs**: "
                     f"**{int(inc.n_cross_split_pairs.fillna(0).sum()):,}**")
        lines.append(f"- Mean **within-dataset duplicate excess**: "
                     f"**{inc.pct_within_dup.fillna(0).mean():.1f}%**")
    if len(tab_df):
        lines.append(f"- Tabular datasets that are **label-derived or synthetic**: "
                     f"**{int((tab_df.paper_group == 'label_derived_or_synthetic').sum())} "
                     f"of {len(tab_df)}**")

    summary = "\n".join(lines) + "\n"
    out_md = ATLAS / "TableS1_summary.md"
    out_md.write_text(summary, encoding="utf-8")

    print(f"\nWrote {out_csv}")
    print(f"Wrote {out_md}")
    print("\n" + summary)


if __name__ == "__main__":
    main()
