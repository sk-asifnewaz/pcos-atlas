"""
Step_0.85_Label_Join.py
Resolves the label↔image joins and the remaining ambiguities.
"""

import os, json
from pathlib import Path
from collections import Counter
import pandas as pd

IMAGE_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
OUT_DIR    = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\inventory")
OUT_DIR.mkdir(parents=True, exist_ok=True)

findings = {}

# =========================================================================
# 1. PCOSGen-train — label↔image join
# =========================================================================
print("=" * 72); print("1. PCOSGen-train label↔image join"); print("=" * 72)

train_root  = IMAGE_ROOT / "3.PCOSGen-train dataset Version v2 by Handa, Palak er al"
train_label = train_root / "class_label.xlsx"
train_lbl   = pd.read_excel(train_label)
train_imgs  = {p.name for p in (train_root / "images").iterdir() if p.is_file()}

print(f"  Label rows: {len(train_lbl)}")
print(f"  Image files: {len(train_imgs)}")
print(f"  Diff: {len(train_lbl) - len(train_imgs)}")

# normalize imagePath to basename for robust matching
train_lbl["imagePath_base"] = train_lbl["imagePath"].astype(str).str.strip().str.split("/").str[-1]
train_lbl["imagePath_base"] = train_lbl["imagePath_base"].str.split("\\").str[-1]

label_paths   = set(train_lbl["imagePath_base"])
images_only   = train_imgs - label_paths
labels_only   = label_paths - train_imgs

print(f"  Images with no label row: {len(images_only)}")
print(f"    examples: {list(images_only)[:5]}")
print(f"  Label rows with no image: {len(labels_only)}")
print(f"    examples: {list(labels_only)[:5]}")

# duplicate imagePath in labels?
dups = train_lbl["imagePath_base"].value_counts()
dups = dups[dups > 1]
print(f"  Duplicate imagePath entries in label file: {len(dups)}")
if len(dups):
    print(f"    examples: {dups.head().to_dict()}")

# class distributions
gen_col = [c for c in train_lbl.columns if "normal or has some abnormality" in c][0]
spe_col = [c for c in train_lbl.columns if "visible or not visible" in c][0]
print(f"\n  'General' class distribution (stripped):")
print(f"    {train_lbl[gen_col].astype(str).str.strip().value_counts().to_dict()}")
print(f"  'Specific' class distribution (stripped):")
print(f"    {train_lbl[spe_col].astype(str).str.strip().value_counts().to_dict()}")

findings["pcosgen_train_join"] = {
    "n_label_rows": len(train_lbl),
    "n_images": len(train_imgs),
    "images_without_labels": len(images_only),
    "labels_without_images": len(labels_only),
    "duplicate_imagePaths": len(dups),
    "general_dist": train_lbl[gen_col].astype(str).str.strip().value_counts().to_dict(),
    "specific_dist": train_lbl[spe_col].astype(str).str.strip().value_counts().to_dict(),
}

# =========================================================================
# 2. PCOSGen-test — label↔image join
# =========================================================================
print("\n" + "=" * 72); print("2. PCOSGen-test label↔image join"); print("=" * 72)

test_root  = IMAGE_ROOT / "4.PCOSGen-test dataset Version v3 by Handa, Palak et al"
test_label = test_root / "class label.csv"
test_lbl   = pd.read_csv(test_label)
test_imgs  = {p.name for p in (test_root / "images").iterdir() if p.is_file()}

print(f"  Label rows: {len(test_lbl)}")
print(f"  Image files: {len(test_imgs)}")

test_lbl["imagePath_base"] = test_lbl["imagePath"].astype(str).str.strip().str.split("/").str[-1]
test_lbl["imagePath_base"] = test_lbl["imagePath_base"].str.split("\\").str[-1]

test_label_paths = set(test_lbl["imagePath_base"])
test_images_only = test_imgs - test_label_paths
test_labels_only = test_label_paths - test_imgs

print(f"  Images with no label row: {len(test_images_only)}")
print(f"    examples: {list(test_images_only)[:5]}")
print(f"  Label rows with no image: {len(test_labels_only)}")
print(f"    examples: {list(test_labels_only)[:5]}")

gen_col_t = [c for c in test_lbl.columns if "normal or has some abnormality" in c][0]
spe_col_t = [c for c in test_lbl.columns if "visible or not visible" in c][0]

print(f"\n  'General' class distribution:")
print(f"    RAW:     {test_lbl[gen_col_t].value_counts().to_dict()}")
print(f"    STRIPPED: {test_lbl[gen_col_t].astype(str).str.strip().value_counts().to_dict()}")
print(f"  'Specific' class distribution:")
print(f"    RAW:     {test_lbl[spe_col_t].value_counts().to_dict()}")
print(f"    STRIPPED: {test_lbl[spe_col_t].astype(str).str.strip().value_counts().to_dict()}")

findings["pcosgen_test_join"] = {
    "n_label_rows": len(test_lbl),
    "n_images": len(test_imgs),
    "images_without_labels": len(test_images_only),
    "labels_without_images": len(test_labels_only),
    "general_dist_stripped": test_lbl[gen_col_t].astype(str).str.strip().value_counts().to_dict(),
    "specific_dist_stripped": test_lbl[spe_col_t].astype(str).str.strip().value_counts().to_dict(),
}

# =========================================================================
# 3. BORAN TOKTAY — label semantics and image format
# =========================================================================
print("\n" + "=" * 72); print("3. BORAN TOKTAY label semantics"); print("=" * 72)

boran = IMAGE_ROOT / "6.PCOS-ultrasound-dataset by BORAN TOKTAY"
for fp in boran.rglob("*.parquet"):
    print(f"\n  File: {fp.name}")
    df = pd.read_parquet(fp)
    print(f"    shape: {df.shape}")
    print(f"    label value counts: {df['label'].value_counts().to_dict()}")
    # image column type
    first_img = df["image"].iloc[0]
    print(f"    image[0] type: {type(first_img)}")
    if isinstance(first_img, dict):
        print(f"      keys: {list(first_img.keys())}")
        if "bytes" in first_img:
            print(f"      bytes len: {len(first_img['bytes'])}")
        if "path" in first_img:
            print(f"      path: {first_img['path']}")
    elif isinstance(first_img, (bytes, bytearray)):
        print(f"      raw bytes len: {len(first_img)}")
    findings[f"boran_{fp.stem}"] = {
        "shape": list(df.shape),
        "label_value_counts": df["label"].value_counts().to_dict(),
        "image_col_type": str(type(first_img)),
    }

# =========================================================================
# 4. Borna — brute-force path resolution
# =========================================================================
print("\n" + "=" * 72); print("4. Borna folder resolution"); print("=" * 72)

print("  All folders in IMAGE_ROOT:")
for p in sorted(IMAGE_ROOT.iterdir()):
    print(f"    {repr(p.name)}")

# find any folder with 'orn' in it (in case of unicode issues)
borna_candidates = [p for p in IMAGE_ROOT.iterdir() if p.is_dir() and "orn" in p.name]
print(f"\n  Folders containing 'orn': {len(borna_candidates)}")
for c in borna_candidates:
    print(f"    {repr(c.name)}")
    files = [p for p in c.rglob("*") if p.is_file()]
    print(f"      files: {len(files)}")
    for fp in files:
        print(f"        {fp.relative_to(c)}  ({fp.stat().st_size} bytes)")
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                preview = fh.read(400)
            print(f"          preview: {preview[:250]}")
        except Exception as e:
            print(f"          (read error: {e})")

out_path = OUT_DIR / "stage0_85_findings.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"\nWrote {out_path}")