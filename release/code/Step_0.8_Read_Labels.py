"""
Step_0.8_Read_Labels.py
Reads the three files Stage 0.75 surfaced:
  1. PCOSGen-train class_label.xlsx
  2. PCOSGen-test class label.csv
  3. BORAN TOKTAY parquet files
  4. Confirms Borna folder existence/content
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
# 1. PCOSGen-train: class_label.xlsx
# =========================================================================
print("=" * 72); print("1. PCOSGen-train class_label.xlsx"); print("=" * 72)

train_label = IMAGE_ROOT / "3.PCOSGen-train dataset Version v2 by Handa, Palak er al" / "class_label.xlsx"
if train_label.exists():
    xls = pd.ExcelFile(train_label)
    print(f"  Sheets: {xls.sheet_names}")
    for sh in xls.sheet_names:
        df = xls.parse(sh)
        print(f"\n  Sheet: {sh}  shape={df.shape}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  First 5 rows:")
        print(df.head().to_string())
        for c in df.columns:
            if df[c].nunique() <= 10:
                print(f"  {c} value counts: {df[c].value_counts().to_dict()}")
        findings[f"pcosgen_train_{sh}"] = {
            "shape": list(df.shape),
            "columns": list(df.columns),
            "head": df.head(3).to_dict(orient="records"),
        }
else:
    print(f"  NOT FOUND: {train_label}")

# =========================================================================
# 2. PCOSGen-test: class label.csv
# =========================================================================
print("\n" + "=" * 72); print("2. PCOSGen-test class label.csv"); print("=" * 72)

test_label = IMAGE_ROOT / "4.PCOSGen-test dataset Version v3 by Handa, Palak et al" / "class label.csv"
if test_label.exists():
    df = pd.read_csv(test_label)
    print(f"  shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  First 5 rows:")
    print(df.head().to_string())
    for c in df.columns:
        if df[c].nunique() <= 10:
            print(f"  {c} value counts: {df[c].value_counts().to_dict()}")
    findings["pcosgen_test"] = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "head": df.head(3).to_dict(orient="records"),
    }
else:
    print(f"  NOT FOUND: {test_label}")

# =========================================================================
# 3. BORAN TOKTAY parquet files
# =========================================================================
print("\n" + "=" * 72); print("3. BORAN TOKTAY parquet files"); print("=" * 72)

boran = IMAGE_ROOT / "6.PCOS-ultrasound-dataset by BORAN TOKTAY"
if boran.exists():
    for fp in list(boran.rglob("*.parquet")):
        print(f"\n  File: {fp.relative_to(boran)}  ({fp.stat().st_size/1024:.1f} KB)")
        try:
            df = pd.read_parquet(fp)
            print(f"  shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            print(f"  dtypes:\n{df.dtypes}")
            # label distribution if a "label" column exists
            for c in df.columns:
                if c.lower() in ("label", "labels", "class", "target", "diagnosis"):
                    if df[c].nunique() <= 20:
                        print(f"  {c} value counts: {df[c].value_counts().to_dict()}")
                    else:
                        print(f"  {c}: {df[c].nunique()} unique values, sample={df[c].head().tolist()}")
            # image column check
            for c in df.columns:
                if "image" in c.lower() or "img" in c.lower():
                    print(f"  {c} first element type: {type(df[c].iloc[0])}")
                    if hasattr(df[c].iloc[0], "keys"):
                        print(f"    keys: {list(df[c].iloc[0].keys())}")
                        print(f"    bytes len: {len(df[c].iloc[0].get('bytes', b''))}")
            findings[f"boran_{fp.stem}"] = {
                "shape": list(df.shape),
                "columns": list(df.columns),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            }
        except Exception as e:
            print(f"  ERROR reading: {e}")
            findings[f"boran_{fp.stem}"] = {"error": str(e)}
else:
    print(f"  Folder NOT FOUND: {boran}")

# =========================================================================
# 4. Borna folder — resolve path and list contents
# =========================================================================
print("\n" + "=" * 72); print("4. Borna folder resolution"); print("=" * 72)

# try a few candidate path spellings in case of trailing spaces / char encoding
candidates = []
for p in IMAGE_ROOT.iterdir():
    if p.is_dir() and "Borna" in p.name:
        candidates.append(p)
print(f"  Folders matching 'Borna': {len(candidates)}")
for c in candidates:
    print(f"    {c.name}")
    print(f"      path repr: {repr(str(c))}")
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

out_path = OUT_DIR / "stage0_8_findings.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"\nWrote {out_path}")