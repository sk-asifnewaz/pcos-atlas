"""
04_inventory_followup2.py
Resolves the three remaining ambiguities from Stage 0.5.
"""

import os, sys, json, hashlib
from pathlib import Path
from collections import Counter
import pandas as pd

IMAGE_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
OUT_DIR    = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\inventory")
OUT_DIR.mkdir(parents=True, exist_ok=True)

findings = {}

# =========================================================================
# 1. PCOSGen — search for ANY non-image file in the Zenodo extraction
# =========================================================================
print("=" * 72); print("1. PCOSGen — search for metadata/label files"); print("=" * 72)

for name in ["3.PCOSGen-train dataset Version v2 by Handa, Palak er al",
             "4.PCOSGen-test dataset Version v3 by Handa, Palak et al"]:
    folder = IMAGE_ROOT / name
    print(f"\n{name}")
    non_image = []
    for r, d, files in os.walk(folder):
        for f in files:
            fp = Path(r) / f
            if fp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                non_image.append((str(fp.relative_to(folder)), fp.stat().st_size))
    print(f"  Non-image files: {len(non_image)}")
    for rel, sz in non_image:
        print(f"    {rel}  ({sz} bytes)")
        # print preview
        try:
            with open(folder / rel, "rb") as fh:
                head = fh.read(500)
            print(f"      preview: {head[:300]}")
        except Exception as e:
            print(f"      (could not read: {e})")
    findings[name] = {"non_image_files": non_image}

# also check the parent dir one level up, in case extraction dumped metadata beside the folder
parent = IMAGE_ROOT.parent
print(f"\nParent directory {parent} — any loose metadata files?")
for f in parent.iterdir():
    if f.is_file():
        print(f"  {f.name}  ({f.stat().st_size} bytes)")

# =========================================================================
# 2. BORAN TOKTAY — read parquet directly with pandas
# =========================================================================
print("\n" + "=" * 72); print("2. BORAN TOKTAY — parquet/arrow inspection"); print("=" * 72)

boran = IMAGE_ROOT / "6.PCOS-ultrasound-dataset by BORAN TOKTAY"
if boran.exists():
    parquet_files = list(boran.rglob("*.parquet")) + list(boran.rglob("*.arrow"))
    print(f"  Found {len(parquet_files)} parquet/arrow files")
    for fp in parquet_files[:5]:
        print(f"    {fp.relative_to(boran)}  ({fp.stat().st_size / 1024:.1f} KB)")
        try:
            if fp.suffix == ".parquet":
                df = pd.read_parquet(fp)
                print(f"      shape: {df.shape}")
                print(f"      columns: {list(df.columns)}")
                if "label" in df.columns:
                    print(f"      label distribution: {df['label'].value_counts().to_dict()}")
                if "image" in df.columns:
                    print(f"      image column dtype: {df['image'].dtype}")
                    print(f"      first image: {type(df['image'].iloc[0])}")
            else:
                # arrow
                import pyarrow as pa
                tbl = pa.ipc.open_file(fp).read_all()
                print(f"      arrow table: {tbl.num_rows} rows, {tbl.num_columns} cols")
        except Exception as e:
            print(f"      (could not read: {e})")
    findings["boran_toktay"] = {"n_parquet_files": len(parquet_files)}

# =========================================================================
# 3. Borna — inspect the two mystery files
# =========================================================================
print("\n" + "=" * 72); print("3. Borna folder — inspect the two files"); print("=" * 72)

borna = IMAGE_ROOT / "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al"
if borna.exists():
    files = [p for p in borna.rglob("*") if p.is_file()]
    print(f"  Found {len(files)} files")
    for fp in files:
        print(f"    {fp.relative_to(borna)}  ({fp.stat().st_size} bytes)")
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read(500)
            print(f"      preview: {content[:300]}")
        except Exception:
            pass

# =========================================================================
# 4. Full hash comparison — Indirani vs ibadeus (all 11,784 files)
# =========================================================================
print("\n" + "=" * 72); print("4. Indirani vs ibadeus — FULL hash comparison"); print("=" * 72)

ibadeus_root  = IMAGE_ROOT / "2.PCOS-XAI Ultrasound Real-World Training Dataset by ibadeus"
indirani_root = IMAGE_ROOT / "5.PCOS Dataset by Indirani A"

def md5(fp, chunk=1 << 20):
    h = hashlib.md5()
    with open(fp, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def walk_files(root):
    out = []
    for r, d, files in os.walk(root):
        for f in files:
            out.append(Path(r).relative_to(root) / f)
    return sorted(out)

ib_files = walk_files(ibadeus_root)
in_files = walk_files(indirani_root)

print(f"  ibadeus: {len(ib_files)} files")
print(f"  Indirani: {len(in_files)} files")

if ib_files == in_files:
    print("  File lists identical. Hashing all files...")
    mismatches = 0
    for i, rel in enumerate(ib_files, 1):
        if i % 2000 == 0:
            print(f"    hashed {i}/{len(ib_files)}")
        if md5(ibadeus_root / rel) != md5(indirani_root / rel):
            mismatches += 1
    print(f"\n  RESULT: {len(ib_files)} files compared, {mismatches} MD5 mismatches")
    findings["indirani_vs_ibadeus_full"] = {
        "n_files": len(ib_files),
        "n_mismatches": mismatches,
        "identical": mismatches == 0,
    }

out_path = OUT_DIR / "stage0_75_findings.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"\nWrote {out_path}")