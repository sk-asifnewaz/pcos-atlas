"""
03_inventory_followup.py
Stage 0.5 of the PCOS dataset verification protocol.
Resolves the ambiguities flagged by the Stage 0 inventory.

Specifically:
  1. PCOSGen filenames — are class labels embedded in the prefix?
  2. BORAN TOKTAY parquet — what's actually in the HF-format files?
  3. Borna folder — is it really empty, or did the download fail?
  4. Lucas Souza Soares vs Samiksha Dalvi — same generator?
  5. Saba Zafar Sheet1 vs Sheet2 — identical rows modulo encoding?
  6. Indirani vs ibadeus — same file paths / same bytes per image?
  7. Puspita Chowdhury — verify join between Period_Log and User_Profile

Read-only. Does not modify anything.
"""

import os, re, json, hashlib, csv
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

IMAGE_ROOT   = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
TABULAR_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Tabular\Tabular Datasets")
OUT_DIR      = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\inventory")
OUT_DIR.mkdir(parents=True, exist_ok=True)

findings = {}

# =========================================================================
# 1. PCOSGen — are labels embedded in filenames?
# =========================================================================
print("=" * 72); print("1. PCOSGen filename analysis"); print("=" * 72)

def analyze_pcosgen(folder):
    images = sorted([p for p in folder.rglob("*.jpg")])
    # extract prefix: everything before the first 'image' or the trailing number
    prefixes = []
    for p in images[:1000]:
        stem = p.stem
        m = re.match(r"^(\d+)image", stem)
        if m:
            prefixes.append(m.group(1))
        else:
            prefixes.append("NOMATCH")
    return Counter(prefixes), len(images)

for name in ["3.PCOSGen-train dataset Version v2 by Handa, Palak er al",
             "4.PCOSGen-test dataset Version v3 by Handa, Palak et al"]:
    folder = IMAGE_ROOT / name
    if not folder.exists():
        findings[name] = {"error": "folder not found"}
        continue
    prefixes, n = analyze_pcosgen(folder)
    print(f"\n{name}")
    print(f"  Total images: {n}")
    print(f"  Distinct filename prefixes (first 1000 scanned): {dict(prefixes)}")
    findings[name] = {
        "n_images": n,
        "prefixes_sample": dict(prefixes),
        "n_distinct_prefixes": len(prefixes),
    }

# =========================================================================
# 2. BORAN TOKTAY — read HF-format files
# =========================================================================
print("\n" + "=" * 72); print("2. BORAN TOKTAY HF format inspection"); print("=" * 72)

boran = IMAGE_ROOT / "6.PCOS-ultrasound-dataset by BORAN TOKTAY"
if boran.exists():
    for root, dirs, files in os.walk(boran):
        for f in files:
            fp = Path(root) / f
            size_mb = fp.stat().st_size / 1024 / 1024
            print(f"  {fp.relative_to(boran)}  ({size_mb:.1f} MB)")
    # try loading as HF dataset
    try:
        from datasets import load_from_disk
        ds = load_from_disk(str(boran))
        print(f"\n  Loaded HF dataset: {ds}")
        findings["boran_toktay"] = {"loaded": True, "info": str(ds)}
    except Exception as e:
        print(f"\n  Could not load via datasets.load_from_disk: {e}")
        findings["boran_toktay"] = {"loaded": False, "error": str(e)}
else:
    print(f"  Folder not found: {boran}")

# =========================================================================
# 3. Borna folder
# =========================================================================
print("\n" + "=" * 72); print("3. Borna folder contents"); print("=" * 72)

borna = IMAGE_ROOT / "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al"
if borna.exists():
    for root, dirs, files in os.walk(borna):
        for f in files:
            fp = Path(root) / f
            print(f"  {fp.relative_to(borna)}  ({fp.stat().st_size} bytes)")
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read(500)
                print(f"    preview: {content[:300]}")
            except Exception:
                pass
else:
    print(f"  Folder not found: {borna}")

# =========================================================================
# 4. Lucas Souza Soares vs Samiksha Dalvi
# =========================================================================
print("\n" + "=" * 72); print("4. Lucas Souza Soares vs Samiksha Dalvi"); print("=" * 72)

samiksha = TABULAR_ROOT / "1.PCOS Diagnosis Dataset by Samiksha Dalvi.csv"
lucas    = TABULAR_ROOT / "15.Polycystic Ovary Syndrome PCOS by Lucas Souza Soares.csv"

df_s = pd.read_csv(samiksha)
df_l = pd.read_csv(lucas)

print(f"  Samiksha: {df_s.shape}")
print(f"  Lucas:    {df_l.shape}")

# same column names?
print(f"  Same column names: {list(df_s.columns) == list(df_l.columns)}")
print(f"  Columns: {list(df_s.columns)}")

# distribution comparison for overlapping rows
for col in df_s.columns:
    if col in df_l.columns:
        s_stats = df_s[col].describe() if df_s[col].dtype != object else df_s[col].value_counts().head(3).to_dict()
        l_stats = df_l[col].describe() if df_l[col].dtype != object else df_l[col].value_counts().head(3).to_dict()
        print(f"\n  {col}:")
        print(f"    Samiksha: {s_stats}")
        print(f"    Lucas:    {l_stats}")

# row overlap check (all numeric columns as key)
common_cols = [c for c in df_s.columns if c in df_l.columns and df_s[c].dtype != object]
s_keys = set(map(tuple, df_s[common_cols].round(4).values))
l_keys = set(map(tuple, df_l[common_cols].round(4).values))
overlap = s_keys & l_keys
print(f"\n  Numeric row overlap (rounded to 4dp): {len(overlap)} shared rows")
print(f"    (Samiksha has {len(s_keys)} unique rows, Lucas has {len(l_keys)} unique rows)")

findings["samiksha_vs_lucas"] = {
    "samiksha_shape": list(df_s.shape),
    "lucas_shape": list(df_l.shape),
    "same_columns": list(df_s.columns) == list(df_l.columns),
    "shared_rows_4dp": len(overlap),
}

# =========================================================================
# 5. Saba Zafar Sheet1 vs Sheet2 — are rows identical?
# =========================================================================
print("\n" + "=" * 72); print("5. Saba Zafar Sheet1 vs Sheet2"); print("=" * 72)

saba = TABULAR_ROOT / "8.PCOS data by Saba Zafar.xlsx"
s1 = pd.read_excel(saba, sheet_name="Sheet1")
s2 = pd.read_excel(saba, sheet_name="Sheet2")

print(f"  Sheet1: {s1.shape}")
print(f"  Sheet2: {s2.shape}")
print(f"  Shape matches: {s1.shape == s2.shape}")

# compare non-target columns (assume numerical ones should match)
numeric_cols = [c for c in s1.columns if c in s2.columns and s1[c].dtype != object and s2[c].dtype != object]
print(f"  Numeric shared columns: {numeric_cols[:5]} ... ({len(numeric_cols)} total)")

if numeric_cols:
    diffs = []
    for c in numeric_cols:
        try:
            a = pd.to_numeric(s1[c], errors="coerce")
            b = pd.to_numeric(s2[c], errors="coerce")
            max_diff = float((a - b).abs().max())
            diffs.append({"col": c, "max_abs_diff": max_diff})
        except Exception as e:
            diffs.append({"col": c, "error": str(e)})
    print("\n  Numeric column differences (Sheet1 - Sheet2):")
    for d in diffs[:20]:
        print(f"    {d['col']}: {d.get('max_abs_diff', d.get('error'))}")

findings["saba_zafar"] = {
    "sheet1_shape": list(s1.shape),
    "sheet2_shape": list(s2.shape),
    "numeric_diffs": diffs[:20],
}

# =========================================================================
# 6. Indirani vs ibadeus — same images? per-file compare
# =========================================================================
print("\n" + "=" * 72); print("6. Indirani vs ibadeus — per-file identity check"); print("=" * 72)

ibadeus_root   = IMAGE_ROOT / "2.PCOS-XAI Ultrasound Real-World Training Dataset by ibadeus"
indirani_root  = IMAGE_ROOT / "5.PCOS Dataset by Indirani A"

def list_relative_files(root):
    out = []
    for r, d, files in os.walk(root):
        for f in files:
            out.append(str(Path(r).relative_to(root) / f))
    return sorted(out)

ib_files = list_relative_files(ibadeus_root)
in_files = list_relative_files(indirani_root)

print(f"  ibadeus:   {len(ib_files)} files")
print(f"  Indirani:  {len(in_files)} files")
print(f"  File lists identical: {ib_files == in_files}")

if ib_files == in_files:
    # spot-check 20 random files for byte-level identity
    import random
    random.seed(42)
    sample = random.sample(ib_files, min(20, len(ib_files)))
    identical = 0
    for rel in sample:
        ib_fp = ibadeus_root / rel
        in_fp = indirani_root / rel
        if ib_fp.stat().st_size == in_fp.stat().st_size:
            # hash compare
            h1 = hashlib.md5(ib_fp.read_bytes()).hexdigest()
            h2 = hashlib.md5(in_fp.read_bytes()).hexdigest()
            if h1 == h2:
                identical += 1
    print(f"  Byte-identical in sample of {len(sample)}: {identical}")
    findings["indirani_vs_ibadeus"] = {
        "file_lists_identical": True,
        "n_files": len(ib_files),
        "sample_size": len(sample),
        "sample_identical": identical,
    }

# =========================================================================
# 7. Puspita Chowdhury — join check
# =========================================================================
print("\n" + "=" * 72); print("7. Puspita Chowdhury Period_Log ↔ User_Profile join"); print("=" * 72)

pl = pd.read_csv(TABULAR_ROOT / "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_Period_Log.csv")
up = pd.read_csv(TABULAR_ROOT / "14.Menstrual Health & Productivity Dataset by Puspita Chowdhury_User_Profile.csv")

print(f"  Period_Log:   {pl.shape}, unique users = {pl['user_id'].nunique()}")
print(f"  User_Profile: {up.shape}, unique users = {up['user_id'].nunique()}")
print(f"  Same user set: {set(pl['user_id']) == set(up['user_id'])}")

# PCOS prevalence in User_Profile
if "pcos_diagnosed" in up.columns:
    prev = up["pcos_diagnosed"].mean()
    print(f"  pcos_diagnosed prevalence: {prev:.4f}")

# cycles per user
cpus = pl.groupby("user_id").size()
print(f"  Cycles per user: mean={cpus.mean():.1f}, min={cpus.min()}, max={cpus.max()}")

findings["puspita_join"] = {
    "period_log_shape": list(pl.shape),
    "user_profile_shape": list(up.shape),
    "n_users_pl": int(pl["user_id"].nunique()),
    "n_users_up": int(up["user_id"].nunique()),
    "pcos_prevalence": float(up["pcos_diagnosed"].mean()) if "pcos_diagnosed" in up.columns else None,
}

# =========================================================================
# Write findings
# =========================================================================
out_path = OUT_DIR / "stage0_5_findings.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"\n\nWrote {out_path}")