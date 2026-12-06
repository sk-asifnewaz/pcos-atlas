"""
Step_1b4_BORAN.py
Close the BORAN TOKTAY evidence gap.

BORAN ships as HuggingFace parquet rather than a folder tree, so
Step_1b_Image.py's folder walker never touched it. It is the only image
candidate in the landscape with unknown duplicate and shortcut status.

This script extracts the images from parquet into memory and runs the same two
analyses the rest of the atlas received:

  1. 8-dihedral perceptual hashing + BK-tree near-duplicate search,
     split-aware so within-split groups are distinguished from cross-split pairs
  2. metadata-only shortcut check (identical feature set, ExtraTrees depth 5,
     5-fold stratified CV ROC-AUC)
  3. cross-dataset overlap against the already-hashed datasets

Also records the inverted class semantics found in Stage 0.85
(0 = infected, 1 = notinfected, opposite to every other dataset here).

Output:
  atlas/atlas_boran.csv
  atlas/atlas_boran_detail.json
  atlas/cache/BORAN_TOKTAY.hashes.json
"""

import os, io, json, warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image
import imagehash
import pybktree

warnings.filterwarnings("ignore")

BORAN_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets\6.PCOS-ultrasound-dataset by BORAN TOKTAY")
DATA = BORAN_ROOT / "data"
ATLAS = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
CACHE_DIR = ATLAS / "cache"
OUT_DIR = ATLAS
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

HASH_SIZE, MAX_HAMMING = 8, 5
FEATURES = ["width", "height", "aspect_ratio", "file_size_kb",
            "mean_r", "mean_g", "mean_b", "std_brightness",
            "corner_mean", "corner_minus_center"]

try:
    _T = Image.Transpose
    DIHEDRAL = [None, _T.FLIP_LEFT_RIGHT, _T.FLIP_TOP_BOTTOM, _T.ROTATE_90,
                _T.ROTATE_180, _T.ROTATE_270, _T.TRANSPOSE, _T.TRANSVERSE]
except AttributeError:
    DIHEDRAL = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90,
                Image.ROTATE_180, Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]


def dihedral_hashes(img):
    return [str(imagehash.phash(img if t is None else img.transpose(t), hash_size=HASH_SIZE))
            for t in DIHEDRAL]


def extract_features(img, nbytes):
    w, h = img.size
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    m = a.reshape(-1, 3).mean(axis=0)
    gray = a.mean(axis=2)
    ch = max(1, min(h, w) // 10)
    corners = np.concatenate([gray[:ch, :ch].ravel(), gray[:ch, -ch:].ravel(),
                              gray[-ch:, :ch].ravel(), gray[-ch:, -ch:].ravel()])
    center = gray[h // 2 - ch:h // 2 + ch, w // 2 - ch:w // 2 + ch]
    return {
        "width": w, "height": h,
        "aspect_ratio": (w / h) if h else np.nan,
        "file_size_kb": nbytes / 1024.0,
        "mean_r": float(m[0]), "mean_g": float(m[1]), "mean_b": float(m[2]),
        "std_brightness": float(gray.std()),
        "corner_mean": float(corners.mean()),
        "corner_minus_center": float(corners.mean() - (center.mean() if center.size else np.nan)),
    }


def load_split(name):
    p = DATA / f"{name}-00000-of-00001.parquet"
    if not p.exists():
        return []
    df = pd.read_parquet(p)
    out = []
    for i, row in df.iterrows():
        blob = row.get("image")
        raw, path = None, None
        if isinstance(blob, dict):
            raw = blob.get("bytes")
            path = blob.get("path")
        elif isinstance(blob, (bytes, bytearray)):
            raw = bytes(blob)
        lab = row.get("label")
        try:
            lab = int(lab)
        except Exception:
            lab = None
        out.append({"key": f"{name}::{i}", "bytes": raw, "path": path,
                    "split": name, "label": lab})
    return out


def main():
    print("=" * 78)
    print("BORAN TOKTAY — dedup + shortcut (parquet loader)")
    print("=" * 78)

    records = load_split("train") + load_split("test")
    print(f"\nloaded {len(records)} rows from parquet")

    hashes, feats, labels, splits, corrupt = {}, [], [], [], []
    for r in records:
        if not r["bytes"]:
            corrupt.append(r["key"])
            continue
        try:
            img = Image.open(io.BytesIO(r["bytes"])).convert("RGB")
        except Exception:
            corrupt.append(r["key"])
            continue
        hashes[r["key"]] = dihedral_hashes(img)
        feats.append(extract_features(img, len(r["bytes"])))
        labels.append(r["label"])
        splits.append(r["split"])
        if len(hashes) % 250 == 0:
            print(f"   processed {len(hashes)}/{len(records)}")

    cache_path = CACHE_DIR / "BORAN_TOKTAY.hashes.json"
    with open(cache_path, "w") as f:
        json.dump({"hashes": hashes, "corrupt": corrupt}, f)
    print(f"   cached hashes -> {cache_path.name}")

    # ---- dedup ----
    key_split = dict(zip(list(hashes), splits))
    natural, hash_to_keys = {}, defaultdict(set)
    for k, hlist in hashes.items():
        natural[k] = imagehash.hex_to_hash(hlist[0])
        for hs in hlist:
            hash_to_keys[imagehash.hex_to_hash(hs)].add(k)

    tree = pybktree.BKTree(lambda a, b: a - b, list(hash_to_keys.keys()))
    seen, within, cross = set(), [], []
    for k, h in natural.items():
        if k in seen:
            continue
        grp = set()
        for _d, nh in tree.find(h, MAX_HAMMING):
            grp |= hash_to_keys[nh]
        grp.discard(k)
        grp.add(k)
        if len(grp) < 2:
            continue
        if not (grp & seen):
            seen |= grp
            ss = {key_split[x] for x in grp}
            if len(ss) == 1:
                within.append(sorted(grp))
            else:
                gl = sorted(grp)
                for i in range(len(gl)):
                    for j in range(i + 1, len(gl)):
                        if key_split[gl[i]] != key_split[gl[j]]:
                            cross.append((gl[i], gl[j]))

    n_excess = sum(len(g) - 1 for g in within)
    print(f"\n[dedup]")
    print(f"   unique after dedup : {len(hashes) - n_excess} / {len(hashes)}")
    print(f"   within-split excess: {n_excess} ({100*n_excess/max(1,len(hashes)):.2f}%)")
    print(f"   cross-split pairs  : {len(cross)}")

    # ---- shortcut ----
    df = pd.DataFrame(feats)
    y = np.array([l for l in labels if l is not None])
    if len(y) == len(df):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.model_selection import cross_val_score
        print(f"\n[shortcut]  class counts {dict(Counter(y.tolist()))}")
        print("   NOTE: label semantics INVERTED vs rest of atlas (0=infected, 1=notinfected)")
        auc = sd = None
        if len(set(y.tolist())) > 1:
            clf = ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
            s = cross_val_score(clf, df[FEATURES].fillna(0), y, cv=5, scoring="roc_auc")
            auc, sd = float(np.mean(s)), float(np.std(s))
            print(f"   metadata-only AUROC: {auc:.4f} (+/- {sd:.4f})")
        single = {}
        for f in FEATURES:
            c2 = ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
            try:
                single[f] = round(float(np.mean(cross_val_score(c2, df[[f]].fillna(0), y, cv=5, scoring="roc_auc"))), 4)
            except Exception:
                single[f] = None
        top = sorted(((k, v) for k, v in single.items() if v is not None), key=lambda kv: -kv[1])
        top_feat, top_val = (top[0] if top else (None, None))
        print(f"   top single feature : {top_feat} = {top_val}")
    else:
        auc = sd = None
        single, top_feat, top_val = {}, None, None
        print("\n[shortcut]  label column missing/short; not evaluable")

    # ---- cross-dataset overlap ----
    print("\n[cross-dataset overlap]")
    cross_ds = {}
    others = [p for p in sorted(CACHE_DIR.glob("*.hashes.json")) if "BORAN" not in p.name]
    idx_all = {}
    for p in others:
        name = p.name.replace(".hashes.json", "")
        try:
            h = json.load(open(p)).get("hashes", {})
        except Exception:
            continue
        s = set()
        for k, hl in h.items():
            for hs in hl:
                s.add(imagehash.hex_to_hash(hs))
        if not s:
            continue
        t2 = pybktree.BKTree(lambda a, b: a - b, list(s))
        hit = 0
        for k, hl in hashes.items():
            hh = imagehash.hex_to_hash(hl[0])
            if any(d <= MAX_HAMMING for d, _n in t2.find(hh, MAX_HAMMING)):
                hit += 1
        pct = round(100 * hit / len(hashes), 2)
        cross_ds[name] = pct
        if pct > 0.5:
            print(f"   BORAN -> {name}: {hit}/{len(hashes)} ({pct}%)")

    verdict = ("shortcut_flagged" if auc and auc > 0.90
               else "weak_shortcut" if auc and auc > 0.80
               else "no_strong_shortcut" if auc else "not_evaluable")

    row = {
        "dataset": "BORAN_TOKTAY", "n_images": len(hashes), "n_corrupt": len(corrupt),
        "n_unique_after_dedup": len(hashes) - n_excess,
        "n_within_dup_excess": n_excess,
        "pct_within_dup": round(100 * n_excess / max(1, len(hashes)), 2),
        "n_cross_split_pairs": len(cross),
        "metadata_only_auroc": None if auc is None else round(auc, 4),
        "metadata_only_auroc_sd": None if sd is None else round(sd, 4),
        "top_single_feature": top_feat, "top_single_auroc": top_val,
        "max_pct_cross_dataset_overlap": max(cross_ds.values()) if cross_ds else None,
        "verdict": verdict,
        "label_note": "label semantics inverted vs rest of atlas: 0=infected, 1=notinfected",
    }
    pd.DataFrame([row]).to_csv(OUT_DIR / "atlas_boran.csv", index=False)
    with open(OUT_DIR / "atlas_boran_detail.json", "w", encoding="utf-8") as f:
        json.dump({"row": row, "single_feature_auroc": single,
                   "cross_dataset_pct": cross_ds,
                   "sample_within_groups": [[os.path.basename(str(x)) for x in g[:5]] for g in within[:10]]},
                  f, indent=2, default=str)

    print(f"\nWrote {OUT_DIR / 'atlas_boran.csv'}")
    print(f"Wrote {OUT_DIR / 'atlas_boran_detail.json'}")
    print("\n" + json.dumps(row, indent=2, default=str))
    print("=" * 78)


if __name__ == "__main__":
    main()
