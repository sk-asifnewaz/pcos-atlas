"""
Step_1b_Image.py
Stage 1b — image verification pipeline.

Per dataset:
  * build manifest (path, split, class)
  * compute 8-dihedral perceptual hash per image
  * index in BK-tree, find near-duplicates at Hamming <= 5
  * distinguish within-split groups from cross-split pairs
  * for detection datasets: also parse YOLO labels (5-field box + polygon)

Output:
  - atlas_image.csv
  - atlas_image_detail.json
  - cache/<dataset>.hashes.json (resumable)

Skipped intentionally:
  * 5.Indirani — byte-identical duplicate of ibadeus (11,784 files, 0 MD5 mismatches)
  * 6.BORAN TOKTAY — in parquet/HF format; verified separately in Stage 0.85
  * 11.MMOTU — ovarian tumor dataset, not PCOS
"""

import os, json, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import imagehash
import pybktree
from PIL import Image

warnings.filterwarnings("ignore")

IMAGE_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
OUT_DIR    = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
CACHE_DIR  = OUT_DIR / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

HASH_SIZE   = 8
MAX_HAMMING = 5
IMAGE_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# dihedral transforms — PIL has changed API name across versions
try:
    _T = Image.Transpose
    DIHEDRAL = [None, _T.FLIP_LEFT_RIGHT, _T.FLIP_TOP_BOTTOM, _T.ROTATE_90,
                _T.ROTATE_180, _T.ROTATE_270, _T.TRANSPOSE, _T.TRANSVERSE]
except AttributeError:
    DIHEDRAL = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90,
                Image.ROTATE_180, Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]


# =========================================================================
# Manifest
# =========================================================================
DATASETS = {
    "Anagha_Choudhari": {
        "root": IMAGE_ROOT / "1.PCOS detection using ultrasound images by Anagha Choudhari",
        "type": "classification_with_splits",
        "splits": ["train", "test"],
        "class_dirs": {"infected": 1, "notinfected": 0},
    },
    "ibadeus": {
        "root": IMAGE_ROOT / "2.PCOS-XAI Ultrasound Real-World Training Dataset by ibadeus",
        "type": "classification_no_splits",
        "class_dirs": {"infected": 1, "noninfected": 0},
    },
    "PCOSGen_train": {
        "root": IMAGE_ROOT / "3.PCOSGen-train dataset Version v2 by Handa, Palak er al",
        "type": "single_images_folder",
        "images_subdir": "images",
        "label_file": "class_label.xlsx",
        "image_col": "imagePath",
        "general_col": "Class label (whether the ultrasound images appears normal or has some abnormality)",
        "specific_col": "Class label (whether polycsytic ovary is visible or not visible)",
    },
    "PCOSGen_test": {
        "root": IMAGE_ROOT / "4.PCOSGen-test dataset Version v3 by Handa, Palak et al",
        "type": "single_images_folder",
        "images_subdir": "images",
        "label_file": "class label.csv",
        "image_col": "imagePath",
        "general_col": "Class label (whether the ultrasound images appears normal or has some abnormality)",
        "specific_col": "Class label (whether polycsytic ovary is visible or not visible)",
    },
    "Shweta_2000": {
        "root": IMAGE_ROOT / "7.2000 Ultrasound Images for PCOS Disease Detection by Shweta",
        "type": "classification_no_splits",
        "class_dirs": {"pcos": 1, "normal": 0},
    },
    "researchworks": {
        "root": IMAGE_ROOT / "8.PCOS-Detection Computer Vision Dataset by researchworks Workspace",
        "type": "detection", "splits": ["train", "valid", "test"],
    },
    "Busakorn": {
        "root": IMAGE_ROOT / "9.PCOS project Computer Vision Model by Busakorn",
        "type": "detection", "splits": ["train", "valid", "test"],
    },
    "VanessaS": {
        "root": IMAGE_ROOT / "10.Detection of PCOS - Object Detection Computer Vision Model by VanessaS",
        "type": "detection", "splits": ["train", "valid", "test"],
    },
    "impro_yvqsf": {
        "root": IMAGE_ROOT / "12.pcos Computer Vision Model V3 by impro",
        "type": "detection", "splits": ["train", "valid", "test"],
    },
    "Borna": {
        "root": IMAGE_ROOT / "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al" / "ovarian_ultrasound_dataset",
        "type": "classification_no_splits",
        "class_dirs": {"PCO": 1, "Normal": 0, "Dominant_Follicle": 2},
    },
}


# =========================================================================
# Cache
# =========================================================================
def cache_path(name):
    return CACHE_DIR / f"{name}.hashes.json"


def load_cache(name):
    p = cache_path(name)
    if p.exists():
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_cache(name, cache):
    with open(cache_path(name), "w") as f:
        json.dump(cache, f)


# =========================================================================
# Hashing
# =========================================================================
def dihedral_hashes(img):
    return [str(imagehash.phash(img if t is None else img.transpose(t), hash_size=HASH_SIZE))
            for t in DIHEDRAL]


def hash_image(path):
    try:
        img = Image.open(path).convert("RGB")
        return dihedral_hashes(img)
    except Exception:
        return None


def hash_manifest(manifest, name, progress_every=500):
    cache = load_cache(name) or {"hashes": {}, "corrupt": []}
    have = set(cache["hashes"].keys())
    remaining = [m for m in manifest if str(m[0]) not in have]
    print(f"  {len(have)} cached, {len(remaining)} to hash")

    for i, (path, _, _) in enumerate(remaining, 1):
        h = hash_image(path)
        if h is None:
            cache["corrupt"].append(str(path))
        else:
            cache["hashes"][str(path)] = h
        if i % progress_every == 0:
            print(f"    hashed {i}/{len(remaining)}")
            save_cache(name, cache)
    save_cache(name, cache)
    return cache


# =========================================================================
# BK-tree dedup
# =========================================================================
def hamming(a, b):
    return a - b


def find_duplicates(cache, manifest):
    manifest_by_path = {str(m[0]): m for m in manifest}
    natural = {}
    all_hashes = []
    hash_to_paths = defaultdict(set)

    for p, h_list in cache["hashes"].items():
        if p not in manifest_by_path:
            continue
        natural[p] = imagehash.hex_to_hash(h_list[0])
        for h_str in h_list:
            h = imagehash.hex_to_hash(h_str)
            all_hashes.append(h)
            hash_to_paths[h].add(p)

    if not all_hashes:
        return [], []

    tree = pybktree.BKTree(hamming, all_hashes)

    within_groups = []
    cross_pairs = []
    seen_pairs = set()
    seen_in_group = set()

    for p, h in natural.items():
        if p in seen_in_group:
            continue
        neighbors = tree.find(h, MAX_HAMMING)
        group_paths = set()
        for _dist, nh in neighbors:
            group_paths.update(hash_to_paths.get(nh, set()))
        group_paths.discard(p)
        group_paths = {gp for gp in group_paths if gp in manifest_by_path}
        if not group_paths:
            continue
        group_paths.add(p)

        splits = {manifest_by_path[gp][1] for gp in group_paths}
        if len(splits) == 1:
            if not group_paths & seen_in_group:
                within_groups.append([manifest_by_path[gp] for gp in group_paths])
                seen_in_group.update(group_paths)
        else:
            group_list = sorted(group_paths)
            for i in range(len(group_list)):
                for j in range(i + 1, len(group_list)):
                    a, b = group_list[i], group_list[j]
                    ma, mb = manifest_by_path[a], manifest_by_path[b]
                    if ma[1] != mb[1]:
                        key = (min(a, b), max(a, b))
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            cross_pairs.append((ma, mb))

    return within_groups, cross_pairs


# =========================================================================
# YOLO label parsing
# =========================================================================
def parse_yolo_label(fp):
    n_boxes = n_polygons = n_malformed = 0
    class_ids = set()
    try:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) == 5:
                    try:
                        class_ids.add(int(parts[0]))
                        _ = [float(x) for x in parts[1:]]
                        n_boxes += 1
                    except ValueError:
                        n_malformed += 1
                elif len(parts) >= 7 and len(parts) % 2 == 1:
                    try:
                        class_ids.add(int(parts[0]))
                        _ = [float(x) for x in parts[1:]]
                        n_polygons += 1
                    except ValueError:
                        n_malformed += 1
                else:
                    n_malformed += 1
    except Exception:
        pass
    return n_boxes, n_polygons, n_malformed, class_ids


# =========================================================================
# Manifest builders
# =========================================================================
def manifest_classification_with_splits(cfg):
    out = []
    for split in cfg["splits"]:
        for cname, clabel in cfg["class_dirs"].items():
            d = cfg["root"] / split / cname
            if not d.exists():
                continue
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    out.append((str(p), split, clabel))
    return out


def manifest_classification_no_splits(cfg):
    out = []
    for cname, clabel in cfg["class_dirs"].items():
        d = cfg["root"] / cname
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                out.append((str(p), "default", clabel))
    return out


def manifest_single_images_folder(cfg):
    out = []
    images_dir = cfg["root"] / cfg["images_subdir"]
    if not images_dir.exists():
        return out

    label_path = cfg["root"] / cfg["label_file"]
    if label_path.suffix.lower() == ".xlsx":
        df = pd.read_excel(label_path)
    else:
        df = pd.read_csv(label_path)

    def _basename(s):
        if s is None or (isinstance(s, float) and s != s):
            return ""
        return str(s).strip().replace("\\", "/").split("/")[-1]

    df["_base"] = df[cfg["image_col"]].map(_basename)

    label_map = {}
    n_orphan_labels = 0
    for _, row in df.iterrows():
        if not row["_base"]:
            n_orphan_labels += 1
            continue
        gen = str(row[cfg["general_col"]]).strip().lower()
        if "abnormal" in gen:
            gl = 1
        elif "normal" in gen:
            gl = 0
        else:
            gl = None
        label_map[row["_base"]] = gl

    n_unmatched_images = 0
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.name not in label_map:
                n_unmatched_images += 1
            out.append((str(p), "default", label_map.get(p.name)))

    stats = {
        "n_label_rows": int(len(df)),
        "n_orphan_label_rows": n_orphan_labels,
        "n_images_without_label": n_unmatched_images,
    }
    return out, stats


def manifest_detection(cfg):
    out = []
    stats = {"n_label_files": 0, "n_boxes": 0, "n_polygons": 0,
             "n_malformed": 0, "class_ids": set()}
    for split in cfg["splits"]:
        images_dir = cfg["root"] / split / "images"
        labels_dir = cfg["root"] / split / "labels"
        if not images_dir.exists():
            continue
        for p in images_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                out.append((str(p), split, None))
                lf = labels_dir / (p.stem + ".txt")
                if lf.exists():
                    nb, npoly, nm, cls = parse_yolo_label(lf)
                    stats["n_label_files"] += 1
                    stats["n_boxes"] += nb
                    stats["n_polygons"] += npoly
                    stats["n_malformed"] += nm
                    stats["class_ids"] |= cls
    stats["class_ids"] = sorted(stats["class_ids"])
    return out, stats


# =========================================================================
# Main
# =========================================================================
def main():
    print("=" * 72)
    print("STAGE 1b — IMAGE VERIFICATION PIPELINE")
    print(f"Root: {IMAGE_ROOT}")
    print("=" * 72)

    rows = []
    detail = {}

    for name, cfg in DATASETS.items():
        print(f"\n[{name}]")
        dtype = cfg["type"]
        label_stats = None

        if dtype == "classification_with_splits":
            manifest = manifest_classification_with_splits(cfg)
        elif dtype == "classification_no_splits":
            manifest = manifest_classification_no_splits(cfg)
        elif dtype == "single_images_folder":
            manifest, label_stats = manifest_single_images_folder(cfg)
        elif dtype == "detection":
            manifest, label_stats = manifest_detection(cfg)
        else:
            print(f"  Unknown type: {dtype}")
            continue

        print(f"  Manifest: {len(manifest)} images")

        cache = hash_manifest(manifest, name)
        n_corrupt = len(cache["corrupt"])
        if n_corrupt:
            print(f"  Corrupt/unreadable: {n_corrupt}")

        within_groups, cross_pairs = find_duplicates(cache, manifest)

        n_within_excess = sum(len(g) - 1 for g in within_groups)
        n_unique = len(manifest) - n_within_excess

        splits_present = sorted({m[1] for m in manifest})
        cross_imgs = set()
        for p1, p2 in cross_pairs:
            cross_imgs.add(p1[0]); cross_imgs.add(p2[0])

        print(f"  Unique after dedup: {n_unique}  (within-dup excess: {n_within_excess})")
        print(f"  Cross-split pairs: {len(cross_pairs)}  (unique images involved: {len(cross_imgs)})")
        print(f"  Splits present: {splits_present}")

        class_dist = Counter(m[2] for m in manifest if m[2] is not None)
        if class_dist:
            print(f"  Class distribution: {dict(class_dist)}")

        row = {
            "dataset": name,
            "type": dtype,
            "n_images": len(manifest),
            "n_corrupt": n_corrupt,
            "n_splits": len(splits_present),
            "splits": ";".join(splits_present),
            "n_unique_after_dedup": n_unique,
            "n_within_dup_excess": n_within_excess,
            "pct_within_dup": round(100 * n_within_excess / len(manifest), 2) if manifest else 0.0,
            "n_cross_split_pairs": len(cross_pairs),
            "n_cross_split_imgs": len(cross_imgs),
            "pct_cross_split_overlap": round(100 * len(cross_imgs) / len(manifest), 2) if manifest else 0.0,
        }

        if label_stats:
            for k, v in label_stats.items():
                row[k] = ";".join(str(c) for c in v) if isinstance(v, (set, list)) else v

        rows.append(row)

        detail[name] = {
            "n_images": len(manifest),
            "n_corrupt": n_corrupt,
            "class_distribution": {str(k): v for k, v in class_dist.items()},
            "n_unique_after_dedup": n_unique,
            "n_within_dup_excess": n_within_excess,
            "n_cross_split_pairs": len(cross_pairs),
            "n_cross_split_imgs": len(cross_imgs),
            "sample_within_groups": [
                [os.path.basename(m[0]) for m in g[:5]] for g in within_groups[:10]
            ],
            "sample_cross_split_pairs": [
                {"a": os.path.basename(p1[0]), "a_split": p1[1],
                 "b": os.path.basename(p2[0]), "b_split": p2[1]}
                for p1, p2 in cross_pairs[:10]
            ],
        }
        if label_stats:
            detail[name]["label_stats"] = {
                k: (sorted(v) if isinstance(v, set) else v) for k, v in label_stats.items()
            }

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "atlas_image.csv", index=False)
    with open(OUT_DIR / "atlas_image_detail.json", "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print(f"Wrote {OUT_DIR / 'atlas_image.csv'}")
    print(f"Wrote {OUT_DIR / 'atlas_image_detail.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()