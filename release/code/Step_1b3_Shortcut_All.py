"""
Step_1b3_Shortcut_All.py
Metadata-only shortcut check across ALL image datasets in the atlas.

Replaces the two-dataset version. Produces one complete, comparable table so the
paper can report the shortcut column for every dataset rather than four of ten.

Label source per dataset type:
  * classification folders ....... folder name (infected/pcos/PCO = 1)
  * PCOSGen ....................... label file; both general and specific columns
  * detection (YOLO) .............. 1 if any annotated box has class id 1, else 0

Features (identical to the original ibadeus / Anagha diagnostic so numbers are
comparable across the whole atlas):
  width, height, aspect_ratio, file_size_kb, mean_r, mean_g, mean_b,
  std_brightness, corner_mean, corner_minus_center

Model: ExtraTreesClassifier(max_depth=5, n_estimators=200), 5-fold stratified
CV ROC-AUC (binary) or ROC-AUC OvR (multiclass).

Output:
  atlas/atlas_shortcut_all.csv
  atlas/atlas_shortcut_all_detail.json
"""

import os, json, re, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

IMAGE_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
OUT_DIR = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FEATURES = ["width", "height", "aspect_ratio", "file_size_kb",
            "mean_r", "mean_g", "mean_b", "std_brightness",
            "corner_mean", "corner_minus_center"]

DATASETS = {
    "Anagha_Choudhari": {
        "type": "classdirs",
        "root": IMAGE_ROOT / "1.PCOS detection using ultrasound images by Anagha Choudhari",
        "map": {"infected": 1, "notinfected": 0},
    },
    "ibadeus": {
        "type": "classdirs",
        "root": IMAGE_ROOT / "2.PCOS-XAI Ultrasound Real-World Training Dataset by ibadeus",
        "map": {"infected": 1, "noninfected": 0},
    },
    "PCOSGen_train": {
        "type": "pcosgen",
        "root": IMAGE_ROOT / "3.PCOSGen-train dataset Version v2 by Handa, Palak er al",
        "label_file": "class_label.xlsx",
    },
    "PCOSGen_test": {
        "type": "pcosgen",
        "root": IMAGE_ROOT / "4.PCOSGen-test dataset Version v3 by Handa, Palak et al",
        "label_file": "class label.csv",
    },
    "Shweta_2000": {
        "type": "classdirs",
        "root": IMAGE_ROOT / "7.2000 Ultrasound Images for PCOS Disease Detection by Shweta",
        "map": {"pcos": 1, "normal": 0},
    },
    "researchworks": {
        "type": "yolo",
        "root": IMAGE_ROOT / "8.PCOS-Detection Computer Vision Dataset by researchworks Workspace",
    },
    "Busakorn": {
        "type": "yolo",
        "root": IMAGE_ROOT / "9.PCOS project Computer Vision Model by Busakorn",
    },
    "VanessaS": {
        "type": "yolo",
        "root": IMAGE_ROOT / "10.Detection of PCOS - Object Detection Computer Vision Model by VanessaS",
    },
    "impro_yvqsf": {
        "type": "yolo",
        "root": IMAGE_ROOT / "12.pcos Computer Vision Model V3 by impro",
    },
    "Borna": {
        "type": "classdirs",
        "root": IMAGE_ROOT / "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al" / "ovarian_ultrasound_dataset",
        "map": {"PCO": 1, "Normal": 0, "Dominant_Follicle": 2},
    },
}


# ---------------------------------------------------------------- features
def extract(path):
    try:
        st = os.stat(path)
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            a = np.asarray(im, dtype=np.float32)
        m = a.reshape(-1, 3).mean(axis=0)
        gray = a.mean(axis=2)
        ch = max(1, min(h, w) // 10)
        corners = np.concatenate([gray[:ch, :ch].ravel(), gray[:ch, -ch:].ravel(),
                                  gray[-ch:, :ch].ravel(), gray[-ch:, -ch:].ravel()])
        center = gray[h // 2 - ch:h // 2 + ch, w // 2 - ch:w // 2 + ch]
        return {
            "width": w, "height": h,
            "aspect_ratio": (w / h) if h else np.nan,
            "file_size_kb": st.st_size / 1024.0,
            "mean_r": float(m[0]), "mean_g": float(m[1]), "mean_b": float(m[2]),
            "std_brightness": float(gray.std()),
            "corner_mean": float(corners.mean()),
            "corner_minus_center": float(corners.mean() - (center.mean() if center.size else np.nan)),
        }
    except Exception:
        return None


# ---------------------------------------------------------------- label gathering
def gather_classdirs(cfg):
    out = []
    for split in ["train", "test", "valid"]:
        for cname, lab in cfg["map"].items():
            for d in [cfg["root"] / split / cname, cfg["root"] / cname]:
                if not d.exists() or not d.is_dir():
                    continue
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        out.append((str(p), lab))
    seen, uniq = set(), []
    for p, l in out:
        if p not in seen:
            seen.add(p)
            uniq.append((p, l))
    return uniq


def gather_pcosgen(cfg):
    root = cfg["root"]
    label_path = root / cfg["label_file"]
    df = pd.read_excel(label_path) if label_path.suffix.lower() == ".xlsx" else pd.read_csv(label_path)
    imgcol = [c for c in df.columns if "image" in str(c).lower()][0]
    gencol = [c for c in df.columns if "appears normal" in str(c).lower() or "abnormal" in str(c).lower()]
    speccol = [c for c in df.columns if "polycsytic" in str(c).lower() or "polycystic" in str(c).lower()]

    def base(s):
        return str(s).strip().replace("\\", "/").split("/")[-1] if pd.notna(s) else ""

    df["_b"] = df[imgcol].map(base)
    imgs_dir = root / "images"
    files = [p for p in imgs_dir.iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS] if imgs_dir.exists() else []

    def mk(col, mode):
        if not col:
            return []
        c = col[0]
        m = {}
        for _, r in df.iterrows():
            v = str(r[c]).strip().lower().replace("_", " ").replace("-", " ")
            v = " ".join(v.split())
            if mode == "general":
                if "abnormal" in v:
                    m[r["_b"]] = 1
                elif "normal" in v:
                    m[r["_b"]] = 0
                else:
                    m[r["_b"]] = None
            else:  # specific: polycystic ovary visible or not visible
                if v.startswith("not visible") or v.startswith("not visible") or v.startswith("not "):
                    m[r["_b"]] = 0
                elif "visible" in v:
                    m[r["_b"]] = 1
                else:
                    m[r["_b"]] = None
        return [(str(p), m.get(p.name)) for p in files]

    res = {}
    if gencol:
        res["general"] = [x for x in mk(gencol, "general") if x[1] is not None]
    if speccol:
        res["specific"] = [x for x in mk(speccol, "specific") if x[1] is not None]
    return res


def gather_yolo(cfg):
    out = []
    for split in ["train", "valid", "test"]:
        imgd = cfg["root"] / split / "images"
        labd = cfg["root"] / split / "labels"
        if not imgd.exists():
            continue
        for p in sorted(imgd.iterdir()):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            lf = labd / (p.stem + ".txt")
            if not lf.exists():
                continue
            classes = set()
            try:
                with open(lf) as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 5:
                            try:
                                classes.add(int(parts[0]))
                            except ValueError:
                                pass
            except Exception:
                continue
            if not classes:
                continue
            out.append((str(p), 1 if 1 in classes else 0))
    return out


# ---------------------------------------------------------------- scoring
def auroc_cv(X, y):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import cross_val_score
    y = np.asarray(y)
    n_classes = len(set(y.tolist()))
    if n_classes < 2:
        return None, None, n_classes
    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
    clf = ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
    try:
        s = cross_val_score(clf, X, y, cv=5, scoring=scoring)
        return float(np.mean(s)), float(np.std(s)), n_classes
    except Exception:
        return None, None, n_classes


def evaluate(name, label_name, pairs):
    recs, labels = [], []
    for p, l in pairs:
        if l is None:
            continue
        f = extract(p)
        if f is None:
            continue
        recs.append(f)
        labels.append(int(l))
    if not recs:
        return None
    df = pd.DataFrame(recs)
    y = np.array(labels)
    cnt = Counter(labels)
    if len(cnt) < 2:
        return ({"dataset": name, "label_column": label_name, "n_images": len(df),
                 "class_counts": str(dict(cnt)), "metadata_only_auroc": None,
                 "metadata_only_auroc_sd": None, "top_single_feature": None,
                 "top_single_auroc": None, "n_features_auroc_gt_085": 0,
                 "verdict": "not_evaluable_single_class"}, {})

    mean_auc, sd_auc, ncls = auroc_cv(df[FEATURES].fillna(0), y)

    single = {}
    for f in FEATURES:
        mu, sd, _ = auroc_cv(df[[f]].fillna(0), y)
        single[f] = None if mu is None else round(mu, 4)
    ranked = sorted(((k, v) for k, v in single.items() if v is not None), key=lambda kv: -kv[1])
    top_feat, top_val = (ranked[0] if ranked else (None, None))

    verdict = ("shortcut_flagged" if mean_auc and mean_auc > 0.90
               else "weak_shortcut" if mean_auc and mean_auc > 0.80
               else "no_strong_shortcut" if mean_auc else "not_evaluable")
    return {
        "dataset": name, "label_column": label_name, "n_images": len(df),
        "class_counts": str(dict(cnt)), "n_classes": ncls,
        "metadata_only_auroc": None if mean_auc is None else round(mean_auc, 4),
        "metadata_only_auroc_sd": None if sd_auc is None else round(sd_auc, 4),
        "top_single_feature": top_feat, "top_single_auroc": top_val,
        "n_features_auroc_gt_085": int(sum(1 for v in single.values() if v and v > 0.85)),
        "verdict": verdict,
    }, single


def main():
    print("=" * 78)
    print("METADATA-ONLY SHORTCUT CHECK — ALL IMAGE DATASETS")
    print("=" * 78)

    rows, detail = [], {}

    for name, cfg in DATASETS.items():
        print(f"\n[{name}]")
        jobs = []
        t = cfg["type"]
        if t == "classdirs":
            jobs = [("folder_class", gather_classdirs(cfg))]
        elif t == "pcosgen":
            r = gather_pcosgen(cfg)
            jobs = [(f"pcosgen_{k}", v) for k, v in r.items()]
        elif t == "yolo":
            jobs = [("yolo_class_presence", gather_yolo(cfg))]

        for label_name, pairs in jobs:
            res = evaluate(name, label_name, pairs)
            if res is None:
                print(f"   {label_name}: no images/labels extracted")
                continue
            row, single = res
            rows.append(row)
            detail[f"{name}::{label_name}"] = single
            auc = row["metadata_only_auroc"]
            print(f"   {label_name}: n={row['n_images']} classes={row['class_counts']}")
            print(f"      AUROC = {auc} (+/- {row['metadata_only_auroc_sd']})  "
                  f"top single: {row['top_single_feature']}={row['top_single_auroc']}  "
                  f"[{row['verdict']}]")

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(OUT_DIR / "atlas_shortcut_all.csv", index=False)
        with open(OUT_DIR / "atlas_shortcut_all_detail.json", "w", encoding="utf-8") as f:
            json.dump(detail, f, indent=2, default=str)
        print("\n" + "=" * 78)
        print(out[["dataset", "label_column", "n_images", "metadata_only_auroc",
                   "metadata_only_auroc_sd", "top_single_feature", "top_single_auroc",
                   "verdict"]].to_string(index=False))
        print(f"\nWrote {OUT_DIR / 'atlas_shortcut_all.csv'}")
        print(f"Wrote {OUT_DIR / 'atlas_shortcut_all_detail.json'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
