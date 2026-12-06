"""
Review round 3, item 1: geometry-only vs intensity-only vs combined probe.

Extracts the ten non-spatial summary statistics per image once (cached to
atlas/image_features.csv), then fits the same 5-fold stratified ExtraTrees probe
on three feature sets so the geometry/intensity split can be reported directly:

    geometry  = width, height, aspect_ratio, file_size_kb
    intensity = mean_r, mean_g, mean_b, std_brightness, corner_mean, corner_minus_center
    combined  = all ten

Each configuration is paired with a label-shuffle negative control.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORKS = Path(__file__).resolve().parent
ATLAS = WORKS / "atlas"
IMAGE_ROOT = WORKS / "Image" / "Image Datasets"
CACHE = ATLAS / "image_features.csv"

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
GEOM = ["width", "height", "aspect_ratio", "file_size_kb"]
INTEN = ["mean_r", "mean_g", "mean_b", "std_brightness", "corner_mean", "corner_minus_center"]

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
    "BORAN_TOKTAY": {
        "type": "classdirs",
        "root": IMAGE_ROOT / "6.PCOS-ultrasound-dataset by BORAN TOKTAY" / "data",
        "map": {"pcos": 1, "normal": 0, "Normal": 0, "PCOS": 1},
    },
}


def enumerate_images(cfg):
    """Yield (dataset, path, label)."""
    root = cfg["root"]
    if not root.exists():
        return
    if cfg["type"] == "classdirs":
        for cname, lab in cfg["map"].items():
            d = root / cname
            if not d.is_dir():
                continue
            for p in d.rglob("*"):
                if p.suffix.lower() in IMAGE_EXTS:
                    yield p, int(lab)
    elif cfg["type"] == "pcosgen":
        lf = root / cfg["label_file"]
        if not lf.exists():
            return
        lab = (pd.read_excel(lf) if lf.suffix == ".xlsx" else pd.read_csv(lf))
        lab.columns = [str(c).strip().lower() for c in lab.columns]
        imgcol = next((c for c in lab.columns if "image" in c or "file" in c or "name" in c), lab.columns[0])
        ycol = next((c for c in lab.columns if "label" in c or "class" in c or "pcos" in c), lab.columns[-1])
        for _, r in lab.iterrows():
            p = root / str(r[imgcol])
            if not p.exists():
                cands = list(root.rglob(str(r[imgcol])))
                if not cands:
                    continue
                p = cands[0]
            if p.suffix.lower() in IMAGE_EXTS:
                yield p, int(pd.to_numeric(r[ycol], errors="coerce") == 1) if pd.notna(r[ycol]) else None
    elif cfg["type"] == "yolo":
        # image with a YOLO txt label; class id = first column of the label file
        imgdir = None
        for cand in ("images", "train/images", "valid/images", "test/images", ""):
            c = root / cand if cand else root
            if c.is_dir():
                imgdir = c
                break
        if imgdir is None:
            return
        for p in imgdir.rglob("*"):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            txt = None
            for cnd in (p.with_suffix(".txt"),
                        root / "labels" / p.relative_to(imgdir).with_suffix(".txt"),
                        root / "train" / "labels" / p.name.replace(p.suffix, ".txt")):
                if cnd.exists():
                    txt = cnd
                    break
            if txt is None:
                continue
            first = txt.read_text(encoding="utf-8", errors="ignore").strip().split("\n")
            if not first or not first[0].strip():
                continue
            try:
                cid = int(float(first[0].split()[0]))
            except Exception:
                continue
            yield p, 1 if cid == 1 else 0


def extract(path):
    from PIL import Image
    try:
        st = os.stat(path)
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            a = np.asarray(im, dtype=np.float32)
        mean_rgb = a.reshape(-1, 3).mean(axis=0)
        gray = a.mean(axis=2)
        ch = max(1, min(h, w) // 10)
        corners = np.concatenate([gray[:ch, :ch].ravel(), gray[:ch, -ch:].ravel(),
                                  gray[-ch:, :ch].ravel(), gray[-ch:, -ch:].ravel()])
        center = gray[h // 2 - ch:h // 2 + ch, w // 2 - ch:w // 2 + ch]
        return {
            "width": w, "height": h,
            "aspect_ratio": w / h if h else np.nan,
            "file_size_kb": st.st_size / 1024.0,
            "mean_r": float(mean_rgb[0]), "mean_g": float(mean_rgb[1]), "mean_b": float(mean_rgb[2]),
            "std_brightness": float(gray.std()),
            "corner_mean": float(corners.mean()),
            "corner_minus_center": float(corners.mean() - (center.mean() if center.size else np.nan)),
        }
    except Exception:
        return None


def probe(X, y, label):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 40:
        return None
    clf = lambda: ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
    cv = lambda: StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"
    try:
        s = cross_val_score(clf(), X, y, cv=cv(), scoring=scoring)
        a, sd = float(np.mean(s)), float(np.std(s))
    except Exception:
        return None
    rng = np.random.default_rng(0)
    try:
        null = float(np.mean(cross_val_score(clf(), X, rng.permutation(y), cv=cv(), scoring=scoring)))
    except Exception:
        null = float("nan")
    return {"probe": label, "auroc": round(a, 4), "sd": round(sd, 4),
            "label_shuffle_control": round(null, 4), "n": int(len(y))}


def build_cache():
    if CACHE.exists():
        print("cache exists ->", CACHE)
        return pd.read_csv(CACHE)
    rows = []
    for name, cfg in DATASETS.items():
        n = 0
        for p, lab in enumerate_images(cfg):
            if lab is None:
                continue
            f = extract(p)
            if f is None:
                continue
            f.update({"dataset": name, "label": int(lab), "path": str(p)})
            rows.append(f)
            n += 1
            if n % 500 == 0:
                print(f"  [{name}] {n} images ...", flush=True)
        print(f"[{name}] done: {n}")
    df = pd.DataFrame(rows)
    df.to_csv(CACHE, index=False)
    print("wrote", CACHE, len(df), "rows")
    return df


def main():
    df = build_cache()
    print("\n=== geometry vs intensity decomposition ===")
    hdr = f"{'dataset':20} {'n':>6} {'geo':>7} {'inten':>7} {'both':>7} {'geo_shuffle':>12} {'both_shuffle':>13}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for name, g in df.groupby("dataset"):
        y = g["label"].values
        if len(np.unique(y)) < 2:
            continue
        r_geo = probe(g[GEOM].values, y, "geometry_only")
        r_int = probe(g[INTEN].values, y, "intensity_only")
        r_all = probe(g[GEOM + INTEN].values, y, "combined")
        out[name] = {"n": int(len(g)), "geometry_only": r_geo,
                     "intensity_only": r_int, "combined": r_all}
        if r_all:
            print(f"{name:20} {len(g):>6} "
                  f"{(r_geo or {}).get('auroc','-'):>7} "
                  f"{(r_int or {}).get('auroc','-'):>7} "
                  f"{r_all['auroc']:>7} "
                  f"{(r_geo or {}).get('label_shuffle_control','-'):>12} "
                  f"{r_all['label_shuffle_control']:>13}")
    import json
    (ATLAS / "atlas_geometry_intensity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote atlas_geometry_intensity.json")


if __name__ == "__main__":
    main()
