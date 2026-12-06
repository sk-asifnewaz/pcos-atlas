"""
Step_1b3_Shortcut_MetadataOnly.py
Metadata-only shortcut check for the two image datasets not yet shortcut-tested
(handoff section 14.2 item 8): Borna and Shweta_2000.

Method matches the earlier ibadeus / Anagha Choudhari diagnostic so the numbers
are directly comparable across the atlas:

  features  : width, height, aspect_ratio, file_size_kb, mean_r, mean_g, mean_b,
              std_brightness, corner_mean, corner_minus_center
  model     : ExtraTreesClassifier(max_depth=5, n_estimators=200)
  scoring   : 5-fold stratified CV ROC-AUC (mean +/- sd)
  also      : single-feature AUROC per feature (univariate, 5-fold)

A metadata-only AUROC near 1.0 means the class is recoverable from acquisition
artifacts alone, with no clinical content — the shortcut-learning signature.

Output:
  atlas/atlas_shortcut_metadata.csv
  atlas/atlas_shortcut_metadata_detail.json
"""

import os, json, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

IMAGE_ROOT = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\Image\Image Datasets")
OUT_DIR = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "Borna": {
        "root": IMAGE_ROOT / "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al" / "ovarian_ultrasound_dataset",
        "class_dirs": {"PCO": 1, "Normal": 0, "Dominant_Follicle": 2},
    },
    "Shweta_2000": {
        "root": IMAGE_ROOT / "7.2000 Ultrasound Images for PCOS Disease Detection by Shweta",
        "class_dirs": {"pcos": 1, "normal": 0},
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FEATURES = ["width", "height", "aspect_ratio", "file_size_kb",
            "mean_r", "mean_g", "mean_b", "std_brightness",
            "corner_mean", "corner_minus_center"]


def extract(path):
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


def auroc_cv(X, y):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import cross_val_score
    clf = ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
    n_classes = len(set(y))
    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
    try:
        s = cross_val_score(clf, X, y, cv=5, scoring=scoring)
        return float(np.mean(s)), float(np.std(s))
    except Exception:
        return None, None


def main():
    print("=" * 72)
    print("METADATA-ONLY SHORTCUT CHECK (Borna, Shweta_2000)")
    print("=" * 72)

    rows, detail = [], {}

    for name, cfg in DATASETS.items():
        print(f"\n[{name}]")
        recs, labels = [], []
        for cname, clabel in cfg["class_dirs"].items():
            d = cfg["root"] / cname
            if not d.exists():
                print(f"  MISSING class dir: {d}")
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    f = extract(str(p))
                    if f is None:
                        continue
                    recs.append(f)
                    labels.append(clabel)

        if not recs:
            print("  no images extracted")
            continue

        df = pd.DataFrame(recs)
        y = np.array(labels)
        print(f"  {len(df)} images; class counts {dict(Counter(labels))}")

        mean_auc, std_auc = auroc_cv(df[FEATURES].fillna(0), y)

        # binary contrast where a multiclass set has a meaningful pair
        binary_auc = None
        if len(set(y)) > 2 and 1 in set(y) and 0 in set(y):
            m = np.isin(y, [0, 1])
            if m.sum() > 40:
                binary_auc, _ = auroc_cv(df.loc[m, FEATURES].fillna(0), y[m])

        single = {}
        for f in FEATURES:
            mu, sd = auroc_cv(df[[f]].fillna(0), y)
            single[f] = None if mu is None else round(mu, 4)

        flagged = sorted(((k, v) for k, v in single.items() if v is not None),
                         key=lambda kv: -kv[1])
        top_single = flagged[0] if flagged else (None, None)

        print(f"  metadata-only AUROC: {mean_auc:.4f} (+/- {std_auc:.4f})" if mean_auc
              else "  metadata-only AUROC: not computable")
        print(f"  top single feature : {top_single[0]} = {top_single[1]}")

        rows.append({
            "dataset": name,
            "n_images": len(df),
            "class_counts": str(dict(Counter(labels))),
            "metadata_only_auroc": None if mean_auc is None else round(mean_auc, 4),
            "metadata_only_auroc_sd": None if std_auc is None else round(std_auc, 4),
            "binary_pcos_vs_normal_auroc": None if binary_auc is None else round(binary_auc, 4),
            "top_single_feature": top_single[0],
            "top_single_auroc": top_single[1],
            "n_features_auroc_gt_085": int(sum(1 for v in single.values() if v and v > 0.85)),
            "verdict": ("shortcut_flagged" if mean_auc and mean_auc > 0.90
                        else "weak_shortcut" if mean_auc and mean_auc > 0.80
                        else "no_strong_shortcut"),
        })
        detail[name] = {"single_feature_auroc": single,
                        "class_counts": {str(k): v for k, v in Counter(labels).items()}}

    if rows:
        pd.DataFrame(rows).to_csv(OUT_DIR / "atlas_shortcut_metadata.csv", index=False)
        with open(OUT_DIR / "atlas_shortcut_metadata_detail.json", "w", encoding="utf-8") as f:
            json.dump(detail, f, indent=2, default=str)
        print(f"\nWrote {OUT_DIR / 'atlas_shortcut_metadata.csv'}")
        print(f"Wrote {OUT_DIR / 'atlas_shortcut_metadata_detail.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
