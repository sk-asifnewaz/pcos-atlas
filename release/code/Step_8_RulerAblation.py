"""
Review round 4, item 2: mask-the-overlay ablation for the ibadeus ruler claim.

The paper claims (consistently with, but not proving) that a model trained on the
ibadeus ultrasound collection attends to a calibration-ruler UI overlay drawn on the
image rather than to tissue. Grad-CAM is a coarse attribution method and we have no
figure for it. This script replaces that claim with a direct spatial ablation:

  1. LOCALISATION  - class-conditional mean-difference map over a 64x64 grid.
     If the discriminative signal is a UI overlay it will concentrate in a thin
     border strip; if it is tissue it will fall on the ovary region.

  2. MASK ABLATION - train the same pixel-level classifier on three conditions:
        full          : all pixels
        border masked : margins zeroed, centre preserved
        centre masked : centre zeroed, margins preserved
     If border-masking collapses performance while centre-masking does not, the
     overlay claim is supported. If the reverse, it is refuted.

  3. Summary-statistic probe under the same masking, for continuity with
     Section 4.5 of the paper.

Outputs atlas/atlas_ruler_ablation.json and fig8_ruler_ablation.png
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

WORKS = Path(__file__).resolve().parent
ATLAS = WORKS / "atlas"
OUTFIG = WORKS / "figures"
ROOT = (WORKS / "Image" / "Image Datasets" /
        "2.PCOS-XAI Ultrasound Real-World Training Dataset by ibadeus")

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from PIL import Image

IMG = 64
N_PER_CLASS = 1500
SEED = 0
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

GEOM = ["width", "height", "aspect_ratio", "file_size_kb"]
INTEN = ["mean_r", "mean_g", "mean_b", "std_brightness", "corner_mean", "corner_minus_center"]


def collect():
    out = []
    for cls, lab in (("infected", 1), ("noninfected", 0)):
        d = ROOT / cls
        ps = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(ps), size=min(N_PER_CLASS, len(ps)), replace=False)
        for i in idx:
            out.append((str(ps[i]), lab))
    return out


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((IMG, IMG)), dtype=np.float32) / 255.0


def masks():
    b = np.ones((IMG, IMG), dtype=np.float32)
    m = IMG // 5                                   # 20% margin
    b[:m, :] = 0; b[-m:, :] = 0; b[:, :m] = 0; b[:, -m:] = 0
    c = np.ones((IMG, IMG), dtype=np.float32)
    q = IMG // 5
    c[q:-q, q:-q] = 0                              # zero the centre, keep border
    return {"full": np.ones((IMG, IMG), np.float32), "border_masked": b, "centre_masked": c}


def probe_auc(X, y):
    clf = ExtraTreesClassifier(max_depth=8, n_estimators=200, random_state=0, n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    s = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    return round(float(np.mean(s)), 4), round(float(np.std(s)), 4)


def main():
    files = collect()
    print(f"collected {len(files)} images (balanced subsample)")
    y = np.array([lab for _, lab in files])
    imgs = np.stack([load(p) for p, _ in files])
    print("image tensor:", imgs.shape)

    # ---- 1. class-conditional mean-difference map ----------------------
    diff = imgs[y == 1].mean(axis=0) - imgs[y == 0].mean(axis=0)
    absd = np.abs(diff)

    # where is the signal? report energy share in the 20% border ring
    m = IMG // 5
    border = np.zeros((IMG, IMG), bool)
    border[:m, :] = True; border[-m:, :] = True; border[:, :m] = True; border[:, -m:] = True
    energy = diff ** 2
    share_border = float(energy[border].sum() / energy.sum())
    # row/col profiles
    rowp = energy.sum(axis=1); colp = energy.sum(axis=0)
    print(f"\nshare of |mean difference|^2 in the 20% border ring: {share_border:.4f}")
    print(f"  top-5 rows by energy: {np.argsort(-rowp)[:5].tolist()} of {IMG}")
    print(f"  top-5 cols by energy: {np.argsort(-colp)[:5].tolist()} of {IMG}")

    # ---- 2. mask ablation on raw pixels --------------------------------
    MK = masks()
    flat = {k: (imgs * v[None, :, :]).reshape(len(imgs), -1) for k, v in MK.items()}
    ablation = {}
    print("\nMASK ABLATION (raw 64x64 pixels, ExtraTrees, 5-fold):")
    for k, X in flat.items():
        a, sd = probe_auc(X, y)
        ablation[k] = {"auroc": a, "sd": sd}
        print(f"   {k:16} AUC={a:.4f}  sd={sd:.4f}")

    # ---- 3. summary-statistic probe under the same masking -------------
    df = pd.read_csv(ATLAS / "image_features.csv")
    sub = df[df.dataset == "ibadeus"].copy()
    # rebuild border/centre-only summary statistics from the loaded pixels
    summ = []
    for i in range(len(imgs)):
        im = imgs[i]
        grey = im
        ch = max(1, IMG // 10)
        corners = np.concatenate([grey[:ch, :ch].ravel(), grey[:ch, -ch:].ravel(),
                                  grey[-ch:, :ch].ravel(), grey[-ch:, -ch:].ravel()])
        center = grey[IMG // 2 - ch:IMG // 2 + ch, IMG // 2 - ch:IMG // 2 + ch]
        summ.append([grey.mean(), grey.std(), corners.mean(),
                     corners.mean() - (center.mean() if center.size else 0)])
    summ = np.array(summ)
    a, sd = probe_auc(summ, y)
    ablation["summary_stats"] = {"auroc": a, "sd": sd,
                                 "note": "mean, std, corner_mean, corner_minus_center"}
    print(f"   {'summary_stats':16} AUC={a:.4f}  sd={sd:.4f}")

    res = {
        "dataset": "ibadeus",
        "n_images_balanced": int(len(imgs)),
        "grid": f"{IMG}x{IMG}",
        "share_of_squared_mean_difference_in_border_ring": round(share_border, 4),
        "border_ring_definition": f"outer {100//5}% margin on each side",
        "ablation": ablation,
    }
    (ATLAS / "atlas_ruler_ablation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nwrote atlas_ruler_ablation.json")

    # ---- figure -------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5))

    im0 = axes[0].imshow(imgs[y == 0].mean(axis=0), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Mean image\nnoninfected", fontsize=9)
    im1 = axes[1].imshow(imgs[y == 1].mean(axis=0), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Mean image\ninfected", fontsize=9)
    lim = float(np.abs(diff).max())
    im2 = axes[2].imshow(diff, cmap="bwr", vmin=-lim, vmax=lim)
    axes[2].set_title("Class-conditional\nmean difference", fontsize=9)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    # overlay the border ring used in the ablation
    ring = np.zeros((IMG, IMG, 4))
    ring[border] = [1, 0, 0, 0.30]
    axes[3].imshow(diff, cmap="bwr", vmin=-lim, vmax=lim)
    axes[3].imshow(ring)
    axes[3].set_title(f"Border ring masked in ablation\n({share_border*100:.1f}% of signal)", fontsize=9)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("ibadeus: where the class difference actually lives", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTFIG / "fig8_ruler_ablation.pdf")
    fig.savefig(OUTFIG / "fig8_ruler_ablation.png")
    plt.close(fig)
    print("wrote fig8_ruler_ablation.pdf/.png")

    # a second figure: ablation bars
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    names = list(ablation.keys())
    vals = [ablation[k]["auroc"] for k in names]
    cols = ["#22577a", "#c0392b", "#e08e0b", "#1e8449"][:len(names)]
    bars = ax.bar([n.replace("_", "\n") for n in names], vals, color=cols, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.axhline(0.5, color="#666666", linestyle=":", linewidth=1)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Mask ablation: which part of the image carries the class signal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUTFIG / "fig9_mask_ablation.pdf")
    fig.savefig(OUTFIG / "fig9_mask_ablation.png")
    plt.close(fig)
    print("wrote fig9_mask_ablation.pdf/.png")


if __name__ == "__main__":
    main()
