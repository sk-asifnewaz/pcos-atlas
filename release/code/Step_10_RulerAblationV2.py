"""
Review round 5: corrected mask ablation for ibadeus.

Two defects in Step_8 that the review identified:

  (1) DUPLICATE LEAKAGE. ibadeus is 95.7% near-duplicate content, and Step_8 used
      plain 5-fold CV. For a *pixel* model, unlike a summary-statistic probe, a
      near-copy in both train and test does inflate the score. We now use
      StratifiedGroupKFold with the near-duplicate cluster as the group.

  (2) ASPECT-RATIO CONFOUND. Step_8 resized every image to a 64x64 square. ibadeus
      classes differ in aspect ratio (geometry alone reaches 1.0000), so naive square
      resizing distorts the two classes differently and the model can learn the
      distortion rather than the tissue. We now use an aspect-preserving resize with
      centre crop, which removes aspect ratio from the pixel grid entirely.

Reported conditions: full / outer frame removed / frame only, each under
group-aware CV on aspect-preserving images.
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
CACHE_DIR = ATLAS / "cache"

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from PIL import Image

IMG = 64
N_PER_CLASS = 1500
SEED = 0
MAX_HAMMING = 5
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect():
    out = []
    for cls, lab in (("infected", 1), ("noninfected", 0)):
        d = ROOT / cls
        ps = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        rng = np.random.default_rng(SEED)
        for i in rng.choice(len(ps), size=min(N_PER_CLASS, len(ps)), replace=False):
            out.append((str(ps[i]), lab))
    return out


def load_aspect_preserving(path: str, size: int = IMG):
    """Resize preserving aspect so the longest side is `size`, then centre-crop.

    This removes aspect ratio from the pixel grid: after this transform a 4:3 and a
    1:1 source are both `size` x `size` with the same geometry encoding.
    """
    with Image.open(path) as im:
        im = im.convert("L")
        w, h = im.size
        s = size / float(max(w, h))
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))))
        w2, h2 = im.size
        left = max(0, (w2 - size) // 2)
        top = max(0, (h2 - size) // 2)
        im = im.crop((left, top, left + size, top + size))
        if im.size != (size, size):
            canvas = Image.new("L", (size, size), 0)
            canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
            im = canvas
        return np.asarray(im, dtype=np.float32) / 255.0


def load_square(path: str, size: int = IMG):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size)), dtype=np.float32) / 255.0


def clusters_for(paths):
    f = CACHE_DIR / "ibadeus.hashes.json"
    raw = json.loads(f.read_text(encoding="utf-8"))["hashes"]
    by = {}
    for k, v in raw.items():
        by[k.lower()] = [int(x, 16) for x in v]
        by[Path(k).name.lower()] = [int(x, 16) for x in v]
    hs = [by[p.lower()] for p in paths]

    # union-find over 'any dihedral hash within Hamming <= 5'
    n = len(hs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    NC, CB = 6, 64 // 6
    mask = (1 << CB) - 1
    buckets = {}
    for i, h in enumerate(hs):
        for x in h:
            for c in range(NC):
                buckets.setdefault((c, (x >> (c * CB)) & mask), []).append((i, x))
    seen = set()
    for entries in buckets.values():
        for a in range(len(entries)):
            ia, ha = entries[a]
            for b in range(a + 1, len(entries)):
                ib, hb = entries[b]
                if ia == ib:
                    continue
                key = (min(ia, ib), max(ia, ib))
                if key in seen:
                    continue
                seen.add(key)
                if bin(ha ^ hb).count("1") <= MAX_HAMMING:
                    union(ia, ib)
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([remap[r] for r in roots])


def probe_auc(X, y, groups=None):
    clf = lambda: ExtraTreesClassifier(max_depth=8, n_estimators=200, random_state=0, n_jobs=-1)
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        s = cross_val_score(clf(), X, y, cv=cv, scoring="roc_auc")
    else:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        s = cross_val_score(clf(), X, y, cv=cv, groups=groups, scoring="roc_auc")
    return round(float(np.mean(s)), 4), round(float(np.std(s)), 4)


def frame_mask(px):
    m = np.ones((IMG, IMG), np.float32)
    if px > 0:
        m[:px, :] = 0; m[-px:, :] = 0; m[:, :px] = 0; m[:, -px:] = 0
    return m


def frame_only(px):
    m = np.zeros((IMG, IMG), np.float32)
    if px > 0:
        m[:px, :] = 1; m[-px:, :] = 1; m[:, :px] = 1; m[:, -px:] = 1
    return m


def main():
    files = collect()
    paths = [p for p, _ in files]
    y = np.array([lab for _, lab in files])
    groups = clusters_for(paths)
    print(f"images={len(paths)}  near-duplicate clusters={len(set(groups.tolist()))}")

    conds = [
        ("full", np.ones((IMG, IMG), np.float32)),
        ("outer 1px removed", frame_mask(1)),
        ("outer 3px removed", frame_mask(3)),
        ("outer 8px removed", frame_mask(8)),
        ("outer 13px (20%) removed", frame_mask(13)),
        ("only outer 1px frame", frame_only(1)),
        ("only outer 3px frame", frame_only(3)),
        ("only outer 8px frame", frame_only(8)),
    ]

    results = {}
    for label, loader in (("aspect_preserving", load_aspect_preserving),
                          ("naive_square", load_square)):
        print(f"\n=== {label} ===")
        imgs = np.stack([loader(p) for p in paths])
        res = {}
        for cname, mk in conds:
            X = (imgs * mk[None]).reshape(len(imgs), -1)
            a_plain, sd_plain = probe_auc(X, y, groups=None)
            a_grp, sd_grp = probe_auc(X, y, groups=groups)
            res[cname] = {"plain_5fold": [a_plain, sd_plain],
                          "group_aware_5fold": [a_grp, sd_grp]}
            print(f"   {cname:28} plain={a_plain:.4f}  group={a_grp:.4f}  "
                  f"(inflation {a_plain-a_grp:+.4f})")
        results[label] = res

    (ATLAS / "atlas_ruler_ablation_v2.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nwrote atlas_ruler_ablation_v2.json")

    # ---- figure: group-aware, aspect-preserving -------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = results["aspect_preserving"]
    names = [c for c, _ in conds]
    plain = [res[c]["plain_5fold"][0] for c in names]
    grp = [res[c]["group_aware_5fold"][0] for c in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.bar(x - 0.2, plain, 0.4, label="Plain 5-fold", color="#8a8a8a", edgecolor="white")
    ax.bar(x + 0.2, grp, 0.4, label="Group-aware 5-fold", color="#22577a", edgecolor="white")
    for xi, (a, b) in enumerate(zip(plain, grp)):
        ax.text(xi - 0.2, a + 0.012, f"{a:.3f}", ha="center", fontsize=7.4)
        ax.text(xi + 0.2, b + 0.012, f"{b:.3f}", ha="center", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (20%)", "\n(20%)") for n in names], fontsize=8.5, rotation=28, ha='right')
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Mask ablation with aspect-preserving resize and group-aware CV")
    ax.axhline(0.5, color="#666666", linestyle=":", linewidth=1)
    ax.legend(frameon=False, fontsize=8)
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
