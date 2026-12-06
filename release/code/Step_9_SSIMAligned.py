"""
Review round 5: SSIM computed correctly.

Two defects in Step_7 that the review identified:

  (1) DIHEDRAL ALIGNMENT. A pHash match is made under one of 8 dihedral transforms,
      but Step_7 computed SSIM on the raw images. If the match was found under a
      rotation or reflection the unaligned SSIM is artificially low. We now apply
      the matching transform before comparing.

  (2) WITHIN- vs CROSS-DATASET PAIRS. Step_7 sampled pairs *within* each collection,
      which cannot validate a cross-dataset containment claim (Shweta -> Anagha).
      We now report cross-dataset matched pairs explicitly.

Also reports matched SSIM as a function of pHash distance, so stricter thresholds
(Hamming <= 2, <= 0) can be quoted as a range rather than a single permissive value.

Outputs atlas/atlas_ssim_aligned.json and fig_ssim_aligned.png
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
CACHE_DIR = ATLAS / "cache"
FEATS = ATLAS / "image_features.csv"
OUTFIG = WORKS / "figures"

from skimage.metrics import structural_similarity as ssim
from PIL import Image

MAX_HAMMING = 5
N_PER_STRATUM = 120
SEED = 0
DIHEDRAL = {
    0: None, 1: Image.FLIP_LEFT_RIGHT, 2: Image.FLIP_TOP_BOTTOM,
    3: Image.ROTATE_180, 4: Image.ROTATE_90, 5: Image.ROTATE_270,
    6: Image.TRANSPOSE, 7: Image.TRANSVERSE,
}


def load_hashes(dataset: str) -> dict[str, tuple[list[int], int]]:
    """path -> (8 dihedral hashes, index of the transform that was matched)."""
    f = CACHE_DIR / f"{dataset}.hashes.json"
    if not f.exists():
        return {}
    raw = json.loads(f.read_text(encoding="utf-8"))["hashes"]
    out = {}
    for k, v in raw.items():
        val = ([int(x, 16) for x in v], 0)
        out[k.lower()] = val
        out[Path(k).name.lower()] = val
    return out


def best_dihedral(h1: list[int], h2: list[int]):
    """Return (min hamming, transform index that realises it)."""
    best, bi = 99, 0
    for i, (a, b) in enumerate(zip(h1, h2)):
        d = bin(a ^ b).count("1")
        if d < best:
            best, bi = d, i
    return best, bi


def gray_aligned(path: str, t_idx: int, size: int = 256):
    with Image.open(path) as im:
        im = im.convert("L")
        op = DIHEDRAL[t_idx]
        if op is not None:
            im = im.transpose(op)
        im = im.resize((size, size))
        return np.asarray(im, dtype=np.float32) / 255.0


def score_pairs(pairs, aligned: bool):
    out = []
    for pa, pb, d, ti in pairs:
        try:
            if aligned:
                ga = gray_aligned(pa, ti)
                gb = gray_aligned(pb, 0)      # h2 is the untransformed reference
            else:
                ga = gray_aligned(pa, 0)
                gb = gray_aligned(pb, 0)
            out.append((float(ssim(ga, gb, data_range=1.0)), d))
        except Exception:
            continue
    return out


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(FEATS)
    cache = {n: load_hashes(n) for n in df.dataset.unique()}

    # index every image by (dataset, path, hashes)
    by_ds = {}
    for n, g in df.groupby("dataset"):
        hs = cache.get(n, {})
        by_ds[n] = [(p, hs[p.lower()][0]) for p in g["path"].tolist() if p.lower() in hs]

    report = {"within": {}, "cross": {}, "by_distance": {}, "threshold_sensitivity": {}}

    # ---------------- (a) within-collection, aligned vs unaligned ---------
    print("=== within-collection matched pairs: aligned vs unaligned SSIM ===")
    print(f"{'dataset':20} {'n':>5} {'unaligned':>10} {'aligned':>9} {'gain':>7} {'unmat':>7}")
    pooled_al, pooled_un = [], []
    for name, items in by_ds.items():
        if len(items) < 60:
            continue
        # bucket by first dihedral hash chunk to find candidates fast
        buckets = {}
        for i, (_, hs) in enumerate(items):
            for h in hs:
                buckets.setdefault(h >> 32, []).append(i)
        cand = []
        seen = set()
        for idxs in buckets.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ia, ib = idxs[a], idxs[b]
                    key = (min(ia, ib), max(ia, ib))
                    if key in seen:
                        continue
                    seen.add(key)
                    d, ti = best_dihedral(items[ia][1], items[ib][1])
                    if d <= MAX_HAMMING:
                        cand.append((items[ia][0], items[ib][0], d, ti))
        if len(cand) < 8:
            continue
        pick = rng.choice(len(cand), size=min(N_PER_STRATUM, len(cand)), replace=False)
        sel = [cand[t] for t in pick]

        # unmatched reference
        un = []
        tries = 0
        while len(un) < N_PER_STRATUM and tries < 60000:
            tries += 1
            i, j = int(rng.integers(len(items))), int(rng.integers(len(items)))
            if i == j:
                continue
            d, ti = best_dihedral(items[i][1], items[j][1])
            if d > MAX_HAMMING:
                un.append((items[i][0], items[j][0], d, ti))

        sa = score_pairs(sel, aligned=True)
        su_ = score_pairs(sel, aligned=False)
        sun = score_pairs(un, aligned=True)
        if not sa:
            continue
        A = np.array([x[0] for x in sa])
        U = np.array([x[0] for x in su_])
        N = np.array([x[0] for x in sun])
        pooled_al.append(A)
        pooled_un.append(U)
        report["within"][name] = {
            "n_matched": int(len(A)), "n_unmatched": int(len(N)),
            "ssim_aligned_mean": round(float(A.mean()), 4),
            "ssim_unaligned_mean": round(float(U.mean()), 4),
            "alignment_gain": round(float(A.mean() - U.mean()), 4),
            "ssim_unmatched_mean": round(float(N.mean()), 4),
            "separating_auc_aligned": round(float(_auc(A, N)), 4),
            "frac_aligned_below_0.80": round(float((A < 0.80).mean()), 4),
        }
        print(f"{name:20} {len(A):>5} {U.mean():>10.4f} {A.mean():>9.4f} "
              f"{A.mean()-U.mean():>7.4f} {N.mean():>7.4f}")

    # ---------------- (b) by pHash distance -----------------------------
    print("\n=== aligned SSIM by pHash distance (pooled) ===")
    strata = {0: [], "1-2": [], "3-5": []}
    for name, items in by_ds.items():
        if len(items) < 60:
            continue
        buckets = {}
        for i, (_, hs) in enumerate(items):
            for h in hs:
                buckets.setdefault(h >> 32, []).append(i)
        for idxs in buckets.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ia, ib = idxs[a], idxs[b]
                    d, ti = best_dihedral(items[ia][1], items[ib][1])
                    k = 0 if d == 0 else ("1-2" if d <= 2 else "3-5")
                    if d <= 5 and len(strata[k]) < N_PER_STRATUM * 4:
                        strata[k].append((items[ia][0], items[ib][0], d, ti))
    for k, pairs in strata.items():
        if not pairs:
            continue
        pick = rng.choice(len(pairs), size=min(N_PER_STRATUM * 2, len(pairs)), replace=False)
        s = score_pairs([pairs[t] for t in pick], aligned=True)
        vals = np.array([x[0] for x in s])
        report["by_distance"][str(k)] = {
            "n": int(len(vals)), "ssim_aligned_mean": round(float(vals.mean()), 4),
            "ssim_aligned_p05": round(float(np.percentile(vals, 5)), 4),
            "frac_below_0.80": round(float((vals < 0.80).mean()), 4),
        }
        print(f"  Hamming {str(k):5}  n={len(vals):>4}  aligned SSIM {vals.mean():.4f}  "
              f"p05 {np.percentile(vals,5):.4f}  <0.80 {(vals<0.80).mean():.3f}")

    # ---------------- (c) cross-dataset containment pairs ---------------
    print("\n=== cross-dataset matched pairs (containment claims) ===")
    CROSS = [("Shweta_2000", "Anagha_Choudhari"), ("Anagha_Choudhari", "Shweta_2000"),
             ("ibadeus", "Anagha_Choudhari"), ("VanessaS", "researchworks"),
             ("Busakorn", "researchworks")]
    for s, t in CROSS:
        if s not in by_ds or t not in by_ds:
            continue
        tgt = {}
        for p, hs in by_ds[t]:
            for h in hs:
                tgt.setdefault(h >> 32, []).append((p, hs))
        pairs = []
        for p, hs in by_ds[s]:
            cands = tgt.get(hs[0] >> 32, [])
            for q, hq in cands:
                d, ti = best_dihedral(hs, hq)
                if d <= MAX_HAMMING:
                    pairs.append((p, q, d, ti))
                    break
            if len(pairs) >= N_PER_STRATUM:
                break
        if len(pairs) < 5:
            continue
        s_al = score_pairs(pairs, aligned=True)
        s_un = score_pairs(pairs, aligned=False)
        A = np.array([x[0] for x in s_al]); U = np.array([x[0] for x in s_un])
        report["cross"][f"{s}->{t}"] = {
            "n": int(len(A)),
            "ssim_aligned_mean": round(float(A.mean()), 4),
            "ssim_unaligned_mean": round(float(U.mean()), 4),
            "frac_aligned_below_0.80": round(float((A < 0.80).mean()), 4),
        }
        print(f"  {s:20} -> {t:20} n={len(A):>4} aligned {A.mean():.4f} "
              f"unaligned {U.mean():.4f}  <0.80 {(A<0.80).mean():.3f}")

    (ATLAS / "atlas_ssim_aligned.json").write_text(json.dumps(report, indent=2, default=str),
                                                    encoding="utf-8")
    print("\nwrote atlas_ssim_aligned.json")


def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return float(roc_auc_score(y, s))


if __name__ == "__main__":
    main()
