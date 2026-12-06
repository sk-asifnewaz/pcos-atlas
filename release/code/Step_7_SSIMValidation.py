"""
Review round 4, item 1: corroborate perceptual-hash matching with SSIM.

The containment percentages in the paper rest on imagehash.phash with
MAX_HAMMING=5 under 8 dihedral transforms. Ultrasound imagery is visually
homogeneous, so hash collisions are a plausible concern. This validates the
matching rule against an independent perceptual metric.

Method
------
Per dataset, sample a subset of images, compute the minimum dihedral pHash
distance for every pair in the subset using vectorised XOR + popcount, then:
  * MATCHED   pairs : min distance <= MAX_HAMMING
  * UNMATCHED pairs : min distance >  MAX_HAMMING
Score a sample of each with SSIM and report how well SSIM separates them.

Outputs atlas/atlas_ssim_validation.json and fig7_ssim_validation.png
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
SUBSET = 700
N_PAIRS = 250
SEED = 0


def load_hashes(dataset: str) -> dict[str, list[int]]:
    """Keyed lowercase by both full path and basename, so lookup is case-insensitive."""
    f = CACHE_DIR / f"{dataset}.hashes.json"
    if not f.exists():
        return {}
    raw = json.loads(f.read_text(encoding="utf-8"))["hashes"]
    out: dict[str, list[int]] = {}
    for k, v in raw.items():
        hs = [int(x, 16) for x in v]
        out[k.lower()] = hs
        out[Path(k).name.lower()] = hs
    return out


def min_dihedral_matrix(H: np.ndarray) -> np.ndarray:
    """H: (n, 8) uint64 dihedral hashes -> (n, n) min Hamming across dihedrals."""
    n = H.shape[0]
    M = np.full((n, n), 99, dtype=np.int16)
    for k in range(H.shape[1]):
        x = H[:, k][:, None] ^ H[None, :, k]        # (n, n)
        c = np.zeros(x.shape, dtype=np.int16)
        for b in range(64):
            c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int16)
        np.minimum(M, c, out=M)
    return M


def gray(path: str, size: int = 256):
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size))
        return np.asarray(im, dtype=np.float32) / 255.0


def find_pairs(keyed, rng, want_matched, want_unmatched):
    """Find matched (min dihedral Hamming <= 5) and unmatched pairs efficiently.

    Uses hash buckets: images sharing a chunk of a dihedral hash are candidates.
    Verified exactly afterwards.
    """
    n = len(keyed)
    NC, CB = 6, 64 // 6
    mask = (1 << CB) - 1
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, (_, hs) in enumerate(keyed):
        for h in hs:
            for c in range(NC):
                buckets.setdefault((c, (h >> (c * CB)) & mask), []).append((i, h))

    matched: list[tuple[int, int, int]] = []
    seen = set()
    for entries in buckets.values():
        if len(entries) < 2 or len(matched) >= want_matched * 3:
            continue
        for a in range(len(entries)):
            ia, ha = entries[a]
            for b in range(a + 1, len(entries)):
                ib, hb = entries[b]
                if ia == ib:
                    continue
                key = (ia, ib) if ia < ib else (ib, ia)
                if key in seen:
                    continue
                seen.add(key)
                d = bin(ha ^ hb).count("1")
                if d <= MAX_HAMMING:
                    matched.append((ia, ib, d))
                    if len(matched) >= want_matched * 3:
                        break
            if len(matched) >= want_matched * 3:
                break

    unmatched: list[tuple[int, int, int]] = []
    tries = 0
    while len(unmatched) < want_unmatched and tries < 200000:
        tries += 1
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if i == j:
            continue
        d = min(bin(x ^ y).count("1") for x in keyed[i][1] for y in keyed[j][1])
        if d > MAX_HAMMING:
            unmatched.append((i, j, d))
    return matched, unmatched


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(FEATS)
    report = {}
    all_match, all_unmatch = [], []

    for name, g in df.groupby("dataset"):
        paths = g["path"].tolist()
        hs = load_hashes(name)
        keyed = [(p, hs[p.lower()]) for p in paths
                 if p.lower() in hs or Path(p).name.lower() in hs]
        if len(keyed) < 40:
            print(f"{name:20} skipped (only {len(keyed)} hashed)")
            continue

        matched, unmatched = find_pairs(keyed, rng, N_PAIRS, N_PAIRS)
        if len(matched) < 5 or len(unmatched) < 5:
            print(f"{name:20} skipped (matched={len(matched)} unmatched={len(unmatched)})")
            continue

        def take(pairs):
            pick = rng.choice(len(pairs), size=min(N_PAIRS, len(pairs)), replace=False)
            return [(keyed[pairs[t][0]][0], keyed[pairs[t][1]][0], pairs[t][2]) for t in pick]

        def score(pairs):
            out = []
            for pa, pb, d in pairs:
                try:
                    out.append((float(ssim(gray(pa), gray(pb), data_range=1.0)), d))
                except Exception:
                    continue
            return out

        sm, su = score(take(matched)), score(take(unmatched))
        if not sm or not su:
            print(f"{name:20} skipped (scoring failed)")
            continue
        mm = np.array([x[0] for x in sm])
        mu = np.array([x[0] for x in su])

        from sklearn.metrics import roc_auc_score
        y = np.r_[np.ones(len(mm)), np.zeros(len(mu))]
        s = np.r_[mm, mu]
        auc = float(roc_auc_score(y, s))

        report[name] = {
            "n_images_hashed": int(len(keyed)),
            "n_matched_pairs_found": int(len(matched)),
            "n_unmatched_pairs_sampled": int(len(unmatched)),
            "n_matched_pairs_scored": int(len(mm)),
            "n_unmatched_pairs_scored": int(len(mu)),
            "ssim_matched_mean": round(float(mm.mean()), 4),
            "ssim_matched_min": round(float(mm.min()), 4),
            "ssim_matched_p05": round(float(np.percentile(mm, 5)), 4),
            "ssim_unmatched_mean": round(float(mu.mean()), 4),
            "ssim_unmatched_max": round(float(mu.max()), 4),
            "ssim_unmatched_p95": round(float(np.percentile(mu, 95)), 4),
            "ssim_as_pair_classifier_auc": round(auc, 4),
            "false_match_rate_ssim_below_0.80": round(float((mm < 0.80).mean()), 4),
            "false_match_rate_ssim_below_0.90": round(float((mm < 0.90).mean()), 4),
        }
        all_match.append(mm)
        all_unmatch.append(mu)
        print(f"{name:20} matched SSIM {mm.mean():.4f} (min {mm.min():.4f}) | "
              f"unmatched {mu.mean():.4f} (max {mu.max():.4f}) | "
              f"AUC {auc:.4f} | matched<0.80: {(mm < 0.80).mean():.3f}")

    if not all_match:
        raise SystemExit("no dataset produced usable pairs")

    AM = np.concatenate(all_match)
    AU = np.concatenate(all_unmatch)
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(AM)), np.zeros(len(AU))]
    s = np.r_[AM, AU]
    report["_pooled"] = {
        "n_matched": int(len(AM)), "n_unmatched": int(len(AU)),
        "ssim_matched_mean": round(float(AM.mean()), 4),
        "ssim_matched_min": round(float(AM.min()), 4),
        "ssim_matched_p05": round(float(np.percentile(AM, 5)), 4),
        "ssim_unmatched_mean": round(float(AU.mean()), 4),
        "ssim_unmatched_max": round(float(AU.max()), 4),
        "ssim_unmatched_p95": round(float(np.percentile(AU, 95)), 4),
        "ssim_as_pair_classifier_auc": round(float(roc_auc_score(y, s)), 4),
        "false_match_rate_ssim_below_0.80": round(float((AM < 0.80).mean()), 4),
        "false_match_rate_ssim_below_0.90": round(float((AM < 0.90).mean()), 4),
    }
    print("\nPOOLED:", json.dumps(report["_pooled"], indent=2))
    (ATLAS / "atlas_ssim_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nwrote atlas_ssim_validation.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(AU, bins=bins, alpha=0.62, label=f"Unmatched pHash pairs (n={len(AU):,})",
            color="#c0392b", edgecolor="white")
    ax.hist(AM, bins=bins, alpha=0.62, label=f"Matched pHash pairs (n={len(AM):,})",
            color="#22577a", edgecolor="white")
    ax.axvline(0.80, color="#333333", linestyle="--", linewidth=1.1)
    ax.text(0.805, ax.get_ylim()[1] * 0.92, "SSIM 0.80", fontsize=8, color="#333333")
    ax.set_xlabel("Structural similarity (SSIM)")
    ax.set_ylabel("Number of image pairs")
    ax.set_title("Perceptual-hash matching validated against SSIM")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)
    fig.savefig(OUTFIG / "fig7_ssim_validation.pdf")
    fig.savefig(OUTFIG / "fig7_ssim_validation.png")
    plt.close(fig)
    print("wrote fig7_ssim_validation.pdf/.png")


if __name__ == "__main__":
    main()
