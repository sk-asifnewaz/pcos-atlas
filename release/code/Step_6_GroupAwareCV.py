"""
Review round 3, remaining item: group-aware / de-duplicated CV for the image probe.

The concern: the image probe is cross-validated over individual images, so
near-duplicates can land on both sides of a fold and inflate the AUROC. This is a
real threat for collections like ibadeus (79% duplicate excess).

Method
------
1. Load the per-dihedral perceptual hashes already cached by the audit pipeline.
2. Cluster images by transitive closure of "any dihedral hash pair within Hamming
   distance <= 5" - the same matching rule the containment audit uses.
3. Refit the probe under three schemes and compare:
       plain   : 5-fold stratified over images (the original, optimistic number)
       grouped : 5-fold StratifiedGroupKFold, group = near-duplicate cluster
       dedup   : one representative per cluster, then 5-fold stratified
If plain >> grouped/dedup, the original number was inflated by duplication leakage.

Neighbour search uses multi-index hashing (64-bit hash split into 6 chunks; two
hashes within distance 5 must share at least one chunk exactly), so clustering
scales without an O(n^2) pass.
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

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

MAX_HAMMING = 5
N_CHUNKS = 6
GEOM = ["width", "height", "aspect_ratio", "file_size_kb"]
INTEN = ["mean_r", "mean_g", "mean_b", "std_brightness", "corner_mean", "corner_minus_center"]


# ------------------------------------------------------------------ clustering
class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def popcount(x: int) -> int:
    return bin(x).count("1")


def cluster_hashes(hashes_per_image: list[list[int]]):
    """Union-find over 'any dihedral pair within Hamming<=5'. Returns group ids."""
    dsu = DSU(len(hashes_per_image))
    chunk_bits = 64 // N_CHUNKS
    mask = (1 << chunk_bits) - 1
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, hs in enumerate(hashes_per_image):
        for h in hs:
            for c in range(N_CHUNKS):
                key = (c, (h >> (c * chunk_bits)) & mask)
                buckets.setdefault(key, []).append((i, h))

    seen_pairs = set()
    for key, entries in buckets.items():
        if len(entries) < 2:
            continue
        # entries sharing a chunk are candidates; verify true Hamming
        for a in range(len(entries)):
            ia, ha = entries[a]
            for b in range(a + 1, len(entries)):
                ib, hb = entries[b]
                if ia == ib:
                    continue
                pair = (ia, ib) if ia < ib else (ib, ia)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if popcount(ha ^ hb) <= MAX_HAMMING:
                    dsu.union(ia, ib)

    roots = [dsu.find(i) for i in range(len(hashes_per_image))]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return [remap[r] for r in roots]


def load_clusters(dataset: str, paths: list[str]):
    f = CACHE_DIR / f"{dataset}.hashes.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))["hashes"]
    # normalise keys -> index by lowercase basename as well as full path
    by_path = {}
    for k, v in d.items():
        by_path[k.lower()] = [int(x, 16) for x in v]
        by_path[Path(k).name.lower()] = [int(x, 16) for x in v]
    out = []
    for p in paths:
        hs = by_path.get(p.lower()) or by_path.get(Path(p).name.lower())
        out.append(hs if hs else None)
    return out


# ------------------------------------------------------------------ probes
def fit_probe(X, y, groups=None, mode="plain"):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 40:
        return None
    clf = lambda: ExtraTreesClassifier(max_depth=5, n_estimators=200, random_state=0)
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"
    if mode == "grouped":
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        s = cross_val_score(clf(), X, y, cv=cv, groups=groups, scoring=scoring)
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        s = cross_val_score(clf(), X, y, cv=cv, scoring=scoring)
    return round(float(np.mean(s)), 4), round(float(np.std(s)), 4)


def main():
    df = pd.read_csv(FEATS)
    print(f"feature cache: {len(df)} rows\n")
    hdr = (f"{'dataset':18} {'n_img':>6} {'n_grp':>6} {'largest':>8} "
           f"{'plain':>7} {'grouped':>8} {'dedup':>7}  {'inflation'}")
    print(hdr)
    print("-" * len(hdr))
    report = {}

    for name, g in df.groupby("dataset"):
        g = g.reset_index(drop=True)
        if g["label"].nunique() < 2:
            print(f"{name:18} skipped (single class)")
            continue
        hs = load_clusters(name, g["path"].tolist())
        if hs is None:
            print(f"{name:18} no hash cache")
            continue
        have = [i for i, h in enumerate(hs) if h]
        if len(have) < 40:
            print(f"{name:18} too few hashed images ({len(have)})")
            continue
        sub = g.iloc[have].reset_index(drop=True)
        groups = cluster_hashes([hs[i] for i in have])
        groups = np.asarray(groups)
        y = sub["label"].values
        X = sub[GEOM + INTEN].values

        n_grp = len(set(groups.tolist()))
        sizes = pd.Series(groups).value_counts()
        largest = int(sizes.iloc[0])

        plain = fit_probe(X, y, mode="plain")
        grouped = fit_probe(X, y, groups=groups, mode="grouped")

        # de-duplicated: first row per cluster
        idx = pd.Series(range(len(groups))).groupby(groups).first().values
        dedup = fit_probe(X[idx], y[idx], mode="plain")

        infl = round((plain[0] - grouped[0]), 4) if (plain and grouped) else None
        print(f"{name:18} {len(sub):>6} {n_grp:>6} {largest:>8} "
              f"{plain[0] if plain else '-':>7} {grouped[0] if grouped else '-':>8} "
              f"{dedup[0] if dedup else '-':>7}  {infl}")
        report[name] = {
            "n_images": int(len(sub)), "n_clusters": int(n_grp),
            "largest_cluster": largest,
            "pct_in_non_singleton_clusters": round(
                100 * (pd.Series(groups).value_counts()[lambda s: s > 1].sum()) / len(groups), 2),
            "plain_5fold": plain, "group_aware_5fold": grouped,
            "deduplicated_5fold": dedup,
            "inflation_plain_minus_grouped": infl,
        }

    (ATLAS / "atlas_groupaware_cv.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nwrote atlas_groupaware_cv.json")


if __name__ == "__main__":
    main()
