"""
Step_1b2_CrossDataset.py
Cross-dataset duplicate detection.

Step_1b_Image.py hashes each dataset in isolation, so it cannot see duplication
*between* datasets. That is precisely where the most consequential claim lives:
PCOSGen-train vs PCOSGen-test (reported ~26.8% overlap, independently
corroborated by Bhuiyan et al., arXiv 2608.20144 "PelviNeXt").

This script loads the per-dataset hash caches written by Step_1b_Image.py and
builds ONE global BK-tree over every dataset, reporting near-duplicate pairs
whose two members come from different datasets.

Output:
  atlas/atlas_crossdataset.csv
  atlas/atlas_crossdataset_detail.json
"""

import os, json, warnings
from pathlib import Path
from collections import defaultdict

import pandas as pd
import imagehash
import pybktree

warnings.filterwarnings("ignore")

CACHE_DIR = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas\cache")
OUT_DIR = Path(r"D:\Ongoing Research Works\PCOS Journal\Paper-1\Works\atlas")
MAX_HAMMING = 5

# Only these are in the same "family" and worth comparing exhaustively.
FAMILY = {
    "PCOSGen": ["PCOSGen_train", "PCOSGen_test"],
    "ibadeus_family": ["ibadeus"],          # Indirani already proven by MD5
    "detection": ["researchworks", "Busakorn", "VanessaS", "impro_yvqsf"],
    "classification": ["Anagha_Choudhari", "Shweta_2000", "Borna"],
}


def load_hashes(name):
    p = CACHE_DIR / f"{name}.hashes.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f).get("hashes", {})


def main():
    caches = {}
    for p in sorted(CACHE_DIR.glob("*.hashes.json")):
        name = p.name.replace(".hashes.json", "")
        caches[name] = load_hashes(name)
        print(f"{name}: {len(caches[name])} hashed")

    print("\n" + "=" * 72)
    print("CROSS-DATASET NEAR-DUPLICATE DETECTION")
    print("=" * 72)

    rows = []
    detail = {}

    # --- focused family comparisons ---
    for fam, members in FAMILY.items():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                ha, hb = caches.get(a, {}), caches.get(b, {})
                if not ha or not hb:
                    print(f"\n[{a} vs {b}] skipped (missing cache)")
                    continue
                print(f"\n[{a} vs {b}]")

                index = defaultdict(set)
                for path, hlist in hb.items():
                    for hs in hlist:
                        index[imagehash.hex_to_hash(hs)].add(path)

                tree = pybktree.BKTree(
                    lambda x, y: x - y, list(index.keys())
                ) if index else None

                matched_a, matched_b = set(), set()
                pairs = []
                for path, hlist in ha.items():
                    h = imagehash.hex_to_hash(hlist[0])
                    if tree is None:
                        break
                    for dist, nh in tree.find(h, MAX_HAMMING):
                        for other in index[nh]:
                            matched_a.add(path)
                            matched_b.add(other)
                            if len(pairs) < 20:
                                pairs.append({
                                    "a": os.path.basename(path),
                                    "b": os.path.basename(other),
                                    "hamming": int(dist),
                                })

                pct_a = round(100 * len(matched_a) / len(ha), 2) if ha else 0.0
                pct_b = round(100 * len(matched_b) / len(hb), 2) if hb else 0.0
                print(f"  {a}: {len(matched_a)}/{len(ha)} images matched ({pct_a}%)")
                print(f"  {b}: {len(matched_b)}/{len(hb)} images matched ({pct_b}%)")

                rows.append({
                    "dataset_a": a,
                    "dataset_b": b,
                    "family": fam,
                    "n_a": len(ha),
                    "n_b": len(hb),
                    "n_a_matched": len(matched_a),
                    "n_b_matched": len(matched_b),
                    "pct_a_matched": pct_a,
                    "pct_b_matched": pct_b,
                    "verdict": ("duplicate_subset" if pct_a > 90 and pct_b > 90
                                else "partial_overlap" if (pct_a > 5 or pct_b > 5)
                                else "negligible"),
                })
                detail[f"{a}__vs__{b}"] = {
                    "n_a_matched": len(matched_a),
                    "n_b_matched": len(matched_b),
                    "pct_a_matched": pct_a,
                    "pct_b_matched": pct_b,
                    "sample_pairs": pairs,
                }

    # --- global sweep: every pair of datasets, cheap summary ---
    print("\n" + "=" * 72)
    print("GLOBAL SWEEP (all dataset pairs)")
    print("=" * 72)
    names = sorted(caches)
    global_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ha, hb = caches.get(a, {}), caches.get(b, {})
            if not ha or not hb:
                continue
            index = set()
            for path, hlist in hb.items():
                for hs in hlist:
                    index.add(imagehash.hex_to_hash(hs))
            tree = pybktree.BKTree(lambda x, y: x - y, list(index))
            hit_a = 0
            for path, hlist in ha.items():
                h = imagehash.hex_to_hash(hlist[0])
                if any(dist <= MAX_HAMMING for dist, _nh in tree.find(h, MAX_HAMMING)):
                    hit_a += 1
            pct = round(100 * hit_a / len(ha), 2) if ha else 0.0
            if pct > 0.5:
                print(f"  {a} -> {b}: {hit_a}/{len(ha)} ({pct}%)")
            global_rows.append({
                "dataset_a": a, "dataset_b": b,
                "n_a": len(ha), "n_a_matched": hit_a, "pct_a_matched": pct,
            })

    pd.DataFrame(rows).to_csv(OUT_DIR / "atlas_crossdataset.csv", index=False)
    pd.DataFrame(global_rows).to_csv(OUT_DIR / "atlas_crossdataset_global.csv", index=False)
    with open(OUT_DIR / "atlas_crossdataset_detail.json", "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2, default=str)

    print(f"\nWrote {OUT_DIR / 'atlas_crossdataset.csv'}")
    print(f"Wrote {OUT_DIR / 'atlas_crossdataset_global.csv'}")
    print(f"Wrote {OUT_DIR / 'atlas_crossdataset_detail.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
