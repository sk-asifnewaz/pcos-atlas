#!/usr/bin/env python
"""
Load and verify the released PCOS-ATLAS image manifest.

The release does not redistribute image bytes. This loader resolves each
manifest row against a local copy of the original image collections, checks
that the representative file exists, and optionally verifies its 64-bit
perceptual hash.

Usage
-----
    python load_image_manifest.py \
        --root "/path/to/Image Datasets" \
        --verify-phash

The root is the directory that contains the five dataset folders named in
DATASET_DIRS. The manifest is `../images/image_manifest.csv` relative to this
script by default.

Exit status is 0 only when every representative resolves and, if requested,
every pHash matches.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

# Exact dataset folder names under the image root.
DATASET_DIRS = {
    "Borna": "13.A publicly available ultrasound image dataset for ovarian condition classification (Normal, Dominant Follicle, PCO) by Mahdi-Reza Borna et al",
    "researchworks": "8.PCOS-Detection Computer Vision Dataset by researchworks Workspace",
    "Busakorn": "9.PCOS project Computer Vision Model by Busakorn",
    "VanessaS": "10.Detection of PCOS - Object Detection Computer Vision Model by VanessaS",
    "impro_yvqsf": "12.pcos Computer Vision Model V3 by impro",
}

DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "images" / "image_manifest.csv"


def load_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"dataset", "representative_path", "n_files_in_cluster", "phash"}
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    missing = required - set(rows[0])
    if missing:
        raise SystemExit(f"manifest missing columns: {sorted(missing)}")
    return rows


def resolve(root: Path, row: dict) -> Path:
    dataset = row["dataset"]
    if dataset not in DATASET_DIRS:
        raise SystemExit(f"unknown dataset in manifest: {dataset!r}")
    rel = Path(*row["representative_path"].replace("\\", "/").split("/"))
    return root / DATASET_DIRS[dataset] / rel


def phash(path: Path) -> str:
    try:
        import imagehash
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise SystemExit(
            "phash verification needs imagehash and Pillow: "
            "pip install imagehash pillow"
        ) from exc
    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("RGB"), hash_size=8))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--root", type=Path, required=True,
                    help="directory containing the five image dataset folders")
    ap.add_argument("--dataset", choices=sorted(DATASET_DIRS), default=None,
                    help="restrict to one collection")
    ap.add_argument("--verify-phash", action="store_true",
                    help="recompute each representative pHash and compare with the manifest")
    args = ap.parse_args(argv)

    rows = load_manifest(args.manifest)
    if args.dataset:
        rows = [r for r in rows if r["dataset"] == args.dataset]
    if not rows:
        raise SystemExit("no manifest rows selected")

    counts = Counter()
    files = Counter()
    missing: list[tuple[dict, Path]] = []
    bad_hash: list[tuple[dict, Path, str]] = []

    for row in rows:
        path = resolve(args.root, row)
        counts[row["dataset"]] += 1
        files[row["dataset"]] += int(row["n_files_in_cluster"])
        if not path.is_file():
            missing.append((row, path))
            continue
        if args.verify_phash:
            actual = phash(path)
            if actual != row["phash"].strip().lower():
                bad_hash.append((row, path, actual))

    print(f"manifest: {args.manifest}")
    print(f"root:     {args.root}")
    print(f"clusters: {sum(counts.values()):,}  files represented: {sum(files.values()):,}")
    for dataset in sorted(counts):
        print(f"  {dataset:14s} clusters={counts[dataset]:5,}  files={files[dataset]:6,}")
    print(f"missing representatives: {len(missing)}")
    for row, path in missing[:10]:
        print(f"  MISSING {row['cluster_id']}: {path}")
    print(f"pHash mismatches: {len(bad_hash)}")
    for row, path, actual in bad_hash[:10]:
        print(f"  HASH    {row['cluster_id']}: expected {row['phash']} got {actual} ({path})")

    return 0 if not missing and not bad_hash else 1


if __name__ == "__main__":
    sys.exit(main())
