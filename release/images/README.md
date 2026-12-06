# Image manifest

`image_manifest.csv` is the deduplicated image manifest for the five image collections
whose licences permit release:

- `Borna` — CC BY 4.0
- `researchworks` — CC BY 4.0
- `Busakorn` — CC BY 4.0
- `VanessaS` — Public Domain
- `impro_yvqsf` — CC BY 4.0

It does **not** contain image bytes. It is a per-file reconstruction manifest.

## Columns

| Column | Meaning |
|---|---|
| `dataset` | Catalogue collection name |
| `licence` | Original licence |
| `source_url` | Original download URL |
| `cluster_id` | Stable ID for one exact dihedral duplicate cluster |
| `representative_path` | Path of one representative file, relative to the dataset root |
| `split` | `train`, `test`, `valid`, or `default` |
| `label` | Class folder for Borna; blank for detection sets (YOLO class IDs are object classes, not PCOS diagnosis) |
| `n_files_in_cluster` | Number of files in the exact duplicate cluster |
| `phash` | 64-bit pHash of the representative file (natural orientation) |

## Deduplication method

Each image was hashed with `imagehash.phash(hash_size=8)` across all eight dihedral
transforms. Two files are in the same cluster when any dihedral hash matches at Hamming
distance 0. Clusters are the connected components of that relation. The manifest reports
one representative per component and the component size.

## Reconstruction

Download the collection from `source_url`, then match each representative path and verify
its pHash. For detection sets, pair images with the original YOLO annotation files; the
YOLO class IDs are object classes (follicle, ovary), not PCOS status.

Image bytes are not redistributed because the source archives are large and the
licences' attribution/ShareAlike terms are best satisfied by pointing to the original
hosts. The manifests are metadata and do not alter the source licences.
