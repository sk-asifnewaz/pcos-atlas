# PCOS-ATLAS data release

**Version 1.2.2** adds four verification outputs used in the manuscript revision (Anagha
MD5 recount, Gawron tuple recount, taxonomy count check, multimodal proxy-label AUC); the
audit results and released data are unchanged from v1.2.1.

This folder contains the source data that the licences permit us to redistribute, plus
deduplicated image manifests for the permitted image collections. It accompanies the
manuscript's 4-collection / 1,267-record binary core and the audit chain
**33 entries → 27 distinct → 23 PCOS-labelled → 21 content-clean → 17 surviving content audit**.

## Tabular data (row-level)

| File | Rows | Licence | Attribution / notes |
|---|---:|---|---|
| `tabular/Kottarathil_full.csv` | 541 | CC BY-NC-SA 4.0 | Prasoon Kottarathil, *Polycystic ovary syndrome (PCOS)*, Kaggle. Non-commercial; ShareAlike applies to derivatives. |
| `tabular/Chaabouni.csv` | 88 | CC BY 4.0 | Khansa Chaabouni, *polycystic ovary syndrome*, Mendeley Data, V1. |
| `tabular/Gawron.csv` | 160 | CC0 1.0 | Iwona Gawron et al., *Chronic inflammation in anovulation and thyroid dysfunction*, Harvard Dataverse. The last two rows are summary-statistic rows, not patients; exclude them for patient-level analysis. |
| `tabular/Sahil_Koli.csv` | 465 | CC0 | Sahil Koli et al., *PCOS 2023 Dataset*, Kaggle. |
| `tabular/Kurdistan.csv` | 242 | CC BY 4.0 | Ismael Mohammed, *A comprehensive endocrine and clinical dataset of 241 women…*, Mendeley Data, V2. |

## Image data (manifests only)

`images/image_manifest.csv` contains one row per exact dihedral duplicate cluster for the
permitted image collections: `Borna`, `researchworks`, `Busakorn`, `VanessaS`, and
`impro_yvqsf`. It does **not** contain image bytes. Each row records the representative
relative path, split, label (where available), exact perceptual hash, and the number of
files in the cluster. Download the images from the `source_url` in
`images/image_manifest.csv` and verify them against the recorded pHash.

## Not released

- `hasaanrana`: the deposit lists “Other (specified in description)” but states no licence terms; only the loader and row hashes are provided.
- `Anagha_Choudhari`, `ibadeus`, `Shweta_2000`, `BORAN_TOKTAY`, `Indirani_A`, `PCOSGen`, and `MMOTU`: not released here (unknown licence, duplicates, or not PCOS).
- `PCOS_ULTRASOUNG_IMAGE_AND_CLINICAL_FEATURE_DATASET`: licence unknown; not released.

## Licence notice

The released files retain their original licences. Attribution is required for all
released collections. The `Kottarathil` rows carry CC BY-NC-SA 4.0; any harmonised
derivative that includes them must carry the same non-commercial ShareAlike licence.
The image manifests are metadata; the images themselves remain under their original
licences and are not redistributed in this folder.

## Reconstruction

`fetch.py` retrieves each source from its publisher and verifies the recorded SHA-256.
`build_harmonized.py` builds the harmonised core and `BUILD_REPORT.md`. The files in
`tabular/` are the permitted source tables, not the harmonised core; the core is
reconstructed from these sources and the `core/` outputs.

## Checksums

`checksums.sha256` lists the SHA-256 of every file in this release. `RELEASE_MANIFEST.csv`
gives the same information with the licence, row/cluster count, attribution, and source
URL for each file.

## Audit outputs

`audit/TableS1_verification_atlas.csv` is the 33-row master atlas with the explicit
`has_pcos_label`, `content_clean`, `tautological_for_pcos`, `survives_content_audit`, and
`in_binary_core` flags. `audit/TableS1_summary.md` gives the chain and definitions.
`audit/atlas/` contains the per-modality audit CSVs/JSONs and the per-file perceptual-hash
caches (`cache_*.json`; eight dihedral pHashes per image). `audit/multimodal/` contains the
multimodal gate report and the plausibility/distance outputs. The four revision checks are
`audit/atlas/anagha_md5_check.json`, `audit/atlas/gawron_tuple_check.json`,
`audit/atlas/taxonomy_check.json`, and `audit/multimodal/proxy_label_auc.json`.

## Code

`code/` contains the audit pipeline (`Step_*.py`), the figure-generation script
(`figures/make_figures.py`), the image-manifest loader/verifier
(`load_image_manifest.py`), and the harmonised build (`harmonized/*.py`), together with
`BUILD_REPORT.md`, `catalogue.csv`, `duplicate_registry.csv`, `licence_manifest.csv`,
`splits_loco.csv`, `baseline_loco_results.csv`, `CITATION.cff`, and `.zenodo.json`.
`fetch.py` verifies the original sources against the recorded SHA-256; `build_harmonized.py`
regenerates the core tables and baseline; the audit scripts regenerate TableS1 and the
figures.

## Scope of the hash record

The per-file image record is a set of eight dihedral perceptual hashes per file
(`audit/atlas/cache_*.json`); MD5 is recorded in `duplicate_registry.csv` for the
byte-identity checks (notably `ibadeus` = `Indirani_A`) and in
`audit/atlas/anagha_md5_check.json` for the Anagha train/test recount. The source manifest
records SHA-256 for every source used in the harmonised build.

