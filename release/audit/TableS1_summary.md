# Table S1 - Complete Verification Atlas

**33 candidate entries**: 19 tabular, 13 image, 1 multimodal. Every file on disk is represented by a row.

## Audit chain

| Stage | Count | Definition |
|---|---:|---|
| Catalogue entries | 33 | 19 tabular + 13 image + 1 multimodal |
| Distinct collections | 27 | `count_as_separate_dataset` sums to 26; PCOSGen train/test count once (+1) |
| PCOS-labelled | 23 | 15 tabular + 8 image; excludes Ghada x2, MMOTU, and the unverified multimodal claim |
| Content-clean | 21 | 23 minus Anagha_Choudhari and ibadeus (severe shortcut/duplicate image artefacts) |
| Survives content audit | 17 | 21 minus Lucas, Saba, Talukder, Gawron (tautological for PCOS prediction) |
| Binary core | 4 | Kottarathil, Chaabouni, Sahil_Koli, hasaanrana |

The chain is computed from explicit columns: `has_pcos_label`, `content_clean`, `tautological_for_pcos`, `survives_content_audit`, and `in_binary_core`. Do not hand-count it.

## Flags in the CSV

- `distinct_collection_id`: collapsed collection key (companions and splits folded).
- `pcos_label_status`: `yes`, `no`, or `claimed_unverified`.
- `has_pcos_label`: 1 for the 23 labelled distinct collections.
- `content_clean`: 1 for the 21 collections left after Anagha/ibadeus.
- `tautological_for_pcos`: 1 for Lucas, Saba, Talukder, Gawron.
- `tautology_basis`: why the target is deterministic for PCOS prediction.
- `survives_content_audit`: 1 for the 17 collections surviving the four tautology exclusions.
- `in_binary_core`: 1 for Kottarathil, Chaabouni, Sahil_Koli, hasaanrana.
- `exclusion_stage`: `none`, `no_label`, `severe_image_artefact`, or `tautological`.
- `entry_role`: `primary`, `companion`, `split`, `repackaged_subset`, or `byte_identical_duplicate`.

## The four tautological collections

| Collection | Basis |
|---|---|
| Lucas_Souza_Soares | `Antral_Follicle_Count` purity/AUC 1.000 |
| Saba_Zafar_Sheet2 | `No. Ovarian Cysts` purity 1.000; `ID` row-order AUC 1.000 |
| Talukder | exact two-of-three Rotterdam rule; 100% agreement |
| Gawron | criterion-tuple purity 1.0000 over PCOS A/B/D/HPOD; retained as a criterion-level track |

## The two severe image artefacts

- **Anagha_Choudhari**: official test split 100% contained in train at exact pHash; hub of the Shweta/BORAN pool.
- **ibadeus**: geometry-only probe AUC 1.000; 77.22% exact duplicate excess; byte-identical to Indirani_A.

## No verified PCOS label

- Ghada Elfadil (1) and (2): no PCOS diagnosis column.
- MMOTU: ovarian tumour segmentation, not PCOS.
- PCOS_ULTRASOUNG multimodal: claims PCOS/Non-PCOS but fails the verification gate; no patient-level join.

## Image redundancy (exact dihedral matching)

- `ibadeus` = `Indirani_A`: 0 MD5 mismatches across 11,784 files.
- `BORAN_TOKTAY`: 100.00% contained in Anagha_Choudhari, 99.95% in Shweta_2000.
- `Shweta_2000`: 97.28% contained in Anagha_Choudhari; cross-dataset SSIM 0.9932.
- `PCOSGen`: 32.15% exact test-in-train overlap (472/1,468); 22.03% reverse (705/3,200); 63.28% / 48.47% permissive.
- Multimodal: 9,996 files → 473 unique at exact dihedral matching (95.27% excess); 422 unique permissive (95.78%). Subsets a and b both reduce to the same 473 images.

## Headline numbers

- Image datasets shortcut-flagged (metadata-only AUROC ≥ 0.90): 8 of 11 evaluable entries.
- Image datasets excluded (duplicate, shortcut, or not PCOS): 6 of 13 entries.
- Tabular datasets label-derived or synthetic: 5 of 19 entries.
- Datasets with a verified patient-level cross-modal join: 1 (Puspita; the multimodal candidate claims one and does not have it).
