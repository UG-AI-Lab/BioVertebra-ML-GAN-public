# VerSe subject-based revised-label builder v4

Use this version for the subject-based VerSe19+20 layout where CT files are in `rawdata` and segmentation masks are in `derivatives`.

## Why v3 is not enough

The new tree is BIDS-like:

```text
01_training/rawdata/sub-verse004/sub-verse004_ct.nii.gz
01_training/derivatives/sub-verse004/sub-verse004_seg-vert_msk.nii.gz
```

For multi-series subjects:

```text
02_validation/rawdata/sub-verse400/sub-verse400_split-verse090_ct.nii.gz
02_validation/derivatives/sub-verse400/sub-verse400_split-verse090_seg-vert_msk.nii.gz
```

The v4 builder pairs CT and masks across `rawdata` and `derivatives`.

## Label mapping

- `sub-verse004_ct.nii.gz` maps to `verse004`
- `sub-verse400_split-verse090_ct.nii.gz` maps to `verse090`
- `sub-verse404_split-verse256_ct.nii.gz` maps to `verse256`
- `sub-gl003_dir-ax_ct.nii.gz` maps to `GL003`

If a GL scan has no Genant row, it is excluded from supervised labels and reported.

## Clean cohort

Default clean cohort:

- T1-L5 only
- valid Genant grades 0-3 only
- C1-C7 zeroed in masks
- L6 and T13 zeroed in masks
- cervical-dominant upper-thoracic remnant scans excluded
- missing label cells treated as unavailable, not G0
- non-Genant values such as 5 or 8 excluded and reported

## Run

Use the unified package command from the repository root.

Dry run first:

```bash
biovertebra build-cohort --config biovertebra/preprocessing/verse/research_config.json --dry-run
```

Diagnostic run without stopping:

```bash
biovertebra build-cohort --config biovertebra/preprocessing/verse/research_config.json --no_copy --no_strict
```

Real run:

```bash
biovertebra build-cohort --config biovertebra/preprocessing/verse/research_config.json
```

## Main QC files

- `QC_label_rows_without_discovered_scan.csv`
- `QC_discovered_scans_without_label_row.csv`
- `QC_unpaired_raw_ct_files.csv`
- `QC_label_cells_not_in_discovered_masks.csv`
- `DISCOVERED_rawdata_derivatives_pairs.csv`
- `SCAN_level_mapping_and_filter_report.csv`
- `EXCLUDED_cervical_dominant_series.csv`
- `REPORT_research_ready_summary.csv`
- `run_summary.json`

## Main outputs

- `DATASET_research_ready_T1_L5_valid_Genant_long.csv`
- `DATASET_research_ready_T1_L5_valid_Genant_wide.csv`
- `vertebra_data_local_clean_revised_v4.json`
- cleaned CT and mask files under `verse_subject_research_ready_clean_v4`
