"""
BioVertebra Preprocessing Sub-package.

This package provides a unified set of submodules for raw data ingestion, metadata matching,
quality assurance (QA), debug simulation, spine straightening, and vertebral body extraction.

Submodules and Key Functions:
----------------------------
1. ingestion (biovertebra.preprocessing.ingestion)
   - reorient: Reorient and resample CT scans and labels to a standard RAS orientation.
     * Functions: `process_verse_dataset`, `process_ct_mask_pair`
   - autoseg: TotalSegmentator orchestration for auto-generating spine segmentations.
     * Functions: `process_subject`, `find_subject_jobs`
   - compression: High-performance recursive NIfTI volume compression/decompression.
     * Functions: `compress_file`, `decompress_file`, `process_directory`


2. metadata (biovertebra.preprocessing.metadata)
   - indexer: Scans folders to build split JSON configuration files (train/val/test).
     * Functions: `make_from_folders`, `load_existing`, `merge_jsons`
   - clinical: Verifies and updates Genant grades between Excel files and split JSONs.
     * Functions: `load_excel_entries`, `load_json_entries`, `build_report`, `update_rhlv_dataframe`

3. qa (biovertebra.preprocessing.qa)
   - resolution: Audits voxel spacing, dimensions, and filters low-resolution scans.
     * Functions: `check_voxel_resolution`
   - geometry: Validates centroid coordinates, bounding boxes, and spatial alignment.
     * Functions: `verify_centroids_in_bounds`, `compare_dataset_centroids`, `verify_spatial_alignment`
   - inspector: Inspects splits and audits dataset JSON integrity.
     * Functions: `run_json_info`, `run_folder_vs_json`, `run_json_vs_json`
   - validator: Validates slice connectivity and vertebra height constraints.
     * Functions: `build_clean_split_json`, `audit_dataset_labels`
   - pipeline_qa: Runs regression checks on the straightening pipeline.
     * Functions: `validate_straightened_dataset`, `compare_verse_jsons`

4. simulation (biovertebra.preprocessing.simulation)
   - simulate: Emulates the generator's masked training-like volume inputs.
     * Functions: `make_masked_slice_training_like`, `find_z_range`

5. extract_body (biovertebra.preprocessing.extract_body)
   - Clean posterior parts and isolate vertebral bodies using advanced PCA alignment.

6. straighten (biovertebra.preprocessing.straighten)
   - Straightens the 3D spine structure using spline centerlines.

7. verse (biovertebra.preprocessing.verse)
   - Build and filter clinical datasets from VerSe inputs.

Command-line help:
------------------
The supported public workflows are available from the unified executable:
    biovertebra --help
    biovertebra build-cohort --help
    biovertebra extract-body --help
    biovertebra straighten --help

The remaining modules are reusable Python APIs for custom workflows.
"""

from . import extract_body
from . import straighten
from . import verse
from . import ingestion
from . import metadata
from . import qa
from . import simulation

__all__ = ["extract_body", "straighten", "verse", "ingestion", "metadata", "qa", "simulation"]
