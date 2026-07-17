#!/usr/bin/env python3
import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


"""
    Filtering logic explanation:
        enabled: turns filtering on or off
        remove_vertebra_ids_from_mask: vertebra labels to erase from the mask. Here it removes C1 to C5 and keeps C6, C7, and below
        min_remaining_vertebrae: after removal, keep the scan only if at least this many vertebra voxels/instances remain
        min_remaining_distinct_ids: after removal, keep the scan only if at least this many different vertebra IDs remain
        min_remaining_anatomy_regions: after removal, keep the scan only if at least this many anatomy groups remain. Groups are cervical, thoracic, lumbar_sacral
        require_non_cervical_remaining: after removal, at least one remaining vertebra must be thoracic or lumbar_sacral
        exclude_if_remaining_region_sets: drop the scan if the remaining anatomy regions exactly match one of these sets. Here it drops scans that end up only cervical
        apply_region_set_exclusion_only_if_original_has_cervical: if true, apply the previous rule only to scans that originally had cervical vertebrae. Here false means apply it to all scans

        Volume cropping logic explanation (volume_cropping section):
        enabled: when True, the copied CT and mask volumes are spatially cropped to a tight region around the spine.
        This ONLY affects the files written during copy_filtered_dataset; it does NOT alter any analysis,
        statistics, or vertebra metadata. The original source files are never modified.
        padding_voxels: number of extra voxels added around the spine bounding box in every direction (default 30).
        A generous padding ensures that no vertebra border is ever clipped. The crop is always
        clamped to the image boundaries so it is guaranteed never to remove any spine voxel.
        axes: list of axis indices (0, 1, 2) along which cropping is applied. Default [0, 1, 2] (all axes).
        Use [2] to crop only along the z-axis (superior-inferior), or [0, 1] for in-plane only.
"""

def ensure_nibabel():
    if nib is None:
        raise SystemExit("Missing dependency: nibabel. Please install it in your environment.")


def ensure_matplotlib() -> None:
    if plt is None:
        raise SystemExit("Missing dependency: matplotlib. Please install it in your environment.")


VALID_VERTEBRA_IDS = list(range(1, 27))
VALID_VERTEBRA_SET = set(VALID_VERTEBRA_IDS)
ANATOMY_REGIONS = ("cervical", "thoracic", "lumbar_sacral")


def vertebra_label(v_id: int) -> str:
    if 1 <= v_id <= 7:
        return f"C{v_id}"
    if 8 <= v_id <= 19:
        return f"T{v_id - 7}"
    if 20 <= v_id <= 25:
        return f"L{v_id - 19}"
    if v_id == 26:
        return "Sacrum"
    return f"Unknown_{v_id}"


def anatomy_region(v_id: int) -> str:
    if 1 <= v_id <= 7:
        return "cervical"
    if 8 <= v_id <= 19:
        return "thoracic"
    if 20 <= v_id <= 26:
        return "lumbar_sacral"
    return "unknown"


def parse_ct_image_series(value: object) -> Tuple[int, int]:
    text = str(value).strip()
    m = re.fullmatch(r"(\d+)\s+of\s+(\d+)", text)
    if not m:
        raise ValueError(f"Invalid CT_image_series value: {value}")
    idx_1based = int(m.group(1))
    total = int(m.group(2))
    return idx_1based - 1, total


def normalize_split(dataset_value: object) -> str:
    text = str(dataset_value).strip().lower()
    if "train" in text:
        return "Training"
    if "valid" in text or "val" in text:
        return "Validation"
    if "test" in text:
        return "Testing"
    return "Other"


def make_series_name(subject_id: int, ct_image_series: object) -> str:
    series_index, total = parse_ct_image_series(ct_image_series)
    if total == 1:
        return f"sub-verse{int(subject_id):03d}"
    return f"sub-verse{int(subject_id):03d}_series{series_index}"


def safe_int(value: object, default: int = 0) -> int:
    if pd.isna(value):
        return default
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return default


def safe_float(value: object, default: float = 0.0) -> float:
    if pd.isna(value):
        return default
    try:
        return float(value)
    except Exception:
        return default


@dataclass
class SeriesFileRecord:
    input_layout: str
    series_name_on_disk: str
    ct_path: Path
    mask_path: Path
    root_subject_dir: Path
    split_hint_from_folder: Optional[str] = None
    source_subject_dir_name: Optional[str] = None


DEFAULT_CONFIG = {
    "paths": {
        "input_dir": "",
        "csv_metadata": "",
        "output_dir": "verse_reports",
        "filtered_output_dir": "",
        "copy_filtered_dataset": False
    },
    "io": {
        "ct_suffix_raw": "_ct.nii.gz",
        "mask_suffix_raw": "_seg-vert_msk.nii.gz",
        "ct_suffix_reorganized": ".nii.gz",
        "mask_suffix_reorganized": "_seg.nii.gz",
        "output_ct_suffix_reorganized": ".nii.gz",
        "output_mask_suffix_reorganized": "_seg.nii.gz",
        "output_json_suffix_reorganized": ".json",
        "copy_json_sidecars": True,
        "copy_png_sidecars": False,
        "preserve_input_layout_on_copy": True
    },
    "filtering": {
        "enabled": False,
        "remove_vertebra_ids_from_mask": [1, 2, 3, 4, 5, 6],
        "min_remaining_vertebrae": 1,
        "min_remaining_distinct_ids": 1,
        "min_remaining_anatomy_regions": 1,
        "require_non_cervical_remaining": False,
        "exclude_if_remaining_region_sets": [],
        "apply_region_set_exclusion_only_if_original_has_cervical": False
    },
    "volume_cropping": {
        "enabled": False,
        "padding_voxels": 30,
        "axes": [0, 1, 2]
    },
    "vertebra_data_json": {
        "enabled": True,
        "filename": "vertebra_data.json",
        "use_only_kept_after_filter": True,
        "source": "filtered",
        "include_cervical": False,
        "include_foreign_material_x": True,
        "exclude_vertebra_ids": [],
        "exclude_whole_samples_with_foreign_material_x_from_training": False,
        "training_json_splits": ["train"],
        "split_name_map": {
            "Training": "train",
            "Validation": "val",
            "Testing": "test"
        }
    },
    "fold_generation": {
        "enabled": False,
        "n_folds": 3,
        "eligible_splits": ["Training", "Validation"],
        "exclude_patients_with_x_from_training": True,
        "x_holdout_name": "x_holdout",
        "random_seed": 42
    },
    "reporting": {
        "write_scan_level_records": True,
        "write_patient_level_records": True,
        "write_split_case_reports": True,
        "write_qc_report": True,
        "write_mapping_report": True
    },
    "figures": {
        "enabled": True,
        "directory_name": "figures",
        "formats": ["png", "pdf"],
        "dpi": 300,
        "style": "paper",
        "colors": {
            "original": "#4C78A8",
            "filtered": "#F58518",
            "cervical": "#72B7B2",
            "thoracic": "#54A24B",
            "lumbar_sacral": "#E45756",
            "healthy": "#B8B8B8",
            "grade_1": "#9C755F",
            "grade_2": "#ECA82C",
            "grade_3": "#B279A2"
        }
    }
}


def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


class MetadataIndex:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["subject_ID"] = self.df["subject_ID"].astype(int)
        self.df["verse_ID"] = self.df["verse_ID"].astype(int)
        self.df["split"] = self.df["dataset"].apply(normalize_split)
        self.df["series_index"] = self.df["CT_image_series"].apply(lambda x: parse_ct_image_series(x)[0])
        self.df["series_total_for_subject"] = self.df["CT_image_series"].apply(lambda x: parse_ct_image_series(x)[1])
        self.df["series_name"] = self.df.apply(
            lambda row: make_series_name(int(row["subject_ID"]), row["CT_image_series"]), axis=1
        )

        if self.df["verse_ID"].duplicated().any():
            raise ValueError("Metadata verse_ID is not unique")
        if self.df["series_name"].duplicated().any():
            dup = self.df[self.df["series_name"].duplicated(keep=False)][["verse_ID", "subject_ID", "series_name"]]
            raise ValueError(f"Metadata series_name is not unique:\n{dup}")

        self.by_verse_id = {int(row["verse_ID"]): row.copy() for _, row in self.df.iterrows()}
        self.by_series_name = {str(row["series_name"]): row.copy() for _, row in self.df.iterrows()}

    def get_by_verse_id(self, verse_id: int):
        return self.by_verse_id.get(int(verse_id))

    def get_by_series_name(self, series_name: str):
        return self.by_series_name.get(series_name)


def load_metadata(path: Path) -> MetadataIndex:
    try:
        df = pd.read_excel(path, sheet_name="VerSe_dataset", engine="openpyxl")
    except ValueError:
        df = pd.read_excel(path, engine="openpyxl")
    return MetadataIndex(df)


def detect_input_layout(input_dir: Path) -> str:
    has_raw = any(d.is_dir() and d.name.startswith("dataset-verse") for d in input_dir.iterdir())
    has_reorganized = any(d.is_dir() and d.name.startswith("sub-verse") for d in input_dir.iterdir())
    if has_raw:
        return "raw"
    if has_reorganized:
        return "reorganized"
    raise ValueError(f"Could not detect dataset layout in: {input_dir}")


def extract_verse_id_from_raw_basename(base_name: str) -> Optional[int]:
    target = base_name.split("_split-")[-1] if "_split-" in base_name else base_name
    m = re.search(r"verse(\d+)", target)
    return int(m.group(1)) if m else None


def discover_raw_series(input_dir: Path, ct_suffix: str, mask_suffix: str) -> List[SeriesFileRecord]:
    records: List[SeriesFileRecord] = []
    for dataset_root in sorted([d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("dataset-verse")]):
        rawdata_dir = dataset_root / "rawdata"
        derivatives_dir = dataset_root / "derivatives"
        if not rawdata_dir.is_dir() or not derivatives_dir.is_dir():
            continue

        split_hint = normalize_split(dataset_root.name)
        subject_dirs = sorted([d for d in rawdata_dir.iterdir() if d.is_dir()])
        for subj_raw in subject_dirs:
            subj_deriv = derivatives_dir / subj_raw.name
            if not subj_deriv.is_dir():
                continue

            ct_files = sorted(subj_raw.glob(f"*{ct_suffix}"))
            mask_files = sorted(subj_deriv.glob(f"*{mask_suffix}"))
            mask_map = {m.name.replace(mask_suffix, ""): m for m in mask_files}

            for ct_path in ct_files:
                base = ct_path.name.replace(ct_suffix, "")
                mask_path = mask_map.get(base)
                if mask_path is None:
                    continue
                records.append(
                    SeriesFileRecord(
                        input_layout="raw",
                        series_name_on_disk=base,
                        ct_path=ct_path,
                        mask_path=mask_path,
                        root_subject_dir=subj_raw,
                        split_hint_from_folder=split_hint,
                        source_subject_dir_name=subj_raw.name,
                    )
                )
    return records


def discover_reorganized_series(input_dir: Path, mask_suffix: str) -> List[SeriesFileRecord]:
    records: List[SeriesFileRecord] = []
    for subject_dir in sorted([d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("sub-verse")]):
        mask_candidates = sorted(subject_dir.glob(f"*{mask_suffix}"))
        if len(mask_candidates) != 1:
            continue
        mask_path = mask_candidates[0]
        ct_candidates = [p for p in subject_dir.glob("*.nii.gz") if p.name != mask_path.name]
        if len(ct_candidates) != 1:
            continue
        ct_path = ct_candidates[0]
        records.append(
            SeriesFileRecord(
                input_layout="reorganized",
                series_name_on_disk=subject_dir.name,
                ct_path=ct_path,
                mask_path=mask_path,
                root_subject_dir=subject_dir,
                split_hint_from_folder=None,
                source_subject_dir_name=subject_dir.name,
            )
        )
    return records


def discover_series(input_dir: Path, cfg: dict) -> Tuple[str, List[SeriesFileRecord]]:
    layout = detect_input_layout(input_dir)
    io_cfg = cfg["io"]
    if layout == "raw":
        records = discover_raw_series(input_dir, io_cfg["ct_suffix_raw"], io_cfg["mask_suffix_raw"])
    else:
        records = discover_reorganized_series(input_dir, io_cfg["mask_suffix_reorganized"])
    return layout, records


def metadata_row_for_series(file_record: SeriesFileRecord, metadata_index: MetadataIndex):
    if file_record.input_layout == "raw":
        verse_id = extract_verse_id_from_raw_basename(file_record.series_name_on_disk)
        if verse_id is None:
            return None
        return metadata_index.get_by_verse_id(verse_id)
    return metadata_index.get_by_series_name(file_record.series_name_on_disk)


def _meta_cell(meta_row, col: str):
    if isinstance(meta_row, pd.Series):
        if col not in meta_row.index:
            return np.nan
        return meta_row[col]
    if isinstance(meta_row, dict):
        return meta_row.get(col, np.nan)
    if not hasattr(meta_row, col):
        return np.nan
    return getattr(meta_row, col)


def grade_for_vertebra(meta_row, v_id: int) -> int:
    if 1 <= v_id <= 7:
        return 0
    label = vertebra_label(v_id)
    col = f"{label}_fx-g"
    return safe_int(_meta_cell(meta_row, col), 0)


def foreign_material_x_for_vertebra(meta_row, v_id: int) -> bool:
    if v_id not in VALID_VERTEBRA_SET:
        return False
    label = vertebra_label(v_id)
    for suffix in ("fx-g", "fx-s"):
        value = _meta_cell(meta_row, f"{label}_{suffix}")
        if pd.isna(value):
            continue
        if str(value).strip().lower() == "x":
            return True
    return False


def shape_for_vertebra(meta_row, v_id: int) -> int:
    if v_id not in VALID_VERTEBRA_SET:
        return 0
    label = vertebra_label(v_id)
    return safe_int(_meta_cell(meta_row, f"{label}_fx-s"), 0)


def summarize_ids(
    ids: List[int],
    grades: Dict[int, int],
    foreign_material_x: Optional[Dict[int, bool]] = None,
    shapes: Optional[Dict[int, int]] = None,
) -> dict:
    grade_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    anatomy_counts = {"cervical": 0, "thoracic": 0, "lumbar_sacral": 0}
    vertebrae = []
    for v_id in sorted(ids):
        if v_id not in VALID_VERTEBRA_SET:
            continue
        region = anatomy_region(v_id)
        if region in anatomy_counts:
            anatomy_counts[region] += 1
        grade = grades.get(v_id, 0)
        if grade not in grade_counts:
            grade = 0
        grade_counts[grade] += 1
        vertebrae.append({
            "vertebra_id": v_id,
            "vertebra_label": vertebra_label(v_id),
            "anatomy_region": region,
            "grade": grade,
            "shape": int((shapes or {}).get(v_id, 0)),
            "is_fractured": grade > 0,
            "foreign_material_x": bool((foreign_material_x or {}).get(v_id, False)),
        })

    max_grade = max([item["grade"] for item in vertebrae], default=0)
    return {
        "ids": sorted([v for v in ids if v in VALID_VERTEBRA_SET]),
        "labels": [vertebra_label(v) for v in sorted(ids) if v in VALID_VERTEBRA_SET],
        "anatomy_counts": anatomy_counts,
        "grade_counts": grade_counts,
        "fracture_count": grade_counts[1] + grade_counts[2] + grade_counts[3],
        "healthy_count": grade_counts[0],
        "max_grade": max_grade,
        "has_fracture": max_grade > 0,
        "vertebrae": vertebrae,
        "region_set": sorted({anatomy_region(v) for v in ids if v in VALID_VERTEBRA_SET}),
    }


def evaluate_filter(original_ids: List[int], filtered_ids: List[int], cfg: dict) -> Tuple[bool, List[str]]:
    filt = cfg["filtering"]
    if not filt["enabled"]:
        return True, []

    reasons: List[str] = []
    remaining_region_set = sorted({anatomy_region(v) for v in filtered_ids if v in VALID_VERTEBRA_SET})
    remaining_region_set_key = tuple(remaining_region_set)
    exclude_region_sets = {tuple(sorted(x)) for x in filt.get("exclude_if_remaining_region_sets", [])}
    original_has_cervical = any(1 <= v <= 7 for v in original_ids)

    if len(filtered_ids) < int(filt["min_remaining_vertebrae"]):
        reasons.append(f"remaining_vertebrae_lt_{int(filt['min_remaining_vertebrae'])}")
    if len(set(filtered_ids)) < int(filt["min_remaining_distinct_ids"]):
        reasons.append(f"remaining_distinct_ids_lt_{int(filt['min_remaining_distinct_ids'])}")
    if len(remaining_region_set) < int(filt["min_remaining_anatomy_regions"]):
        reasons.append(f"remaining_anatomy_regions_lt_{int(filt['min_remaining_anatomy_regions'])}")
    if filt["require_non_cervical_remaining"] and not any(v >= 8 for v in filtered_ids):
        reasons.append("no_non_cervical_remaining")

    should_apply_region_rule = True
    if filt.get("apply_region_set_exclusion_only_if_original_has_cervical", False):
        should_apply_region_rule = original_has_cervical
    if should_apply_region_rule and remaining_region_set_key in exclude_region_sets:
        reasons.append("remaining_region_set_excluded")

    return len(reasons) == 0, reasons


def as_jsonable_list(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def collect_sidecars(series: SeriesFileRecord, io_cfg: dict) -> List[Path]:
    sidecars: List[Path] = []
    if io_cfg.get("copy_json_sidecars", True):
        sidecars.extend(sorted(series.root_subject_dir.glob("*.json")))
        sidecars.extend(sorted(series.mask_path.parent.glob("*.json")))
    if io_cfg.get("copy_png_sidecars", False):
        sidecars.extend(sorted(series.mask_path.parent.glob("*.png")))
    unique_paths = []
    seen = set()
    for p in sidecars:
        if p.exists() and p not in seen:
            seen.add(p)
            unique_paths.append(p)
    return unique_paths

def get_copy_target_layout(cfg: dict, input_layout: str) -> str:
    if cfg["io"].get("preserve_input_layout_on_copy", True):
        return input_layout
    return "reorganized"


def get_output_paths_for_copy(series_row: dict, cfg: dict) -> dict:
    out_root = Path(cfg["paths"]["filtered_output_dir"])
    input_layout = str(series_row["input_layout"])
    target_layout = get_copy_target_layout(cfg, input_layout)
    split = str(series_row["split"]).lower()
    dataset_root_name = str(series_row.get("dataset_root_name", "") or "")
    series_name = str(series_row["series_name"])
    ct_path = Path(series_row["ct_path"])
    mask_path = Path(series_row["mask_path"])

    if cfg["io"].get("preserve_input_layout_on_copy", True):
        if target_layout == "raw":
            raw_root_name = dataset_root_name if dataset_root_name else f"dataset-verse19{split}"
            ct_out_dir = out_root / raw_root_name / "rawdata" / series_name
            mask_out_dir = out_root / raw_root_name / "derivatives" / series_name
            return {
                "target_layout": target_layout,
                "ct_out_dir": ct_out_dir,
                "mask_out_dir": mask_out_dir,
                "ct_out": ct_out_dir / ct_path.name,
                "mask_out": mask_out_dir / mask_path.name,
            }
        out_dir = out_root / series_name
        return {
            "target_layout": target_layout,
            "ct_out_dir": out_dir,
            "mask_out_dir": out_dir,
            "ct_out": out_dir / ct_path.name,
            "mask_out": out_dir / mask_path.name,
        }

    out_dir = out_root / series_name
    output_ct_suffix = str(cfg['io'].get('output_ct_suffix_reorganized', cfg['io'].get('ct_suffix_reorganized', '.nii.gz')))
    output_mask_suffix = str(cfg['io'].get('output_mask_suffix_reorganized', cfg['io'].get('mask_suffix_reorganized', '_seg.nii.gz')))
    return {
        "target_layout": target_layout,
        "ct_out_dir": out_dir,
        "mask_out_dir": out_dir,
        "ct_out": out_dir / f"{series_name}{output_ct_suffix}",
        "mask_out": out_dir / f"{series_name}{output_mask_suffix}",
    }


def target_sidecar_path(sidecar: Path, ct_path: Path, path_info: dict, series_name: str, cfg: dict) -> Path:
    preserve = cfg["io"].get("preserve_input_layout_on_copy", True)
    target_layout = path_info["target_layout"]
    ct_out_dir = path_info["ct_out_dir"]
    mask_out_dir = path_info["mask_out_dir"]
    json_suffix = str(cfg["io"].get("output_json_suffix_reorganized", ".json"))

    if preserve:
        if target_layout == "raw":
            return (ct_out_dir if sidecar.parent == ct_path.parent else mask_out_dir) / sidecar.name
        return mask_out_dir / sidecar.name

    if sidecar.suffix.lower() == ".json" and sidecar.parent == ct_path.parent:
        return ct_out_dir / f"{series_name}{json_suffix}"
    return mask_out_dir / sidecar.name



def _normalize_json_split(split: str, split_name_map: dict) -> str:
    return str(split_name_map.get(split, str(split).strip().lower()))


def _strip_nii_gz(path_text: str) -> str:
    if path_text.endswith(".nii.gz"):
        return path_text[:-7]
    return str(Path(path_text).with_suffix(""))


def _series_relative_paths(series_name: str, cfg: dict) -> Tuple[str, str]:
    ct_suffix = str(cfg["io"].get("output_ct_suffix_reorganized", cfg["io"].get("ct_suffix_reorganized", ".nii.gz")))
    seg_suffix = str(cfg["io"].get("output_mask_suffix_reorganized", cfg["io"].get("mask_suffix_reorganized", "_seg.nii.gz")))
    image_rel = f"{series_name}\\{_strip_nii_gz(series_name + ct_suffix)}"
    seg_rel = f"{series_name}\\{_strip_nii_gz(series_name + seg_suffix)}"
    return image_rel, seg_rel


def _build_scan_payload_from_row(
    row: pd.Series,
    cfg: dict,
    split_value: str,
    labels_map: dict,
    removal_context: Optional[dict] = None,
) -> dict:
    image_path, seg_path = _series_relative_paths(str(row["series_name"]), cfg)
    payload = {
        "verse_id": int(row["verse_id"]),
        "subject_id": int(row["subject_id"]),
        "split": str(split_value),
        "image_path": image_path,
        "seg_path": seg_path,
        "scanner": safe_int(row.get("scanner", 0), 0),
        "Res": safe_int(row.get("Res", 0), 0),
        "BMD": safe_float(row.get("BMD", 0.0), 0.0),
        "DXA T-value": safe_float(row.get("DXA T-value", 0.0), 0.0),
        "N_vertebrae": safe_int(row.get("N_vertebrae", 0), 0),
        "foreign_material": safe_int(row.get("foreign_material", 0), 0),
        "N_Fx": safe_int(row.get("N_Fx", 0), 0),
        "age": safe_float(row.get("age", 0.0), 0.0),
        "labels": labels_map,
    }
    if removal_context:
        payload["removal_context"] = removal_context
    return payload


def build_full_dataset_vID_outputs(scan_df: pd.DataFrame, cfg: dict, output_dir: Path) -> dict:
    json_cfg = cfg.get("vertebra_data_json", {})
    if not json_cfg.get("enabled", False):
        return {"full_json_path": None, "master_json_path": None}

    source = str(json_cfg.get("source", "filtered")).strip().lower()
    if source not in {"original", "filtered"}:
        raise ValueError("vertebra_data_json.source must be 'original' or 'filtered'")
    use_only_kept = bool(json_cfg.get("use_only_kept_after_filter", True))
    include_cervical = bool(json_cfg.get("include_cervical", False))
    include_foreign_material_x = bool(json_cfg.get("include_foreign_material_x", True))
    exclude_ids = set(int(v) for v in json_cfg.get("exclude_vertebra_ids", []))
    split_name_map = dict(json_cfg.get("split_name_map", {}))
    exclude_whole_samples_x_from_training = bool(json_cfg.get("exclude_whole_samples_with_foreign_material_x_from_training", False))
    training_json_splits = set(str(x) for x in json_cfg.get("training_json_splits", ["train"]))

    source_col = f"{source}_vertebrae"

    def evaluate_label_inclusion(item: dict, split_key: str, sample_has_x: bool) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        v_id = int(item.get("vertebra_id", 0))
        fm_x = bool(item.get("foreign_material_x", False))
        if exclude_whole_samples_x_from_training and split_key in training_json_splits and sample_has_x:
            reasons.append("excluded_training_sample_foreign_material_x")
        if v_id in exclude_ids:
            reasons.append("excluded_vertebra_id")
        if (not include_cervical) and anatomy_region(v_id) == "cervical":
            reasons.append("excluded_cervical")
        if (not include_foreign_material_x) and fm_x:
            reasons.append("excluded_foreign_material_x")
        return len(reasons) == 0, reasons

    def labels_for_row(row: pd.Series) -> Tuple[dict, List[dict]]:
        vertebrae = json.loads(row[source_col]) if row.get(source_col) else []
        sample_has_x = any(bool(item.get("foreign_material_x", False)) for item in vertebrae)
        split_key = _normalize_json_split(str(row["split"]), split_name_map)
        included = {}
        removed = []
        for item in sorted(vertebrae, key=lambda x: int(x.get("vertebra_id", 999))):
            include, reasons = evaluate_label_inclusion(item, split_key, sample_has_x)
            v_id = str(int(item.get("vertebra_id", 0)))
            label_payload = {
                "grade": int(item.get("grade", 0)),
                "shape": int(item.get("shape", 0)),
            }
            if include:
                included[v_id] = label_payload
            else:
                removed.append({
                    "verse_id": int(row["verse_id"]),
                    "subject_id": int(row["subject_id"]),
                    "series_name": str(row["series_name"]),
                    "split": str(row.get("split_raw", row["split"])),
                    "json_split": split_key,
                    "vertebra_id": int(v_id),
                    "vertebra_label": item.get("vertebra_label", vertebra_label(int(v_id))),
                    "grade": int(item.get("grade", 0)),
                    "shape": int(item.get("shape", 0)),
                    "foreign_material_x": bool(item.get("foreign_material_x", False)),
                    "removed_from": "labels",
                    "removal_reasons": reasons,
                })
        return included, removed

    kept_records = []
    removed_scans = []
    removed_vertebrae = []
    zeroed_vertebrae = []

    for _, row in scan_df.sort_values(["split", "subject_id", "series_index", "verse_id"]).iterrows():
        split_raw = str(row.get("split_raw", row["split"]))
        labels_map, removed_labels = labels_for_row(row)
        removed_vertebrae.extend(removed_labels)

        original_items = json.loads(row["original_vertebrae"]) if row.get("original_vertebrae") else []
        filtered_ids = {int(x.get("vertebra_id", 0)) for x in (json.loads(row["filtered_vertebrae"]) if row.get("filtered_vertebrae") else [])}
        removed_ids_cfg = set(json.loads(row["removed_vertebra_ids"])) if row.get("removed_vertebra_ids") else set()
        if bool(row["kept_after_filter"]):
            for item in original_items:
                v_id = int(item.get("vertebra_id", 0))
                if v_id in removed_ids_cfg and v_id not in filtered_ids:
                    zeroed_vertebrae.append({
                        "verse_id": int(row["verse_id"]),
                        "subject_id": int(row["subject_id"]),
                        "series_name": str(row["series_name"]),
                        "split": split_raw,
                        "vertebra_id": v_id,
                        "vertebra_label": item.get("vertebra_label", vertebra_label(v_id)),
                        "grade": int(item.get("grade", 0)),
                        "shape": int(item.get("shape", 0)),
                        "was_present_in_original": True,
                        "is_zeroed_in_filtered_mask": True,
                        "zeroed_by_filter_rule": "remove_vertebra_ids_from_mask",
                    })

        if bool(row["kept_after_filter"]):
            kept_records.append(_build_scan_payload_from_row(row, cfg, split_raw, labels_map))
        else:
            removal_context = {
                "removed_from": "scan",
                "removal_reasons": json.loads(row["exclusion_reasons"]) if row.get("exclusion_reasons") else [],
                "kept_after_filter": False,
            }
            removed_scans.append(_build_scan_payload_from_row(row, cfg, split_raw, labels_map, removal_context=removal_context))

    full_records = list(kept_records)
    if not use_only_kept:
        for _, row in scan_df[scan_df["kept_after_filter"] == False].iterrows():
            split_raw = str(row.get("split_raw", row["split"]))
            labels_map, _ = labels_for_row(row)
            full_records.append(_build_scan_payload_from_row(row, cfg, split_raw, labels_map))

    full_records = sorted(full_records, key=lambda x: (str(x["split"]), int(x["subject_id"]), int(x["verse_id"])))
    kept_records = sorted(kept_records, key=lambda x: (str(x["split"]), int(x["subject_id"]), int(x["verse_id"])))
    full_path = output_dir / "verse_full_dataset_vID.json"
    full_path.write_text(json.dumps(full_records, indent=2), encoding="utf-8")

    master_payload = {
        "schema_version": "1.0",
        "source_json_policy": {
            "source": source,
            "use_only_kept_after_filter": use_only_kept,
            "include_cervical": include_cervical,
            "include_foreign_material_x": include_foreign_material_x,
            "exclude_vertebra_ids": sorted(list(exclude_ids)),
            "exclude_whole_samples_with_foreign_material_x_from_training": exclude_whole_samples_x_from_training,
            "training_json_splits": sorted(list(training_json_splits)),
            "split_name_map": split_name_map,
        },
        "kept_scans": kept_records,
        "removed_scans": sorted(removed_scans, key=lambda x: (str(x["split"]), int(x["subject_id"]), int(x["verse_id"]))),
        "removed_vertebrae": sorted(
            removed_vertebrae,
            key=lambda x: (str(x["split"]), int(x["subject_id"]), int(x["verse_id"]), int(x["vertebra_id"])),
        ),
        "zeroed_vertebrae_in_kept_scans": sorted(
            zeroed_vertebrae,
            key=lambda x: (str(x["split"]), int(x["subject_id"]), int(x["verse_id"]), int(x["vertebra_id"])),
        ),
    }

    master_path = output_dir / "master_vertebra_full_dataset_vID.json"
    master_path.write_text(json.dumps(master_payload, indent=2), encoding="utf-8")
    return {"full_json_path": full_path, "master_json_path": master_path}


def build_vertebra_data_outputs(scan_df: pd.DataFrame, cfg: dict, output_dir: Path) -> dict:
    json_cfg = cfg.get("vertebra_data_json", {})
    result = {
        "json_path": None,
        "included_df": pd.DataFrame(),
        "audit_df": pd.DataFrame(),
        "summary_df": pd.DataFrame(),
        "audit_summary_df": pd.DataFrame(),
        "patient_records_df": pd.DataFrame(),
        "patient_summary_df": pd.DataFrame(),
        "info": {
            "candidate_vertebrae": 0,
            "included_vertebrae": 0,
            "candidate_foreign_material_x": 0,
            "included_foreign_material_x": 0,
            "removed_foreign_material_x": 0,
            "removed_training_samples_with_foreign_material_x_vertebrae": 0,
            "removed_training_samples_with_foreign_material_x_scans": 0,
        },
    }
    if not json_cfg.get("enabled", False):
        return result

    use_only_kept = bool(json_cfg.get("use_only_kept_after_filter", True))
    source = str(json_cfg.get("source", "filtered")).strip().lower()
    if source not in {"original", "filtered"}:
        raise ValueError("vertebra_data_json.source must be 'original' or 'filtered'")

    df = scan_df.copy()
    if use_only_kept:
        df = df[df["kept_after_filter"] == True].copy()

    include_cervical = bool(json_cfg.get("include_cervical", False))
    include_foreign_material_x = bool(json_cfg.get("include_foreign_material_x", True))
    exclude_ids = set(int(v) for v in json_cfg.get("exclude_vertebra_ids", []))
    split_name_map = dict(json_cfg.get("split_name_map", {}))
    exclude_whole_samples_x_from_training = bool(json_cfg.get("exclude_whole_samples_with_foreign_material_x_from_training", False))
    training_json_splits = set(str(x) for x in json_cfg.get("training_json_splits", ["train"]))

    vertebra_col = f"{source}_vertebrae"
    audit_rows = []
    json_out = {}

    for _, row in df.sort_values(["split", "series_name", "verse_id"]).iterrows():
        split_key = split_name_map.get(row["split"], str(row["split"]).strip().lower())
        json_out.setdefault(split_key, {})
        vertebrae = json.loads(row[vertebra_col]) if row.get(vertebra_col) else []
        sample_has_foreign_material_x = any(bool(item.get("foreign_material_x", False)) for item in vertebrae)
        exclude_whole_sample_for_training = bool(
            exclude_whole_samples_x_from_training
            and split_key in training_json_splits
            and sample_has_foreign_material_x
        )
        for item in vertebrae:
            v_id = int(item["vertebra_id"])
            fm_x = bool(item.get("foreign_material_x", False))
            reasons = []
            if exclude_whole_sample_for_training:
                reasons.append("excluded_training_sample_foreign_material_x")
            if v_id in exclude_ids:
                reasons.append("excluded_vertebra_id")
            if (not include_cervical) and anatomy_region(v_id) == "cervical":
                reasons.append("excluded_cervical")
            if (not include_foreign_material_x) and fm_x:
                reasons.append("excluded_foreign_material_x")

            include_in_json = len(reasons) == 0
            audit_row = {
                "split": row["split"],
                "json_split": split_key,
                "subject_id": int(row["subject_id"]),
                "verse_id": int(row["verse_id"]),
                "series_name": str(row["series_name"]),
                "series_index": int(row["series_index"]),
                "kept_after_filter": bool(row["kept_after_filter"]),
                "json_source": source,
                "vertebra_id": v_id,
                "vertebra_label": item.get("vertebra_label", vertebra_label(v_id)),
                "anatomy_region": anatomy_region(v_id),
                "grade": int(item.get("grade", 0)),
                "foreign_material_x": fm_x,
                "sample_has_foreign_material_x": sample_has_foreign_material_x,
                "excluded_whole_sample_for_training": exclude_whole_sample_for_training,
                "included_in_json": include_in_json,
                "json_exclusion_reasons": as_jsonable_list(reasons),
            }
            audit_rows.append(audit_row)

            if include_in_json:
                json_out[split_key][f"{row['series_name']}_{v_id}"] = int(item.get("grade", 0))

    audit_df = pd.DataFrame(audit_rows).sort_values(
        ["split", "subject_id", "series_name", "vertebra_id"]
    ).reset_index(drop=True) if audit_rows else pd.DataFrame()

    included_df = audit_df[audit_df["included_in_json"] == True].copy().reset_index(drop=True) if not audit_df.empty else pd.DataFrame()
    if not included_df.empty:
        ordered = {}
        for split_key in sorted(json_out.keys()):
            items = json_out[split_key]
            ordered[split_key] = dict(sorted(items.items(), key=lambda kv: (kv[0].rsplit("_", 1)[0], int(kv[0].rsplit("_", 1)[1]))))
    else:
        ordered = {split_name_map.get(k, str(k).strip().lower()): {} for k in sorted(df["split"].unique().tolist())} if not df.empty else {}

    output_path = output_dir / str(json_cfg.get("filename", "vertebra_data.json"))
    output_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    result["json_path"] = output_path
    result["audit_df"] = audit_df
    result["included_df"] = included_df

    def summarize_json_records(records_df: pd.DataFrame) -> pd.DataFrame:
        if records_df.empty:
            return pd.DataFrame()
        rows = []
        for split_name, part in [("Overall", records_df)] + list(records_df.groupby("split", dropna=False)):
            row = {
                "split": split_name,
                "total_json_vertebrae": int(len(part)),
                "total_scans": int(part["series_name"].nunique()),
                "total_patients": int(part["subject_id"].nunique()),
                "cervical": int((part["anatomy_region"] == "cervical").sum()),
                "thoracic": int((part["anatomy_region"] == "thoracic").sum()),
                "lumbar_sacral": int((part["anatomy_region"] == "lumbar_sacral").sum()),
                "foreign_material_x": int(part["foreign_material_x"].sum()),
                "healthy_vertebrae": int((part["grade"] == 0).sum()),
                "fractured_vertebrae": int((part["grade"] > 0).sum()),
                "grade_1": int((part["grade"] == 1).sum()),
                "grade_2": int((part["grade"] == 2).sum()),
                "grade_3": int((part["grade"] == 3).sum()),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def summarize_json_audit(records_df: pd.DataFrame) -> pd.DataFrame:
        if records_df.empty:
            return pd.DataFrame()
        rows = []
        for split_name, part in [("Overall", records_df)] + list(records_df.groupby("split", dropna=False)):
            reasons_text = part["json_exclusion_reasons"].astype(str)
            row = {
                "split": split_name,
                "candidate_vertebrae": int(len(part)),
                "included_vertebrae": int(part["included_in_json"].sum()),
                "excluded_vertebrae": int((part["included_in_json"] == False).sum()),
                "candidate_foreign_material_x": int(part["foreign_material_x"].sum()),
                "included_foreign_material_x": int(part[(part["included_in_json"] == True) & (part["foreign_material_x"] == True)].shape[0]),
                "removed_foreign_material_x": int((reasons_text.str.contains("excluded_foreign_material_x")).sum()),
                "removed_training_samples_with_foreign_material_x_vertebrae": int((reasons_text.str.contains("excluded_training_sample_foreign_material_x")).sum()),
                "removed_training_samples_with_foreign_material_x_scans": int(part[part["excluded_whole_sample_for_training"] == True]["series_name"].nunique()),
                "removed_cervical": int((reasons_text.str.contains("excluded_cervical")).sum()),
                "removed_by_explicit_id": int((reasons_text.str.contains("excluded_vertebra_id")).sum()),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def build_json_patient_records(records_df: pd.DataFrame) -> pd.DataFrame:
        if records_df.empty:
            return pd.DataFrame()
        rows = []
        for subject_id, part in records_df.groupby("subject_id", dropna=False):
            row = {
                "subject_id": int(subject_id),
                "split": part["split"].iloc[0],
                "n_scans": int(part["series_name"].nunique()),
                "n_json_vertebrae": int(len(part)),
                "series_names": as_jsonable_list(sorted(part["series_name"].unique().tolist())),
                "vertebra_ids": as_jsonable_list(sorted(part["vertebra_id"].tolist())),
                "cervical": int((part["anatomy_region"] == "cervical").sum()),
                "thoracic": int((part["anatomy_region"] == "thoracic").sum()),
                "lumbar_sacral": int((part["anatomy_region"] == "lumbar_sacral").sum()),
                "foreign_material_x_vertebrae": int(part["foreign_material_x"].sum()),
                "healthy_vertebrae": int((part["grade"] == 0).sum()),
                "fractured_vertebrae": int((part["grade"] > 0).sum()),
                "grade_1": int((part["grade"] == 1).sum()),
                "grade_2": int((part["grade"] == 2).sum()),
                "grade_3": int((part["grade"] == 3).sum()),
                "has_fracture": bool((part["grade"] > 0).any()),
                "max_grade": int(part["grade"].max()) if len(part) else 0,
            }
            rows.append(row)
        return pd.DataFrame(rows).sort_values(["split", "subject_id"]).reset_index(drop=True)

    def summarize_json_patient_records(patient_df: pd.DataFrame) -> pd.DataFrame:
        if patient_df.empty:
            return pd.DataFrame()
        rows = []
        for split_name, part in [("Overall", patient_df)] + list(patient_df.groupby("split", dropna=False)):
            row = {
                "split": split_name,
                "total_patients": int(len(part)),
                "total_json_vertebrae": int(part["n_json_vertebrae"].sum()),
                "avg_json_vertebrae_per_patient": round(float(part["n_json_vertebrae"].mean()), 3),
                "foreign_material_x_patients": int((part["foreign_material_x_vertebrae"] > 0).sum()),
                "fracture_patients": int((part["has_fracture"] == True).sum()),
                "healthy_patients": int((part["has_fracture"] == False).sum()),
                "max_grade_0_patients": int((part["max_grade"] == 0).sum()),
                "max_grade_1_patients": int((part["max_grade"] == 1).sum()),
                "max_grade_2_patients": int((part["max_grade"] == 2).sum()),
                "max_grade_3_patients": int((part["max_grade"] == 3).sum()),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    result["summary_df"] = summarize_json_records(included_df)
    result["audit_summary_df"] = summarize_json_audit(audit_df)
    result["patient_records_df"] = build_json_patient_records(included_df)
    result["patient_summary_df"] = summarize_json_patient_records(result["patient_records_df"])
    result["info"] = {
        "candidate_vertebrae": int(len(audit_df)),
        "included_vertebrae": int(len(included_df)),
        "candidate_foreign_material_x": int(audit_df["foreign_material_x"].sum()) if not audit_df.empty else 0,
        "included_foreign_material_x": int(included_df["foreign_material_x"].sum()) if not included_df.empty else 0,
        "removed_foreign_material_x": int(result["audit_summary_df"].iloc[0]["removed_foreign_material_x"]) if not result["audit_summary_df"].empty else 0,
        "removed_training_samples_with_foreign_material_x_vertebrae": int(result["audit_summary_df"].iloc[0]["removed_training_samples_with_foreign_material_x_vertebrae"]) if not result["audit_summary_df"].empty else 0,
        "removed_training_samples_with_foreign_material_x_scans": int(result["audit_summary_df"].iloc[0]["removed_training_samples_with_foreign_material_x_scans"]) if not result["audit_summary_df"].empty else 0,
    }
    return result


def build_vertebra_data_json(scan_df: pd.DataFrame, cfg: dict, output_dir: Path) -> Optional[Path]:
    outputs = build_vertebra_data_outputs(scan_df, cfg, output_dir)
    return outputs["json_path"]





def compute_spine_crop_slices(
    mask_data: np.ndarray,
    padding: int,
    axes: List[int],
) -> Tuple[slice, slice, slice]:
    """Compute safe crop slices around non-zero mask voxels.

    The crop box is defined by the bounding box of all non-zero voxels in
    ``mask_data``, expanded by ``padding`` voxels along each requested axis
    and clamped to the array boundaries. Axes not listed in ``axes`` receive
    full-range slices so the volume is not cropped along those directions.

    This is guaranteed to be lossless w.r.t. the spine: the bounding box
    already encloses every spine voxel, and positive padding only adds more
    surrounding context.
    """
    shape = mask_data.shape
    nonzero = np.argwhere(mask_data > 0)
    if nonzero.size == 0:
        # Nothing to crop around — return full-range slices
        return (slice(None), slice(None), slice(None))

    lo = nonzero.min(axis=0)  # shape (3,)
    hi = nonzero.max(axis=0)  # shape (3,), inclusive

    slices = []
    for ax in range(3):
        if ax in axes:
            start = max(0, int(lo[ax]) - padding)
            stop = min(shape[ax], int(hi[ax]) + padding + 1)
        else:
            start = 0
            stop = shape[ax]
        slices.append(slice(start, stop))

    return tuple(slices)  # type: ignore[return-value]


def apply_volume_crop(
    img: "nib.Nifti1Image",
    crop_slices: Tuple[slice, slice, slice],
) -> "nib.Nifti1Image":
    """Return a new NIfTI image with the data cropped to ``crop_slices``.

    The affine is updated so that world-space coordinates of all remaining
    voxels are preserved correctly.
    """
    data = np.asanyarray(img.dataobj)[crop_slices].copy()
    # The new origin in voxel coordinates is the start of each slice
    offset = np.array([s.start if s.start is not None else 0 for s in crop_slices], dtype=float)
    affine = img.affine.copy()
    # Shift the translation column: new_origin_world = affine @ [offset, 1]
    affine[:3, 3] = affine[:3, :3] @ offset + affine[:3, 3]
    new_img = img.__class__(data, affine, img.header)
    # Update qform/sform codes to mark the affine as valid
    new_img.set_sform(affine, code=int(img.get_sform(coded=True)[1]))
    new_img.set_qform(affine, code=int(img.get_qform(coded=True)[1]))
    return new_img


def copy_filtered_series(series_row: dict, cfg: dict) -> None:
    if not series_row["kept_after_filter"]:
        return
    filtered_output_dir = cfg["paths"].get("filtered_output_dir", "")
    if not filtered_output_dir:
        return

    series_name = series_row["series_name"]
    ct_path = Path(series_row["ct_path"])
    mask_path = Path(series_row["mask_path"])

    path_info = get_output_paths_for_copy(series_row, cfg)
    ct_out_dir = path_info["ct_out_dir"]
    mask_out_dir = path_info["mask_out_dir"]
    ct_out = path_info["ct_out"]
    mask_out = path_info["mask_out"]

    ct_out_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    # --- Build cleaned mask data ---
    mask_img = nib.load(str(mask_path))
    mask_data = np.asanyarray(mask_img.dataobj).copy()
    remove_ids = set(json.loads(series_row["removed_vertebra_ids"]))
    if np.issubdtype(mask_data.dtype, np.integer):
        for v_id in remove_ids:
            mask_data[mask_data == v_id] = 0
    else:
        for v_id in remove_ids:
            mask_data[np.isclose(mask_data, float(v_id))] = 0.0

    # --- Optional: compute volume crop from the cleaned mask ---
    crop_cfg = cfg.get("volume_cropping", {})
    do_crop = bool(crop_cfg.get("enabled", False))
    if do_crop:
        padding = int(crop_cfg.get("padding_voxels", 30))
        axes = [int(a) for a in crop_cfg.get("axes", [0, 1, 2])]
        crop_slices = compute_spine_crop_slices(mask_data, padding, axes)
    else:
        crop_slices = (slice(None), slice(None), slice(None))

    # --- Save mask (cropped or full) ---
    cleaned_mask_img = mask_img.__class__(mask_data, mask_img.affine, mask_img.header)
    if do_crop:
        cleaned_mask_img = apply_volume_crop(cleaned_mask_img, crop_slices)
    nib.save(cleaned_mask_img, str(mask_out))

    # --- Save CT (cropped or full) ---
    if do_crop:
        ct_img = nib.load(str(ct_path))
        cropped_ct_img = apply_volume_crop(ct_img, crop_slices)
        nib.save(cropped_ct_img, str(ct_out))
    else:
        shutil.copy2(ct_path, ct_out)

    sidecar_paths = [Path(p) for p in json.loads(series_row["sidecar_paths"])]
    for sidecar in sidecar_paths:
        if not sidecar.exists():
            continue
        sidecar_out = target_sidecar_path(sidecar, ct_path, path_info, series_name, cfg)
        sidecar_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sidecar, sidecar_out)


def summarize_scan_df(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for split_name, part in [("Overall", df)] + list(df.groupby("split", dropna=False)):
        row = {
            "summary_scope": prefix,
            "split": split_name,
            "total_scans": int(len(part)),
            "unique_patients": int(part["subject_id"].nunique()),
            "total_vertebrae": int(part[f"{prefix}_total_bones"].sum()),
            "avg_vertebrae_per_scan": round(float(part[f"{prefix}_total_bones"].mean()), 3),
            "cervical": int(part[f"{prefix}_cervical_count"].sum()),
            "thoracic": int(part[f"{prefix}_thoracic_count"].sum()),
            "lumbar_sacral": int(part[f"{prefix}_lumbar_count"].sum()),
            "healthy_vertebrae": int(part[f"{prefix}_healthy_vertebrae"].sum()),
            "fractured_vertebrae": int(part[f"{prefix}_fractured_vertebrae"].sum()),
            "grade_1": int(part[f"{prefix}_grade_1_count"].sum()),
            "grade_2": int(part[f"{prefix}_grade_2_count"].sum()),
            "grade_3": int(part[f"{prefix}_grade_3_count"].sum()),
            "healthy_scans": int((part[f"{prefix}_has_fracture"] == False).sum()),
            "fracture_scans": int((part[f"{prefix}_has_fracture"] == True).sum()),
            "max_grade_0_scans": int((part[f"{prefix}_max_grade"] == 0).sum()),
            "max_grade_1_scans": int((part[f"{prefix}_max_grade"] == 1).sum()),
            "max_grade_2_scans": int((part[f"{prefix}_max_grade"] == 2).sum()),
            "max_grade_3_scans": int((part[f"{prefix}_max_grade"] == 3).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_patient_df(scan_df: pd.DataFrame) -> pd.DataFrame:
    if scan_df.empty:
        return pd.DataFrame()

    def combine_vertebrae(json_series: pd.Series) -> str:
        items = []
        for text in json_series:
            items.extend(json.loads(text))
        items = sorted(items, key=lambda x: (x.get("vertebra_id", 999), x.get("grade", 0), x.get("series_name", "")))
        return json.dumps(items, ensure_ascii=False)

    patient_rows = []
    for subject_id, part in scan_df.groupby("subject_id", dropna=False):
        split = part["split"].iloc[0]
        original_has_fracture = bool(part["original_has_fracture"].any())
        kept_part = part[part["kept_after_filter"] == True].copy()
        filtered_has_fracture = bool(kept_part["filtered_has_fracture"].any()) if not kept_part.empty else False
        row = {
            "subject_id": int(subject_id),
            "split": split,
            "n_series": int(len(part)),
            "is_split_case": bool(len(part) > 1),
            "verse_ids": as_jsonable_list(sorted(part["verse_id"].tolist())),
            "series_names": as_jsonable_list(sorted(part["series_name"].tolist())),
            "kept_series_names": as_jsonable_list(sorted(kept_part["series_name"].tolist())),
            "original_total_bones": int(part["original_total_bones"].sum()),
            "original_cervical_count": int(part["original_cervical_count"].sum()),
            "original_thoracic_count": int(part["original_thoracic_count"].sum()),
            "original_lumbar_count": int(part["original_lumbar_count"].sum()),
            "original_healthy_vertebrae": int(part["original_healthy_vertebrae"].sum()),
            "original_fractured_vertebrae": int(part["original_fractured_vertebrae"].sum()),
            "original_grade_0_count": int(part["original_grade_0_count"].sum()),
            "original_grade_1_count": int(part["original_grade_1_count"].sum()),
            "original_grade_2_count": int(part["original_grade_2_count"].sum()),
            "original_grade_3_count": int(part["original_grade_3_count"].sum()),
            "original_has_fracture": original_has_fracture,
            "original_max_grade": int(part["original_max_grade"].max()),
            "kept_after_filter": bool(not kept_part.empty),
            "kept_series_count": int(len(kept_part)),
            "filtered_total_bones": int(kept_part["filtered_total_bones"].sum()) if not kept_part.empty else 0,
            "filtered_cervical_count": int(kept_part["filtered_cervical_count"].sum()) if not kept_part.empty else 0,
            "filtered_thoracic_count": int(kept_part["filtered_thoracic_count"].sum()) if not kept_part.empty else 0,
            "filtered_lumbar_count": int(kept_part["filtered_lumbar_count"].sum()) if not kept_part.empty else 0,
            "filtered_healthy_vertebrae": int(kept_part["filtered_healthy_vertebrae"].sum()) if not kept_part.empty else 0,
            "filtered_fractured_vertebrae": int(kept_part["filtered_fractured_vertebrae"].sum()) if not kept_part.empty else 0,
            "filtered_grade_0_count": int(kept_part["filtered_grade_0_count"].sum()) if not kept_part.empty else 0,
            "filtered_grade_1_count": int(kept_part["filtered_grade_1_count"].sum()) if not kept_part.empty else 0,
            "filtered_grade_2_count": int(kept_part["filtered_grade_2_count"].sum()) if not kept_part.empty else 0,
            "filtered_grade_3_count": int(kept_part["filtered_grade_3_count"].sum()) if not kept_part.empty else 0,
            "filtered_has_fracture": filtered_has_fracture,
            "filtered_max_grade": int(kept_part["filtered_max_grade"].max()) if not kept_part.empty else 0,
            "original_vertebrae": combine_vertebrae(part["original_vertebrae"]),
            "filtered_vertebrae": combine_vertebrae(kept_part["filtered_vertebrae"]) if not kept_part.empty else as_jsonable_list([]),
        }
        patient_rows.append(row)
    return pd.DataFrame(patient_rows).sort_values(["split", "subject_id"]).reset_index(drop=True)


def summarize_patient_df(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for split_name, part in [("Overall", df)] + list(df.groupby("split", dropna=False)):
        row = {
            "summary_scope": prefix,
            "split": split_name,
            "total_patients": int(len(part)),
            "total_vertebrae": int(part[f"{prefix}_total_bones"].sum()),
            "avg_vertebrae_per_patient": round(float(part[f"{prefix}_total_bones"].mean()), 3),
            "cervical": int(part[f"{prefix}_cervical_count"].sum()),
            "thoracic": int(part[f"{prefix}_thoracic_count"].sum()),
            "lumbar_sacral": int(part[f"{prefix}_lumbar_count"].sum()),
            "healthy_vertebrae": int(part[f"{prefix}_healthy_vertebrae"].sum()),
            "fractured_vertebrae": int(part[f"{prefix}_fractured_vertebrae"].sum()),
            "grade_1": int(part[f"{prefix}_grade_1_count"].sum()),
            "grade_2": int(part[f"{prefix}_grade_2_count"].sum()),
            "grade_3": int(part[f"{prefix}_grade_3_count"].sum()),
            "healthy_patients": int((part[f"{prefix}_has_fracture"] == False).sum()),
            "fracture_patients": int((part[f"{prefix}_has_fracture"] == True).sum()),
            "max_grade_0_patients": int((part[f"{prefix}_max_grade"] == 0).sum()),
            "max_grade_1_patients": int((part[f"{prefix}_max_grade"] == 1).sum()),
            "max_grade_2_patients": int((part[f"{prefix}_max_grade"] == 2).sum()),
            "max_grade_3_patients": int((part[f"{prefix}_max_grade"] == 3).sum()),
            "split_case_patients": int((part["is_split_case"] == True).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def print_summary_block(title: str, summary_df: pd.DataFrame, unit_label: str) -> None:
    if summary_df.empty:
        return
    count_col = 'total_scans' if 'total_scans' in summary_df.columns else 'total_patients'
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    for _, row in summary_df.iterrows():
        print(f"[{row['split']}] {unit_label}: {int(row[count_col])} | vertebrae: {int(row['total_vertebrae'])} | fractured vertebrae: {int(row['fractured_vertebrae'])} | grade1/2/3: {int(row['grade_1'])}/{int(row['grade_2'])}/{int(row['grade_3'])}")


def write_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)



def _figure_colors(cfg: dict) -> dict:
    defaults = DEFAULT_CONFIG["figures"]["colors"]
    colors = dict(defaults)
    colors.update(cfg.get("figures", {}).get("colors", {}))
    return colors


def _get_figure_output_paths(figures_dir: Path, stem: str, cfg: dict) -> List[Path]:
    formats = cfg.get("figures", {}).get("formats", ["png", "pdf"])
    return [figures_dir / f"{stem}.{fmt}" for fmt in formats]


def _save_figure(fig, figures_dir: Path, stem: str, cfg: dict) -> List[str]:
    dpi = int(cfg.get("figures", {}).get("dpi", 300))
    paths = []
    for out_path in _get_figure_output_paths(figures_dir, stem, cfg):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        paths.append(str(out_path))
    plt.close(fig)
    return paths


def _ordered_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df.copy()
    order = ["Overall", "Training", "Validation", "Testing"]
    df = summary_df.copy()
    df["__order"] = df["split"].map({name: i for i, name in enumerate(order)}).fillna(999)
    return df.sort_values("__order").drop(columns="__order").reset_index(drop=True)


def _plot_grouped_stacked(ax, labels, left_values, right_values, stack_keys, color_map, left_label, right_label, ylabel):
    x = np.arange(len(labels), dtype=float)
    width = 0.36
    left_bottom = np.zeros(len(labels), dtype=float)
    right_bottom = np.zeros(len(labels), dtype=float)
    left_totals = np.zeros(len(labels), dtype=float)
    right_totals = np.zeros(len(labels), dtype=float)

    for key in stack_keys:
        lv = np.asarray(left_values[key], dtype=float)
        rv = np.asarray(right_values[key], dtype=float)
        bars_left = ax.bar(
            x - width / 2, lv, width, bottom=left_bottom,
            color=color_map[key], edgecolor="white", linewidth=0.8
        )
        bars_right = ax.bar(
            x + width / 2, rv, width, bottom=right_bottom,
            color=color_map[key], edgecolor="white", linewidth=0.8, hatch="//"
        )

        for i, bar in enumerate(bars_left):
            total = float(np.sum([left_values[k][i] for k in stack_keys]))
            if total > 0 and lv[i] / total >= 0.12 and lv[i] >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    left_bottom[i] + lv[i] / 2,
                    f"{100.0 * lv[i] / total:.0f}%",
                    ha="center", va="center", fontsize=8
                )
        for i, bar in enumerate(bars_right):
            total = float(np.sum([right_values[k][i] for k in stack_keys]))
            if total > 0 and rv[i] / total >= 0.12 and rv[i] >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    right_bottom[i] + rv[i] / 2,
                    f"{100.0 * rv[i] / total:.0f}%",
                    ha="center", va="center", fontsize=8
                )

        left_bottom += lv
        right_bottom += rv
        left_totals += lv
        right_totals += rv

    for xi, total in zip(x - width / 2, left_totals):
        if total > 0:
            ax.text(xi, total + max(left_totals.max(), 1) * 0.015, f"{int(total)}", ha="center", va="bottom", fontsize=9)
    for xi, total in zip(x + width / 2, right_totals):
        if total > 0:
            ax.text(xi, total + max(right_totals.max(), 1) * 0.015, f"{int(total)}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)

    from matplotlib.patches import Patch
    category_handles = [Patch(facecolor=color_map[k], edgecolor="white", label=k.replace("_", " ").title()) for k in stack_keys]
    legend = ax.legend(
        handles=category_handles,
        ncol=min(4, len(category_handles)),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        handlelength=1.8,
        columnspacing=1.2,
    )
    ax.add_artist(legend)


def _add_before_after_note(fig, x: float = 0.82, y: float = 0.52) -> None:
    fig.text(
        x,
        y,
        "Comparison key\nSolid bars: Original\nHatched bars: Kept after cleaning",
        ha="left",
        va="center",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )


def _plot_retention_counts(original_scan_summary: pd.DataFrame, filtered_scan_summary: pd.DataFrame,
                           original_patient_summary: pd.DataFrame, filtered_patient_summary: pd.DataFrame,
                           figures_dir: Path, cfg: dict) -> List[str]:
    colors = _figure_colors(cfg)
    orig_scan = _ordered_summary(original_scan_summary)
    filt_scan = _ordered_summary(filtered_scan_summary)
    orig_pat = _ordered_summary(original_patient_summary)
    filt_pat = _ordered_summary(filtered_patient_summary)

    labels = orig_scan["split"].tolist()
    scan_orig_map = dict(zip(orig_scan["split"], orig_scan["total_scans"]))
    scan_filt_map = dict(zip(filt_scan["split"], filt_scan["total_scans"]))
    pat_orig_map = dict(zip(orig_pat["split"], orig_pat["total_patients"]))
    pat_filt_map = dict(zip(filt_pat["split"], filt_pat["total_patients"]))

    scan_orig = np.asarray([scan_orig_map.get(k, 0) for k in labels], dtype=float)
    scan_filt = np.asarray([scan_filt_map.get(k, 0) for k in labels], dtype=float)
    pat_orig = np.asarray([pat_orig_map.get(k, 0) for k in labels], dtype=float)
    pat_filt = np.asarray([pat_filt_map.get(k, 0) for k in labels], dtype=float)

    x = np.arange(len(labels), dtype=float)
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    for ax, left_vals, right_vals, ylabel, title in [
        (axes[0], scan_orig, scan_filt, "Number of scans", "Scan retention"),
        (axes[1], pat_orig, pat_filt, "Number of patients", "Patient retention"),
    ]:
        ax.bar(x - width / 2, left_vals, width, color=colors["original"], edgecolor="white", linewidth=0.8, label="Original")
        ax.bar(x + width / 2, right_vals, width, color=colors["filtered"], edgecolor="white", linewidth=0.8, label="Kept after cleaning")
        for xi, ov, fv in zip(x, left_vals, right_vals):
            if ov > 0:
                ax.text(xi - width / 2, ov + max(ov, 1) * 0.015, f"{int(ov)}", ha="center", va="bottom", fontsize=9)
                ax.text(xi + width / 2, fv + max(ov, 1) * 0.015, f"{int(fv)}\n({(100.0 * fv / ov):.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    fig.suptitle("Dataset size before and after cleaning", fontsize=13, fontweight="bold")
    return _save_figure(fig, figures_dir, "figure_01_retention_counts", cfg)


def _plot_region_distribution(original_summary: pd.DataFrame, filtered_summary: pd.DataFrame, level_label: str,
                              figures_dir: Path, cfg: dict) -> List[str]:
    colors = _figure_colors(cfg)
    orig = _ordered_summary(original_summary)
    filt = _ordered_summary(filtered_summary)
    labels = orig["split"].tolist()
    keys = ["cervical", "thoracic", "lumbar_sacral"]
    left_values = {k: [int(v) for v in orig[k].tolist()] for k in keys}
    filt_maps = {k: dict(zip(filt["split"], filt[k])) for k in keys}
    right_values = {k: [int(filt_maps[k].get(lbl, 0)) for lbl in labels] for k in keys}
    color_map = {k: colors[k] for k in keys}

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(left=0.10, right=0.78, bottom=0.26, top=0.88)
    _plot_grouped_stacked(ax, labels, left_values, right_values, keys, color_map, "Original", "Kept after cleaning", "Vertebrae count")
    ax.set_title(f"Regional vertebra distribution at {level_label} level", pad=12)
    _add_before_after_note(fig)
    return _save_figure(fig, figures_dir, f"figure_02_region_distribution_{level_label.lower()}", cfg)


def _plot_fracture_distribution(original_summary: pd.DataFrame, filtered_summary: pd.DataFrame, level_label: str,
                                figures_dir: Path, cfg: dict) -> List[str]:
    colors = _figure_colors(cfg)
    orig = _ordered_summary(original_summary)
    filt = _ordered_summary(filtered_summary)
    labels = orig["split"].tolist()
    keys = ["healthy_vertebrae", "grade_1", "grade_2", "grade_3"]
    left_values = {k: [int(v) for v in orig[k].tolist()] for k in keys}
    filt_maps = {k: dict(zip(filt["split"], filt[k])) for k in keys}
    right_values = {k: [int(filt_maps[k].get(lbl, 0)) for lbl in labels] for k in keys}
    color_map = {
        "healthy_vertebrae": colors["healthy"],
        "grade_1": colors["grade_1"],
        "grade_2": colors["grade_2"],
        "grade_3": colors["grade_3"],
    }

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(left=0.10, right=0.78, bottom=0.26, top=0.88)
    _plot_grouped_stacked(ax, labels, left_values, right_values, keys, color_map, "Original", "Kept after cleaning", "Vertebrae count")
    ax.set_title(f"Fracture-grade distribution at {level_label} level", pad=12)
    _add_before_after_note(fig)
    return _save_figure(fig, figures_dir, f"figure_03_fracture_distribution_{level_label.lower()}", cfg)


def _plot_patient_max_grade(original_patient_summary: pd.DataFrame, filtered_patient_summary: pd.DataFrame,
                            figures_dir: Path, cfg: dict) -> List[str]:
    colors = _figure_colors(cfg)
    orig = _ordered_summary(original_patient_summary)
    filt = _ordered_summary(filtered_patient_summary)
    labels = orig["split"].tolist()
    keys = ["max_grade_0_patients", "max_grade_1_patients", "max_grade_2_patients", "max_grade_3_patients"]
    left_values = {k: [int(v) for v in orig[k].tolist()] for k in keys}
    filt_maps = {k: dict(zip(filt["split"], filt[k])) for k in keys}
    right_values = {k: [int(filt_maps[k].get(lbl, 0)) for lbl in labels] for k in keys}
    color_map = {
        "max_grade_0_patients": colors["healthy"],
        "max_grade_1_patients": colors["grade_1"],
        "max_grade_2_patients": colors["grade_2"],
        "max_grade_3_patients": colors["grade_3"],
    }

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(left=0.10, right=0.78, bottom=0.26, top=0.88)
    _plot_grouped_stacked(ax, labels, left_values, right_values, keys, color_map, "Original", "Kept after cleaning", "Patient count")
    ax.set_title("Patient maximum-fracture-grade distribution", pad=12)
    _add_before_after_note(fig)
    return _save_figure(fig, figures_dir, "figure_04_patient_max_grade_distribution", cfg)




def _plot_single_stacked(ax, labels, values, stack_keys, color_map, ylabel):
    x = np.arange(len(labels), dtype=float)
    width = 0.62
    bottoms = np.zeros(len(labels), dtype=float)
    totals = np.zeros(len(labels), dtype=float)

    for key in stack_keys:
        vals = np.asarray(values[key], dtype=float)
        bars = ax.bar(
            x, vals, width, bottom=bottoms, color=color_map[key],
            edgecolor="white", linewidth=0.8
        )
        for i, bar in enumerate(bars):
            total = float(np.sum([values[k][i] for k in stack_keys]))
            if total > 0 and vals[i] / total >= 0.14 and vals[i] >= 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottoms[i] + vals[i] / 2,
                    f"{100.0 * vals[i] / total:.0f}%",
                    ha="center", va="center", fontsize=8
                )
        bottoms += vals
        totals += vals

    for xi, total in zip(x, totals):
        if total > 0:
            ax.text(xi, total + max(totals.max(), 1) * 0.02, f"{int(total)}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    category_handles = [Patch(facecolor=color_map[k], edgecolor="white", label=k.replace("_", " ").title()) for k in stack_keys]
    ax.legend(handles=category_handles, ncol=min(4, len(category_handles)), frameon=False)



def _figure_export_tables_dir(figures_dir: Path, cfg: dict) -> Path:
    fig_cfg = cfg.get("figures", {})
    tables_dir = figures_dir / str(fig_cfg.get("data_directory_name", "data"))
    tables_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir


def _df_to_records(df: pd.DataFrame) -> List[dict]:
    if df is None or df.empty:
        return []
    out = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.integer, np.int64, np.int32)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating, np.float64, np.float32)):
                clean[k] = float(v)
            else:
                clean[k] = v
        out.append(clean)
    return out


def export_figure_data(output_dir: Path, cfg: dict, original_scan_summary: pd.DataFrame, filtered_scan_summary: pd.DataFrame,
                       original_patient_summary: pd.DataFrame, filtered_patient_summary: pd.DataFrame,
                       final_json_summary: Optional[pd.DataFrame] = None) -> dict:
    fig_cfg = cfg.get("figures", {})
    result = {"json_path": None, "csv_paths": []}
    if not fig_cfg.get("enabled", True):
        return result
    if not fig_cfg.get("export_plot_data", True):
        return result

    figures_dir = output_dir / str(fig_cfg.get("directory_name", "figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir = _figure_export_tables_dir(figures_dir, cfg)

    payload = {
        "figure_01_retention_counts": {
            "scan_level": _df_to_records(_ordered_summary(original_scan_summary).rename(columns={"total_scans": "original_total_scans"}).merge(
                _ordered_summary(filtered_scan_summary)[["split", "total_scans"]].rename(columns={"total_scans": "kept_total_scans"}),
                on="split", how="left"
            )),
            "patient_level": _df_to_records(_ordered_summary(original_patient_summary).rename(columns={"total_patients": "original_total_patients"}).merge(
                _ordered_summary(filtered_patient_summary)[["split", "total_patients"]].rename(columns={"total_patients": "kept_total_patients"}),
                on="split", how="left"
            )),
        },
        "figure_02_region_distribution_scan": {
            "original": _df_to_records(_ordered_summary(original_scan_summary)[["split", "cervical", "thoracic", "lumbar_sacral"]]),
            "kept_after_cleaning": _df_to_records(_ordered_summary(filtered_scan_summary)[["split", "cervical", "thoracic", "lumbar_sacral"]]),
        },
        "figure_03_fracture_distribution_scan": {
            "original": _df_to_records(_ordered_summary(original_scan_summary)[["split", "healthy_vertebrae", "grade_1", "grade_2", "grade_3"]]),
            "kept_after_cleaning": _df_to_records(_ordered_summary(filtered_scan_summary)[["split", "healthy_vertebrae", "grade_1", "grade_2", "grade_3"]]),
        },
        "figure_04_patient_max_grade_distribution": {
            "original": _df_to_records(_ordered_summary(original_patient_summary)[["split", "max_grade_0_patients", "max_grade_1_patients", "max_grade_2_patients", "max_grade_3_patients"]]),
            "kept_after_cleaning": _df_to_records(_ordered_summary(filtered_patient_summary)[["split", "max_grade_0_patients", "max_grade_1_patients", "max_grade_2_patients", "max_grade_3_patients"]]),
        },
    }

    csv_specs = [
        ("figure_01_retention_scan.csv", _ordered_summary(original_scan_summary).rename(columns={"total_scans": "original_total_scans"}).merge(
            _ordered_summary(filtered_scan_summary)[["split", "total_scans"]].rename(columns={"total_scans": "kept_total_scans"}), on="split", how="left"
        )),
        ("figure_01_retention_patient.csv", _ordered_summary(original_patient_summary).rename(columns={"total_patients": "original_total_patients"}).merge(
            _ordered_summary(filtered_patient_summary)[["split", "total_patients"]].rename(columns={"total_patients": "kept_total_patients"}), on="split", how="left"
        )),
        ("figure_02_region_distribution_original.csv", _ordered_summary(original_scan_summary)[["split", "cervical", "thoracic", "lumbar_sacral"]]),
        ("figure_02_region_distribution_kept.csv", _ordered_summary(filtered_scan_summary)[["split", "cervical", "thoracic", "lumbar_sacral"]]),
        ("figure_03_fracture_distribution_original.csv", _ordered_summary(original_scan_summary)[["split", "healthy_vertebrae", "grade_1", "grade_2", "grade_3"]]),
        ("figure_03_fracture_distribution_kept.csv", _ordered_summary(filtered_scan_summary)[["split", "healthy_vertebrae", "grade_1", "grade_2", "grade_3"]]),
        ("figure_04_patient_max_grade_original.csv", _ordered_summary(original_patient_summary)[["split", "max_grade_0_patients", "max_grade_1_patients", "max_grade_2_patients", "max_grade_3_patients"]]),
        ("figure_04_patient_max_grade_kept.csv", _ordered_summary(filtered_patient_summary)[["split", "max_grade_0_patients", "max_grade_1_patients", "max_grade_2_patients", "max_grade_3_patients"]]),
    ]

    if final_json_summary is not None and not final_json_summary.empty:
        payload["figure_05_final_json_summary"] = {
            "summary": _df_to_records(_ordered_summary(final_json_summary))
        }
        csv_specs.append(("figure_05_final_json_summary.csv", _ordered_summary(final_json_summary)))

    json_path = data_dir / str(fig_cfg.get("plot_data_json_name", "figure_data.json"))
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result["json_path"] = str(json_path)

    for filename, df in csv_specs:
        out_path = data_dir / filename
        df.to_csv(out_path, index=False)
        result["csv_paths"].append(str(out_path))

    return result


def generate_final_json_figures(output_dir: Path, final_json_summary: pd.DataFrame, cfg: dict) -> List[str]:
    fig_cfg = cfg.get("figures", {})
    if not fig_cfg.get("enabled", True):
        return []
    if final_json_summary.empty:
        return []

    ensure_matplotlib()
    figures_dir = output_dir / str(fig_cfg.get("directory_name", "figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = _figure_colors(cfg)
    summary = _ordered_summary(final_json_summary)
    labels = summary["split"].tolist()

    region_keys = ["cervical", "thoracic", "lumbar_sacral"]
    fracture_keys = ["healthy_vertebrae", "grade_1", "grade_2", "grade_3"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)

    region_values = {k: [int(v) for v in summary[k].tolist()] for k in region_keys}
    region_colors = {k: colors[k] for k in region_keys}
    _plot_single_stacked(axes[0], labels, region_values, region_keys, region_colors, "Included vertebrae count")
    axes[0].set_title("Final vertebra_data.json region distribution", pad=12)

    fracture_values = {k: [int(v) for v in summary[k].tolist()] for k in fracture_keys}
    fracture_colors = {
        "healthy_vertebrae": colors["healthy"],
        "grade_1": colors["grade_1"],
        "grade_2": colors["grade_2"],
        "grade_3": colors["grade_3"],
    }
    _plot_single_stacked(axes[1], labels, fracture_values, fracture_keys, fracture_colors, "Included vertebrae count")
    axes[1].set_title("Final vertebra_data.json fracture distribution", pad=12)

    fig.suptitle("Final vertebra_data.json summary used for evaluation", fontsize=13, fontweight="bold")
    return _save_figure(fig, figures_dir, "figure_05_final_json_summary", cfg)


def generate_patient_level_folds(final_json_df: pd.DataFrame, json_audit_df: pd.DataFrame, output_dir: Path, cfg: dict) -> dict:
    fold_cfg = cfg.get("fold_generation", {})
    result = {
        "patient_assignments_path": None,
        "fold_summary_path": None,
        "vertebra_records_with_folds_path": None,
        "manifest_path": None,
        "n_folds_used": 0,
        "x_holdout_patients": 0,
    }
    if not fold_cfg.get("enabled", False):
        return result
    if final_json_df.empty:
        return result

    eligible_splits = set(str(x) for x in fold_cfg.get("eligible_splits", ["Training", "Validation"]))
    base_df = final_json_df[final_json_df["split"].isin(eligible_splits)].copy()
    audit_df = json_audit_df[json_audit_df["split"].isin(eligible_splits)].copy()
    if base_df.empty:
        return result

    patient_rows = []
    for subject_id, part in base_df.groupby("subject_id", dropna=False):
        audit_part = audit_df[audit_df["subject_id"] == subject_id]
        patient_rows.append({
            "subject_id": int(subject_id),
            "original_splits": as_jsonable_list(sorted(part["split"].unique().tolist())),
            "n_scans": int(part["series_name"].nunique()),
            "total_vertebrae": int(len(part)),
            "fractured_vertebrae": int((part["grade"] > 0).sum()),
            "grade_1": int((part["grade"] == 1).sum()),
            "grade_2": int((part["grade"] == 2).sum()),
            "grade_3": int((part["grade"] == 3).sum()),
            "has_fracture": bool((part["grade"] > 0).any()),
            "max_grade": int(part["grade"].max()),
            "has_foreign_material_x_source": bool(audit_part["foreign_material_x"].any()) if not audit_part.empty else False,
            "foreign_material_x_source_count": int(audit_part["foreign_material_x"].sum()) if not audit_part.empty else 0,
        })
    patient_df = pd.DataFrame(patient_rows).sort_values(["has_fracture", "grade_3", "grade_2", "grade_1", "total_vertebrae", "subject_id"], ascending=[False, False, False, False, False, True]).reset_index(drop=True)
    if patient_df.empty:
        return result

    exclude_x = bool(fold_cfg.get("exclude_patients_with_x_from_training", True))
    x_holdout_name = str(fold_cfg.get("x_holdout_name", "x_holdout"))
    x_holdout_df = patient_df[patient_df["has_foreign_material_x_source"] == True].copy() if exclude_x else pd.DataFrame(columns=patient_df.columns)
    eligible_patient_df = patient_df[patient_df["has_foreign_material_x_source"] == False].copy() if exclude_x else patient_df.copy()

    requested_folds = max(2, int(fold_cfg.get("n_folds", 3)))
    n_folds = min(requested_folds, int(len(eligible_patient_df))) if not eligible_patient_df.empty else 0
    result["n_folds_used"] = int(n_folds)
    result["x_holdout_patients"] = int(len(x_holdout_df))
    if n_folds < 2:
        assignments = []
        if not x_holdout_df.empty:
            x_tmp = x_holdout_df.copy()
            x_tmp["fold_id"] = -1
            x_tmp["fold_name"] = x_holdout_name
            x_tmp["assignment_role"] = "holdout_only"
            assignments.append(x_tmp)
        if assignments:
            patient_assignments_df = pd.concat(assignments, ignore_index=True)
            out_dir = output_dir / "folds"
            out_dir.mkdir(parents=True, exist_ok=True)
            patient_assignments_path = out_dir / "patient_fold_assignments.csv"
            write_df(patient_assignments_df, patient_assignments_path)
            result["patient_assignments_path"] = str(patient_assignments_path)
        return result

    totals = {
        "patients": float(len(eligible_patient_df)),
        "total_vertebrae": float(eligible_patient_df["total_vertebrae"].sum()),
        "fractured_patients": float(eligible_patient_df["has_fracture"].sum()),
        "grade_1": float(eligible_patient_df["grade_1"].sum()),
        "grade_2": float(eligible_patient_df["grade_2"].sum()),
        "grade_3": float(eligible_patient_df["grade_3"].sum()),
    }
    targets = {k: v / float(n_folds) for k, v in totals.items()}
    weights = {
        "patients": 4.0,
        "total_vertebrae": 1.0,
        "fractured_patients": 3.0,
        "grade_1": 2.5,
        "grade_2": 3.5,
        "grade_3": 4.5,
    }
    fold_stats = [{k: 0.0 for k in totals.keys()} for _ in range(n_folds)]
    assignments = {}

    for _, row in eligible_patient_df.iterrows():
        patient_add = {
            "patients": 1.0,
            "total_vertebrae": float(row["total_vertebrae"]),
            "fractured_patients": 1.0 if bool(row["has_fracture"]) else 0.0,
            "grade_1": float(row["grade_1"]),
            "grade_2": float(row["grade_2"]),
            "grade_3": float(row["grade_3"]),
        }
        best_fold = None
        best_score = None
        for fold_id in range(n_folds):
            score = 0.0
            for key in totals.keys():
                after = fold_stats[fold_id][key] + patient_add[key]
                target = targets[key]
                scale = max(target, 1.0)
                score += weights[key] * ((after - target) / scale) ** 2
            score += 0.05 * fold_id
            if best_score is None or score < best_score:
                best_score = score
                best_fold = fold_id
        assignments[int(row["subject_id"])] = int(best_fold)
        for key in totals.keys():
            fold_stats[best_fold][key] += patient_add[key]

    assign_rows = []
    for _, row in eligible_patient_df.iterrows():
        fold_id = assignments[int(row["subject_id"])]
        item = row.to_dict()
        item["fold_id"] = int(fold_id)
        item["fold_name"] = f"fold_{fold_id + 1}"
        item["assignment_role"] = "cross_validation"
        assign_rows.append(item)
    if not x_holdout_df.empty:
        for _, row in x_holdout_df.iterrows():
            item = row.to_dict()
            item["fold_id"] = -1
            item["fold_name"] = x_holdout_name
            item["assignment_role"] = "holdout_only"
            assign_rows.append(item)

    patient_assignments_df = pd.DataFrame(assign_rows).sort_values(["fold_id", "subject_id"]).reset_index(drop=True)

    fold_summary_rows = []
    eligible_records = base_df.merge(
        patient_assignments_df[["subject_id", "fold_id", "fold_name", "assignment_role"]],
        on="subject_id",
        how="left"
    )
    for fold_name, part in patient_assignments_df.groupby("fold_name", dropna=False):
        sub_ids = sorted(part["subject_id"].tolist())
        recs = eligible_records[eligible_records["subject_id"].isin(sub_ids)].copy()
        fold_summary_rows.append({
            "fold_name": fold_name,
            "assignment_role": part["assignment_role"].iloc[0],
            "total_patients": int(len(part)),
            "total_scans": int(recs["series_name"].nunique()) if not recs.empty else 0,
            "total_vertebrae": int(len(recs)),
            "fractured_vertebrae": int((recs["grade"] > 0).sum()) if not recs.empty else 0,
            "grade_1": int((recs["grade"] == 1).sum()) if not recs.empty else 0,
            "grade_2": int((recs["grade"] == 2).sum()) if not recs.empty else 0,
            "grade_3": int((recs["grade"] == 3).sum()) if not recs.empty else 0,
            "foreign_material_x_source_patients": int((part["has_foreign_material_x_source"] == True).sum()),
        })
    fold_summary_df = pd.DataFrame(fold_summary_rows).sort_values(["assignment_role", "fold_name"]).reset_index(drop=True)

    out_dir = output_dir / "folds"
    out_dir.mkdir(parents=True, exist_ok=True)
    patient_assignments_path = out_dir / "patient_fold_assignments.csv"
    fold_summary_path = out_dir / "summary_patient_level_folds.csv"
    vertebra_records_with_folds_path = out_dir / "vertebra_data_json_records_with_folds.csv"
    manifest_path = out_dir / "fold_manifest.json"

    write_df(patient_assignments_df, patient_assignments_path)
    write_df(fold_summary_df, fold_summary_path)
    write_df(eligible_records.sort_values(["fold_id", "subject_id", "series_name", "vertebra_id"]).reset_index(drop=True), vertebra_records_with_folds_path)

    manifest = {
        "n_folds_used": int(n_folds),
        "eligible_splits": sorted(list(eligible_splits)),
        "exclude_patients_with_x_from_training": exclude_x,
        "x_holdout_name": x_holdout_name,
        "folds": {},
    }
    for fold_id in range(n_folds):
        fold_name = f"fold_{fold_id + 1}"
        eval_patients = sorted(patient_assignments_df[(patient_assignments_df["fold_id"] == fold_id)]["subject_id"].astype(int).tolist())
        train_patients = sorted(patient_assignments_df[(patient_assignments_df["fold_id"] >= 0) & (patient_assignments_df["fold_id"] != fold_id)]["subject_id"].astype(int).tolist())
        manifest["folds"][fold_name] = {
            "eval_patients": eval_patients,
            "train_patients": train_patients,
        }
    if not x_holdout_df.empty:
        manifest["x_holdout_patients"] = sorted(x_holdout_df["subject_id"].astype(int).tolist())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result.update({
        "patient_assignments_path": str(patient_assignments_path),
        "fold_summary_path": str(fold_summary_path),
        "vertebra_records_with_folds_path": str(vertebra_records_with_folds_path),
        "manifest_path": str(manifest_path),
    })
    return result


def generate_figures(output_dir: Path,
                     original_scan_summary: pd.DataFrame,
                     filtered_scan_summary: pd.DataFrame,
                     original_patient_summary: pd.DataFrame,
                     filtered_patient_summary: pd.DataFrame,
                     cfg: dict) -> List[str]:
    fig_cfg = cfg.get("figures", {})
    if not fig_cfg.get("enabled", True):
        return []
    ensure_matplotlib()

    if str(fig_cfg.get("style", "paper")).strip().lower() == "paper":
        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })

    figures_dir = output_dir / str(fig_cfg.get("directory_name", "figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = []
    figure_paths.extend(_plot_retention_counts(original_scan_summary, filtered_scan_summary, original_patient_summary, filtered_patient_summary, figures_dir, cfg))
    figure_paths.extend(_plot_region_distribution(original_scan_summary, filtered_scan_summary, "scan", figures_dir, cfg))
    figure_paths.extend(_plot_fracture_distribution(original_scan_summary, filtered_scan_summary, "scan", figures_dir, cfg))
    figure_paths.extend(_plot_patient_max_grade(original_patient_summary, filtered_patient_summary, figures_dir, cfg))

    return figure_paths

def main() -> None:
    parser = argparse.ArgumentParser(description="Robust VerSe dataset analyzer and filtered dataset builder")
    parser.add_argument("--config", type=str, help="Path to JSON config file")
    parser.add_argument("--write_default_config", type=str, help="Write a default JSON config and exit")
    parser.add_argument("--input_dir", type=str, help="Override input_dir from config")
    parser.add_argument("--csv_metadata", type=str, help="Override csv_metadata from config")
    parser.add_argument("--output_dir", type=str, help="Override output_dir from config")
    parser.add_argument("--filtered_output_dir", type=str, help="Override filtered_output_dir from config")
    parser.add_argument("--copy_filtered_dataset", action="store_true", help="Override config and build filtered dataset")
    args = parser.parse_args()

    if args.write_default_config:
        out = Path(args.write_default_config)
        out.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
        print(f"Default config written to: {out}")
        return

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        user_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        deep_update(cfg, user_cfg)

    if args.input_dir:
        cfg["paths"]["input_dir"] = args.input_dir
    if args.csv_metadata:
        cfg["paths"]["csv_metadata"] = args.csv_metadata
    if args.output_dir:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.filtered_output_dir:
        cfg["paths"]["filtered_output_dir"] = args.filtered_output_dir
    if args.copy_filtered_dataset:
        cfg["paths"]["copy_filtered_dataset"] = True

    input_dir = Path(cfg["paths"]["input_dir"])
    metadata_path = Path(cfg["paths"]["csv_metadata"])
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {input_dir}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"csv_metadata not found: {metadata_path}")

    print(f"Loading metadata: {metadata_path}")
    metadata_index = load_metadata(metadata_path)
    print(f"Metadata rows: {len(metadata_index.df)} | unique subjects: {metadata_index.df['subject_ID'].nunique()}")

    layout, discovered = discover_series(input_dir, cfg)
    print(f"Detected input layout: {layout}")
    print(f"Discovered series: {len(discovered)}")

    scan_rows: List[dict] = []
    qc_rows: List[dict] = []
    mapping_rows: List[dict] = []

    remove_ids_cfg = set(int(v) for v in cfg["filtering"]["remove_vertebra_ids_from_mask"])

    for series in tqdm(discovered, desc="Analyzing series", unit="series"):
        meta_row = metadata_row_for_series(series, metadata_index)
        if meta_row is None:
            qc_rows.append({
                "series_name_on_disk": series.series_name_on_disk,
                "ct_path": str(series.ct_path),
                "mask_path": str(series.mask_path),
                "issue": "metadata_match_not_found"
            })
            continue

        subject_id = int(meta_row["subject_ID"])
        verse_id = int(meta_row["verse_ID"])
        split = normalize_split(meta_row["dataset"])
        series_name = str(meta_row["series_name"])
        series_index = int(meta_row["series_index"])
        series_total_for_subject = int(meta_row["series_total_for_subject"])

        ensure_nibabel()
        mask_img = nib.load(str(series.mask_path))
        raw_ids = sorted(int(x) for x in np.unique(np.asanyarray(mask_img.dataobj)).tolist() if int(x) > 0)
        unknown_ids = sorted([v for v in raw_ids if v not in VALID_VERTEBRA_SET])
        original_ids = sorted([v for v in raw_ids if v in VALID_VERTEBRA_SET])

        grades = {v_id: grade_for_vertebra(meta_row, v_id) for v_id in original_ids}
        shapes = {v_id: shape_for_vertebra(meta_row, v_id) for v_id in original_ids}
        foreign_material_x = {v_id: foreign_material_x_for_vertebra(meta_row, v_id) for v_id in original_ids}
        original_summary = summarize_ids(original_ids, grades, foreign_material_x, shapes)

        filtered_ids = [v for v in original_ids if v not in remove_ids_cfg] if cfg["filtering"]["enabled"] else list(original_ids)
        filtered_summary = summarize_ids(filtered_ids, grades, foreign_material_x, shapes)
        kept_after_filter, exclusion_reasons = evaluate_filter(original_ids, filtered_ids, cfg)

        expected_n_vert = safe_int(meta_row.get("N_vertebrae", np.nan), 0)
        expected_n_fx = safe_int(meta_row.get("N_Fx", np.nan), 0)
        actual_n_vert = len(original_ids)
        actual_n_fx = int(original_summary["fracture_count"])

        mapping_rows.append({
            "series_name": series_name,
            "series_name_on_disk": series.series_name_on_disk,
            "subject_id": subject_id,
            "verse_id": verse_id,
            "split": split,
            "series_index": series_index,
            "series_total_for_subject": series_total_for_subject,
            "ct_path": str(series.ct_path),
            "mask_path": str(series.mask_path),
            "input_layout": series.input_layout,
        })

        if actual_n_vert != expected_n_vert or actual_n_fx != expected_n_fx or unknown_ids:
            qc_rows.append({
                "series_name": series_name,
                "subject_id": subject_id,
                "verse_id": verse_id,
                "split": split,
                "expected_n_vertebrae": expected_n_vert,
                "actual_n_vertebrae": actual_n_vert,
                "expected_n_fractures": expected_n_fx,
                "actual_n_fractures": actual_n_fx,
                "unknown_ids": as_jsonable_list(unknown_ids),
                "issue": "count_mismatch_or_unknown_ids"
            })

        original_vertebrae = []
        for item in original_summary["vertebrae"]:
            enriched = dict(item)
            enriched["series_name"] = series_name
            enriched["subject_id"] = subject_id
            enriched["verse_id"] = verse_id
            original_vertebrae.append(enriched)

        filtered_vertebrae = []
        for item in filtered_summary["vertebrae"]:
            enriched = dict(item)
            enriched["series_name"] = series_name
            enriched["subject_id"] = subject_id
            enriched["verse_id"] = verse_id
            filtered_vertebrae.append(enriched)

        sidecars = collect_sidecars(series, cfg["io"])
        row = {
            "split": split,
            "split_raw": str(_meta_cell(meta_row, "dataset")),
            "subject_id": subject_id,
            "verse_id": verse_id,
            "series_name": series_name,
            "series_name_on_disk": series.series_name_on_disk,
            "series_index": series_index,
            "series_total_for_subject": series_total_for_subject,
            "is_split_case": bool(series_total_for_subject > 1),
            "input_layout": series.input_layout,
            "dataset_root_name": series.ct_path.parents[2].name if series.input_layout == 'raw' else '',
            "source_subject_dir_name": series.source_subject_dir_name,
            "ct_path": str(series.ct_path),
            "mask_path": str(series.mask_path),
            "scanner": safe_int(_meta_cell(meta_row, "scanner"), 0),
            "Res": safe_int(_meta_cell(meta_row, "Res"), 0),
            "BMD": safe_float(_meta_cell(meta_row, "BMD"), 0.0),
            "DXA T-value": safe_float(_meta_cell(meta_row, "DXA T-value"), 0.0),
            "N_vertebrae": safe_int(_meta_cell(meta_row, "N_vertebrae"), 0),
            "foreign_material": safe_int(_meta_cell(meta_row, "foreign_material"), 0),
            "N_Fx": safe_int(_meta_cell(meta_row, "N_Fx"), 0),
            "age": safe_float(_meta_cell(meta_row, "age"), 0.0),
            "sidecar_paths": as_jsonable_list([str(p) for p in sidecars]),
            "unknown_ids": as_jsonable_list(unknown_ids),
            "original_total_bones": len(original_summary["ids"]),
            "original_cervical_count": original_summary["anatomy_counts"]["cervical"],
            "original_thoracic_count": original_summary["anatomy_counts"]["thoracic"],
            "original_lumbar_count": original_summary["anatomy_counts"]["lumbar_sacral"],
            "original_healthy_vertebrae": original_summary["healthy_count"],
            "original_fractured_vertebrae": original_summary["fracture_count"],
            "original_grade_0_count": original_summary["grade_counts"][0],
            "original_grade_1_count": original_summary["grade_counts"][1],
            "original_grade_2_count": original_summary["grade_counts"][2],
            "original_grade_3_count": original_summary["grade_counts"][3],
            "original_has_fracture": original_summary["has_fracture"],
            "original_max_grade": original_summary["max_grade"],
            "original_vertebra_ids": as_jsonable_list(original_summary["ids"]),
            "original_vertebra_labels": as_jsonable_list(original_summary["labels"]),
            "original_vertebrae": as_jsonable_list(original_vertebrae),
            "removed_vertebra_ids": as_jsonable_list(sorted(list(remove_ids_cfg))) if cfg["filtering"]["enabled"] else as_jsonable_list([]),
            "filtered_total_bones": len(filtered_summary["ids"]),
            "filtered_cervical_count": filtered_summary["anatomy_counts"]["cervical"],
            "filtered_thoracic_count": filtered_summary["anatomy_counts"]["thoracic"],
            "filtered_lumbar_count": filtered_summary["anatomy_counts"]["lumbar_sacral"],
            "filtered_healthy_vertebrae": filtered_summary["healthy_count"],
            "filtered_fractured_vertebrae": filtered_summary["fracture_count"],
            "filtered_grade_0_count": filtered_summary["grade_counts"][0],
            "filtered_grade_1_count": filtered_summary["grade_counts"][1],
            "filtered_grade_2_count": filtered_summary["grade_counts"][2],
            "filtered_grade_3_count": filtered_summary["grade_counts"][3],
            "filtered_has_fracture": filtered_summary["has_fracture"],
            "filtered_max_grade": filtered_summary["max_grade"],
            "filtered_vertebra_ids": as_jsonable_list(filtered_summary["ids"]),
            "filtered_vertebra_labels": as_jsonable_list(filtered_summary["labels"]),
            "filtered_vertebrae": as_jsonable_list(filtered_vertebrae),
            "kept_after_filter": kept_after_filter,
            "exclusion_reasons": as_jsonable_list(exclusion_reasons),
            "metadata_expected_n_vertebrae": expected_n_vert,
            "metadata_expected_n_fractures": expected_n_fx,
        }
        scan_rows.append(row)

    scan_df = pd.DataFrame(scan_rows).sort_values(["split", "subject_id", "series_index", "verse_id"]).reset_index(drop=True)
    patient_df = build_patient_df(scan_df)

    original_scan_summary = summarize_scan_df(scan_df, prefix="original")
    kept_scan_df = scan_df[scan_df["kept_after_filter"] == True].copy()
    filtered_scan_summary = summarize_scan_df(kept_scan_df, prefix="filtered")

    original_patient_summary = summarize_patient_df(patient_df, prefix="original")
    kept_patient_df = patient_df[patient_df["kept_after_filter"] == True].copy()
    filtered_patient_summary = summarize_patient_df(kept_patient_df, prefix="filtered")

    split_scan_df = scan_df[scan_df["is_split_case"] == True].copy()
    split_patient_df = patient_df[patient_df["is_split_case"] == True].copy()
    split_original_scan_summary = summarize_scan_df(split_scan_df, prefix="original")
    split_filtered_scan_summary = summarize_scan_df(split_scan_df[split_scan_df["kept_after_filter"] == True], prefix="filtered")
    split_original_patient_summary = summarize_patient_df(split_patient_df, prefix="original")
    split_filtered_patient_summary = summarize_patient_df(split_patient_df[split_patient_df["kept_after_filter"] == True], prefix="filtered")

    if cfg["reporting"].get("write_scan_level_records", True):
        write_df(scan_df, output_dir / "scan_level_records.csv")
    if cfg["reporting"].get("write_patient_level_records", True):
        write_df(patient_df, output_dir / "patient_level_records.csv")
    if cfg["reporting"].get("write_qc_report", True):
        write_df(pd.DataFrame(qc_rows), output_dir / "qc_series_vs_metadata.csv")
    if cfg["reporting"].get("write_mapping_report", True):
        write_df(pd.DataFrame(mapping_rows), output_dir / "series_mapping_report.csv")

    write_df(original_scan_summary, output_dir / "summary_scan_level_original.csv")
    write_df(filtered_scan_summary, output_dir / "summary_scan_level_kept_after_filter.csv")
    write_df(original_patient_summary, output_dir / "summary_patient_level_original.csv")
    write_df(filtered_patient_summary, output_dir / "summary_patient_level_kept_after_filter.csv")

    if cfg["reporting"].get("write_split_case_reports", True):
        write_df(split_scan_df, output_dir / "split_case_scan_level_records.csv")
        write_df(split_patient_df, output_dir / "split_case_patient_level_records.csv")
        write_df(split_original_scan_summary, output_dir / "summary_split_case_scan_level_original.csv")
        write_df(split_filtered_scan_summary, output_dir / "summary_split_case_scan_level_kept_after_filter.csv")
        write_df(split_original_patient_summary, output_dir / "summary_split_case_patient_level_original.csv")
        write_df(split_filtered_patient_summary, output_dir / "summary_split_case_patient_level_kept_after_filter.csv")

    figure_paths = generate_figures(
        output_dir=output_dir,
        original_scan_summary=original_scan_summary,
        filtered_scan_summary=filtered_scan_summary,
        original_patient_summary=original_patient_summary,
        filtered_patient_summary=filtered_patient_summary,
        cfg=cfg,
    )

    vertebra_json_outputs = build_vertebra_data_outputs(scan_df, cfg, output_dir)
    vertebra_json_path = vertebra_json_outputs["json_path"]
    full_dataset_outputs = build_full_dataset_vID_outputs(scan_df, cfg, output_dir)

    if not vertebra_json_outputs["audit_df"].empty:
        write_df(vertebra_json_outputs["audit_df"], output_dir / "vertebra_data_json_audit.csv")
    if not vertebra_json_outputs["included_df"].empty:
        write_df(vertebra_json_outputs["included_df"], output_dir / "vertebra_data_json_records.csv")
    if not vertebra_json_outputs["summary_df"].empty:
        write_df(vertebra_json_outputs["summary_df"], output_dir / "summary_vertebra_data_json_records.csv")
    if not vertebra_json_outputs["audit_summary_df"].empty:
        write_df(vertebra_json_outputs["audit_summary_df"], output_dir / "summary_vertebra_data_json_audit.csv")
    if not vertebra_json_outputs["patient_records_df"].empty:
        write_df(vertebra_json_outputs["patient_records_df"], output_dir / "vertebra_data_json_patient_level_records.csv")
    if not vertebra_json_outputs["patient_summary_df"].empty:
        write_df(vertebra_json_outputs["patient_summary_df"], output_dir / "summary_vertebra_data_json_patient_level.csv")

    figure_paths.extend(generate_final_json_figures(output_dir, vertebra_json_outputs["summary_df"], cfg))
    figure_data_exports = export_figure_data(
        output_dir,
        cfg,
        original_scan_summary,
        filtered_scan_summary,
        original_patient_summary,
        filtered_patient_summary,
        vertebra_json_outputs["summary_df"],
    )
    fold_outputs = generate_patient_level_folds(vertebra_json_outputs["included_df"], vertebra_json_outputs["audit_df"], output_dir, cfg)

    summary_text = {
        "input_layout": layout,
        "metadata_rows": int(len(metadata_index.df)),
        "metadata_unique_subjects": int(metadata_index.df["subject_ID"].nunique()),
        "discovered_series": int(len(discovered)),
        "matched_series": int(len(scan_df)),
        "matched_unique_subjects": int(scan_df["subject_id"].nunique()) if not scan_df.empty else 0,
        "kept_series_after_filter": int(kept_scan_df.shape[0]),
        "kept_patients_after_filter": int(kept_patient_df.shape[0]),
        "vertebra_data_json": str(vertebra_json_path) if vertebra_json_path else None,
        "verse_full_dataset_vID_json": str(full_dataset_outputs["full_json_path"]) if full_dataset_outputs.get("full_json_path") else None,
        "master_vertebra_full_dataset_vID_json": str(full_dataset_outputs["master_json_path"]) if full_dataset_outputs.get("master_json_path") else None,
        "vertebra_data_json_candidate_vertebrae": int(vertebra_json_outputs["info"]["candidate_vertebrae"]),
        "vertebra_data_json_included_vertebrae": int(vertebra_json_outputs["info"]["included_vertebrae"]),
        "vertebra_data_json_candidate_foreign_material_x": int(vertebra_json_outputs["info"]["candidate_foreign_material_x"]),
        "vertebra_data_json_included_foreign_material_x": int(vertebra_json_outputs["info"]["included_foreign_material_x"]),
        "vertebra_data_json_removed_foreign_material_x": int(vertebra_json_outputs["info"]["removed_foreign_material_x"]),
        "vertebra_data_json_removed_training_samples_with_foreign_material_x_vertebrae": int(vertebra_json_outputs["info"]["removed_training_samples_with_foreign_material_x_vertebrae"]),
        "vertebra_data_json_removed_training_samples_with_foreign_material_x_scans": int(vertebra_json_outputs["info"]["removed_training_samples_with_foreign_material_x_scans"]),
        "fold_generation": fold_outputs,
        "figure_files": figure_paths,
        "figure_data_json": figure_data_exports.get("json_path"),
        "figure_data_csv_files": figure_data_exports.get("csv_paths", []),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary_text, indent=2), encoding="utf-8")
    (output_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print_summary_block("SCAN-LEVEL TRUTH FROM ALL MATCHED SERIES", original_scan_summary, "scans")
    print_summary_block("PATIENT-LEVEL TRUTH FROM ALL MATCHED SUBJECTS", original_patient_summary, "patients")
    if cfg["filtering"]["enabled"]:
        print_summary_block("SCAN-LEVEL TRUTH AFTER FILTER", filtered_scan_summary, "scans")
        print_summary_block("PATIENT-LEVEL TRUTH AFTER FILTER", filtered_patient_summary, "patients")
    if not vertebra_json_outputs["summary_df"].empty:
        print("\n" + "=" * 72)
        print("FINAL VERTEBRA_DATA.JSON CONTENT SUMMARY")
        print("=" * 72)
        for _, row in vertebra_json_outputs["summary_df"].iterrows():
            print(
                f"[{row['split']}] json vertebrae: {int(row['total_json_vertebrae'])} | "
                f"patients: {int(row['total_patients'])} | fractures: {int(row['fractured_vertebrae'])} | "
                f"grade1/2/3: {int(row['grade_1'])}/{int(row['grade_2'])}/{int(row['grade_3'])} | "
                f"x: {int(row['foreign_material_x'])}"
            )

    print(f"\nReports written to: {output_dir}")
    if vertebra_json_path is not None:
        print(f"vertebra_data.json written to: {vertebra_json_path}")
    if full_dataset_outputs.get("full_json_path") is not None:
        print(f"verse_full_dataset_vID.json written to: {full_dataset_outputs['full_json_path']}")
    if full_dataset_outputs.get("master_json_path") is not None:
        print(f"master_vertebra_full_dataset_vID.json written to: {full_dataset_outputs['master_json_path']}")

    if cfg["paths"].get("copy_filtered_dataset", False) and cfg["paths"].get("filtered_output_dir", ""):
        print(f"Building filtered dataset copy: {cfg['paths']['filtered_output_dir']}")
        for _, row in tqdm(scan_df.iterrows(), total=len(scan_df), desc="Copying kept series", unit="series"):
            copy_filtered_series(row.to_dict(), cfg)
        print(f"Filtered dataset copy written to: {cfg['paths']['filtered_output_dir']}")


if __name__ == "__main__":
    main()
