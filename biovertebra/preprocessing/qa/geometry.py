# coding: utf-8

"""
QA - Spatial Geometry & Centroid Checks
--------------------------------------
Merged from:
- myutils/validate_centroids_in_bound.py
- myutils/compare_centroidJsons_twoDatasets.py
- myutils/verify/Extra/verify_alignment_after_local_json.py
Performs geometric checks (out-of-bounds, centroids drift, alignment plotting).
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib

# local

import logging
logger = logging.getLogger(__name__)

# Lazy import matplotlib to avoid loading it when importing geometry
plt = None


def get_plt():
    global plt
    if plt is None:
        import matplotlib.pyplot as plt_module
        plt = plt_module
    return plt


@dataclass
class LabelDiff:
    case_id: str
    label: int
    x1: float
    y1: float
    z1: float
    x2: float
    y2: float
    z2: float
    dx: float
    dy: float
    dz: float
    abs_max: float
    l1: float
    l2: float
    exact_match: bool


@dataclass
class CaseSummary:
    case_id: str
    json1: str
    json2: str
    labels_1: int
    labels_2: int
    common_labels: int
    missing_in_2: int
    missing_in_1: int
    mismatched_common: int
    max_abs_diff: float
    mean_l2_diff_common: float


# =====================================================================
# Core Geometry Verification Functions
# =====================================================================

def verify_centroids_in_bounds(data_dir: str, patient_id: str, log_handle=None) -> bool:
    patient_path = os.path.join(data_dir, patient_id)
    ct_path = os.path.join(patient_path, f"{patient_id}.nii.gz")
    seg_path = os.path.join(patient_path, f"{patient_id}_seg.nii.gz")

    if not os.path.exists(seg_path):
        seg_path = os.path.join(patient_path, f"{patient_id}_msk.nii.gz")

    json_path = os.path.join(patient_path, f"{patient_id}.json")

    def log(msg):
        logger.info(msg)
        if log_handle:
            log_handle.write(msg + "\n")

    if not os.path.exists(ct_path) or not os.path.exists(seg_path) or not os.path.exists(json_path):
        log(f"[FAIL] {patient_id}: Missing files.")
        return False

    try:
        ct = nib.load(ct_path)
        seg = nib.load(seg_path)

        if ct.shape != seg.shape:
            log(f"[FAIL] {patient_id}: Shape mismatch CT{ct.shape} != Seg{seg.shape}")
            return False

        with open(json_path, 'r') as f:
            items = json.load(f)

        seg_data = np.asanyarray(seg.dataobj).astype(np.int32)
        unique_labels = np.unique(seg_data)
        dim0, dim1, dim2 = seg.shape

        for item in items:
            c0, c1, c2 = int(round(item["X"])), int(round(item["Y"])), int(round(item["Z"]))
            label_id = item.get("label")

            if not (0 <= c0 < dim0 and 0 <= c1 < dim1 and 0 <= c2 < dim2):
                log(f"[FAIL] {patient_id}: Centroid OOB. Label {label_id} at {(c0, c1, c2)} vs Shape {seg.shape}")
                return False

            if label_id is not None and label_id not in unique_labels:
                log(f"[FAIL] {patient_id}: JSON lists Label {label_id}, but mask is missing it.")
                return False

        log(f"[OK]   {patient_id}")
        return True

    except Exception as e:
        log(f"[ERR]  {patient_id}: Script crashed - {e}")
        return False


def _safe_float(x) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        return float(x.strip())
    raise ValueError(f"Cannot convert to float: {type(x)}")


def load_case_json(json_path: Path) -> Dict[int, Tuple[float, float, float]]:
    raw = json.loads(json_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{json_path} is not a list (got {type(raw)})")

    out: Dict[int, Tuple[float, float, float]] = {}
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{json_path} item {i} is not a dict (got {type(item)})")
        if "label" not in item or "X" not in item or "Y" not in item or "Z" not in item:
            raise ValueError(f"{json_path} item {i} missing keys. Need label,X,Y,Z")

        lab = int(item["label"])
        x = _safe_float(item["X"])
        y = _safe_float(item["Y"])
        z = _safe_float(item["Z"])

        if lab in out:
            raise ValueError(f"{json_path} has duplicate label {lab}")
        out[lab] = (x, y, z)

    return out


def index_jsons(root: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in root.rglob("*.json"):
        case_id = p.stem
        if case_id not in mapping:
            mapping[case_id] = p
    return mapping


def compare_dataset_centroids(
        root1: Path,
        root2: Path,
        tol: float,
) -> Tuple[List[CaseSummary], List[LabelDiff], List[str]]:
    idx1 = index_jsons(root1)
    idx2 = index_jsons(root2)

    all_cases = sorted(set(idx1.keys()) | set(idx2.keys()))

    case_summaries: List[CaseSummary] = []
    label_diffs: List[LabelDiff] = []
    notes: List[str] = []

    for case_id in all_cases:
        p1 = idx1.get(case_id)
        p2 = idx2.get(case_id)

        if p1 is None:
            notes.append(f"Missing in root1: {case_id}")
            continue
        if p2 is None:
            notes.append(f"Missing in root2: {case_id}")
            continue

        d1 = load_case_json(p1)
        d2 = load_case_json(p2)

        labels1 = set(d1.keys())
        labels2 = set(d2.keys())
        common = sorted(labels1 & labels2)
        miss_in_2 = sorted(labels1 - labels2)
        miss_in_1 = sorted(labels2 - labels1)

        mismatched = 0
        max_abs = 0.0
        sum_l2 = 0.0
        n_common = len(common)

        for lab in common:
            x1, y1, z1 = d1[lab]
            x2, y2, z2 = d2[lab]

            dx = x2 - x1
            dy = y2 - y1
            dz = z2 - z1

            abs_max = max(abs(dx), abs(dy), abs(dz))
            l1 = abs(dx) + abs(dy) + abs(dz)
            l2 = (dx * dx + dy * dy + dz * dz) ** 0.5

            exact_match = abs_max <= tol

            if not exact_match:
                mismatched += 1

            if abs_max > max_abs:
                max_abs = abs_max
            sum_l2 += l2

            label_diffs.append(
                LabelDiff(
                    case_id=case_id,
                    label=int(lab),
                    x1=x1, y1=y1, z1=z1,
                    x2=x2, y2=y2, z2=z2,
                    dx=dx, dy=dy, dz=dz,
                    abs_max=abs_max,
                    l1=l1,
                    l2=l2,
                    exact_match=exact_match,
                )
            )

        mean_l2 = (sum_l2 / n_common) if n_common > 0 else 0.0

        case_summaries.append(
            CaseSummary(
                case_id=case_id,
                json1=str(p1),
                json2=str(p2),
                labels_1=len(labels1),
                labels_2=len(labels2),
                common_labels=n_common,
                missing_in_2=len(miss_in_2),
                missing_in_1=len(miss_in_1),
                mismatched_common=mismatched,
                max_abs_diff=max_abs,
                mean_l2_diff_common=mean_l2,
            )
        )

    return case_summaries, label_diffs, notes


def verify_spatial_alignment(data_dir: str, patient_id: str, output_folder: str) -> bool:
    patient_path = os.path.join(data_dir, patient_id)
    ct_path = os.path.join(patient_path, f"{patient_id}.nii.gz")
    json_path = os.path.join(patient_path, f"{patient_id}.json")

    if not os.path.exists(ct_path) or not os.path.exists(json_path):
        return False

    try:
        img = nib.load(ct_path)
        data = img.get_fdata()
        with open(json_path, 'r') as f:
            coords = json.load(f)
    except Exception as e:
        logger.error(f"Error loading {patient_id}: {e}")
        return False

    if not coords:
        logger.warning(f"No coordinates found in JSON for {patient_id}")
        return False

    mid_idx = len(coords) // 2
    vert = coords[mid_idx]

    cx, cy, cz = int(vert['X']), int(vert['Y']), int(vert['Z'])
    label_id = vert['label']

    slice_idx = max(0, min(data.shape[0] - 1, cx))
    slice_data = data[slice_idx, :, :]

    plot = get_plt()
    plot.figure(figsize=(6, 6))
    plot.imshow(slice_data, cmap='gray', origin='lower')
    plot.scatter(cz, cy, c='red', s=100, marker='x', linewidth=2, label='JSON Center')
    plot.title(f"{patient_id} - Vert {label_id} (Slice Axis 0 = {slice_idx})\nRed X must be on the spine body")
    plot.legend(loc='upper right')
    plot.axis('off')

    out_name = os.path.join(output_folder, f"verify_{patient_id}.png")
    plot.savefig(out_name)
    plot.close()
    return True


# =====================================================================
# CLI Entrypoint Router
# =====================================================================

def main() -> None:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(description="QA geometry validation subcommands.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned details and exit.")
    parser.add_argument("--report-only", "--report", action="store_true", help="Log summary reports to console only.")

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # validate-bounds subcommand
    bounds_parser = subparsers.add_parser("validate-bounds", help="Check that JSON centroids fall within NIfTI dimensions.")
    bounds_parser.add_argument("--data_dir", required=True, help="Data directory containing patient subfolders.")
    bounds_parser.add_argument("--log_file", default=None, help="Optional log file path")

    # compare subcommand
    compare_parser = subparsers.add_parser("compare", help="Compare coordinate centroids in two BIDS derivatives folders.")
    compare_parser.add_argument("--root1", required=True, type=Path, help="First dataset directory")
    compare_parser.add_argument("--root2", required=True, type=Path, help="Second dataset directory")
    compare_parser.add_argument("--tol", type=float, default=0.0, help="Absolute tolerance for coordinates comparison")
    compare_parser.add_argument("--out-csv", type=Path, help="Output csv report path")

    # verify-alignment subcommand
    align_parser = subparsers.add_parser("verify-alignment", help="Generate axial slice plots mapping JSON centroids to raw CT scans.")
    align_parser.add_argument("--data_dir", required=True, help="Data directory containing patient subfolders.")
    align_parser.add_argument("--output_dir", required=True, help="Output directory for alignment PNG plots.")
    align_parser.add_argument("--limit", type=int, default=3, help="Max plots to generate.")

    args = parser.parse_args()

    if args.cmd == "validate-bounds":
        if args.report_only:
            patients = sorted([p for p in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, p))])
            print("\n============================================================")
            print("             CENTROIDS BOUNDS AUDIT REPORT")
            print("============================================================")
            print(f"Data Directory  : {args.data_dir}")
            print(f"Patients Found  : {len(patients)}")
            print("============================================================\n")
            return

        if args.dry_run:
            patients = sorted([p for p in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, p))])
            print("\n============================================================")
            print("             CENTROIDS BOUNDS DRY RUN")
            print("============================================================")
            print(f"Would check centroids bounds for {len(patients)} patients.")
            print("============================================================\n")
            return

        f = None
        if args.log_file:
            os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
            f = open(args.log_file, 'w')
            f.write(f"--- Data Integrity Report: {datetime.now()} ---\n")

        patients = sorted([p for p in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, p))])
        issues = 0
        for p in patients:
            success = verify_centroids_in_bounds(args.data_dir, p, log_handle=f)
            if not success:
                issues += 1

        summary = f"\nSummary: {issues} issues found."
        logger.info(summary)
        if f:
            f.write(summary + "\n")
            f.close()
        if issues > 0:
            sys.exit(1)

    elif args.cmd == "compare":
        if args.report_only:
            summaries, diffs, notes = compare_dataset_centroids(args.root1, args.root2, args.tol)
            print("\n============================================================")
            print("             DATASETS CENTROIDS DRIFT REPORT")
            print("============================================================")
            print(f"Root 1          : {args.root1}")
            print(f"Root 2          : {args.root2}")
            print(f"Common Cases    : {len(summaries)}")
            print(f"Notes           : {len(notes)}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("             DATASETS CENTROIDS DRIFT DRY RUN")
            print("============================================================")
            print(f"Would compare {args.root1} vs {args.root2} (tolerance: {args.tol})")
            print("============================================================\n")
            return

        summaries, diffs, notes = compare_dataset_centroids(args.root1, args.root2, args.tol)
        if args.out_csv:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["case_id", "label", "x1", "y1", "z1", "x2", "y2", "z2", "dx", "dy", "dz", "abs_max_diff", "l2_diff", "exact_match"])
                for d in diffs:
                    writer.writerow([d.case_id, d.label, d.x1, d.y1, d.z1, d.x2, d.y2, d.z2, d.dx, d.dy, d.dz, d.abs_max, d.l2, d.exact_match])
            logger.info(f"Centroids comparison report saved to {args.out_csv}")
        for note in notes:
            logger.warning(note)

    elif args.cmd == "verify-alignment":
        patients = sorted([p for p in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, p))])

        if args.report_only:
            print("\n============================================================")
            print("             ALIGNMENT PLOTTING AUDIT REPORT")
            print("============================================================")
            print(f"Data Directory  : {args.data_dir}")
            print(f"Target Output   : {args.output_dir}")
            print(f"Limit Config    : {args.limit}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("             ALIGNMENT PLOTTING DRY RUN")
            print("============================================================")
            print(f"Would generate alignment plots for {min(len(patients), args.limit) if args.limit > 0 else len(patients)} cases → {args.output_dir}")
            print("============================================================\n")
            return

        os.makedirs(args.output_dir, exist_ok=True)
        count = 0
        for p in patients:
            if args.limit > 0 and count >= args.limit:
                break
            success = verify_spatial_alignment(args.data_dir, p, args.output_dir)
            if success:
                count += 1
        logger.info(f"Verified and plotted {count} cases under {args.output_dir}")


if __name__ == "__main__":
    main()
