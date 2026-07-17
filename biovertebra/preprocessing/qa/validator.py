# coding: utf-8

"""
QA - Slice Connectivity & Height Validator
------------------------------------------
Merged from:
- myutils/build_clean_split.py
- myutils/check_height_of_each_vertebra_in_dataset_labels.py
Verifies and filters split JSONs by checking slice counts and connected component heights.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import glob
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import label as cc_label

# local

import logging
logger = logging.getLogger(__name__)

MIN_PIXELS_IN_SLICE = 50
MIN_COMPONENT_SIZE = 50
MAXHEIGHT = 40


@dataclass
class InstanceStats:
    stem: str
    vert_id: int
    n_valid_slices: int
    min_height: Optional[int]
    median_height: Optional[float]
    max_height: Optional[int]
    pct_ge_thresh: Optional[float]
    max_height_mm: Optional[float]


def remove_small_connected_components(input_array: np.ndarray, min_size: int) -> np.ndarray:
    if input_array.dtype != np.uint8:
        input_array = input_array.astype(np.uint8, copy=False)

    structure = np.ones((3, 3), dtype=np.int32)
    labeled, ncomponents = cc_label(input_array, structure)

    out = input_array.copy()
    for i in range(1, ncomponents + 1):
        if np.sum(labeled == i) < min_size:
            out[labeled == i] = 0

    return out


def resolve_nifti_path(folder: str, stem: str) -> str:
    p_nii = os.path.join(folder, stem + ".nii")
    if os.path.exists(p_nii):
        return p_nii
    p_gz = os.path.join(folder, stem + ".nii.gz")
    if os.path.exists(p_gz):
        return p_gz
    raise FileNotFoundError(f"Could not find NIfTI for {stem} in {folder} (.nii or .nii.gz).")


def slice2d(img: nib.Nifti1Image, k: int) -> np.ndarray:
    return np.asanyarray(img.dataobj[:, :, k])


def find_z_range_for_label(label_img: nib.Nifti1Image, vert_id: int) -> Tuple[int, int]:
    depth = int(label_img.shape[2])
    z0 = None
    z1 = None

    for k in range(depth):
        sl = slice2d(label_img, k)
        if np.any(sl == vert_id):
            if z0 is None:
                z0 = k
            z1 = k

    if z0 is None or z1 is None:
        # Fallback to label==1
        for k in range(depth):
            sl = slice2d(label_img, k)
            if np.any(sl == 1):
                if z0 is None:
                    z0 = k
                z1 = k
        if z0 is None or z1 is None:
            raise ValueError(f"Target vertebra label {vert_id} not found in any sagittal slice.")

    return int(z0), int(z1)


def count_valid_slices(label_img: nib.Nifti1Image, vert_id: int, z0: int, z1: int, maxheight: int) -> Tuple[int, List[int]]:
    valid_slices: List[int] = []
    for k in range(z0, z1 + 1):
        label_slice = slice2d(label_img, k)
        raw_slice = (label_slice == vert_id).astype(np.uint8, copy=False)

        if np.sum(raw_slice) <= MIN_PIXELS_IN_SLICE:
            continue

        cleaned_slice = remove_small_connected_components(raw_slice.copy(), MIN_COMPONENT_SIZE)
        if np.sum(cleaned_slice) <= MIN_PIXELS_IN_SLICE:
            continue

        coords = np.argwhere(cleaned_slice)
        x1, x2 = int(coords[:, 0].min()), int(coords[:, 0].max())
        if x2 - x1 < maxheight:
            valid_slices.append(k)

    return len(valid_slices), valid_slices


def compute_heights_for_instance(
        label_img: nib.Nifti1Image,
        vert_id: int,
        min_pixels: int,
        min_cc_size: int,
) -> List[int]:
    try:
        z0, z1 = find_z_range_for_label(label_img, vert_id)
    except ValueError:
        return []

    heights: List[int] = []
    for k in range(z0, z1 + 1):
        sl = slice2d(label_img, k)
        mask = (sl == vert_id).astype(np.uint8, copy=False)
        if mask.sum() <= min_pixels:
            continue

        mask = remove_small_connected_components(mask, min_cc_size)
        if mask.sum() <= min_pixels:
            continue

        coords = np.argwhere(mask > 0)
        x1 = int(coords[:, 0].min())
        x2 = int(coords[:, 0].max())
        heights.append(x2 - x1)

    return heights


def build_clean_split_json(
    dataroot: str,
    grade_json: str,
    out_clean_json: str,
    out_report_csv: str,
    out_summary_json: str,
    report_only: bool = False,
    dry_run: bool = False,
) -> None:
    with open(grade_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if report_only:
        print("\n============================================================")
        print("                 SPLIT CLEANER REPORT (CONSOLE)")
        print("============================================================")
        print(f"Data Root        : {dataroot}")
        print(f"Grade JSON       : {grade_json}")
        print("============================================================\n")
        return

    if dry_run:
        print("\n============================================================")
        print("                 SPLIT CLEANER DRY RUN")
        print("============================================================")
        print(f"Would scan {dataroot} and filter {grade_json}")
        print(f"Would write clean output to:   {out_clean_json}")
        print(f"Would write report to:         {out_report_csv}")
        print("============================================================\n")
        return

    clean: Dict[str, Dict[str, int]] = {}
    rows: List[Dict[str, object]] = []
    summary = {
        "input_grade_json": grade_json,
        "dataroot": dataroot,
        "maxheight": MAXHEIGHT,
        "min_pixels_in_slice": MIN_PIXELS_IN_SLICE,
        "min_component_size": MIN_COMPONENT_SIZE,
        "phases": {},
    }

    for phase, mapping in raw.items():
        clean_phase: Dict[str, int] = {}
        fail_reasons = Counter()
        before_grade_counts = Counter()
        after_grade_counts = Counter()

        for sample_id, grade in mapping.items():
            grade = int(grade)
            before_grade_counts[grade] += 1

            patient_id, vert_id_str = sample_id.rsplit("_", 1)
            vert_id = int(vert_id_str)

            row = {
                "phase": phase,
                "sample_id": sample_id,
                "patient_id": patient_id,
                "vert_id": vert_id,
                "grade": grade,
                "status": "ok",
                "reason": "",
                "ct_path": "",
                "label_path": "",
                "z0": "",
                "z1": "",
                "num_valid_slices": "",
                "first_valid_slice": "",
            }

            try:
                ct_path = resolve_nifti_path(os.path.join(dataroot, "CT"), sample_id)
                label_path = resolve_nifti_path(os.path.join(dataroot, "label"), sample_id)
                row["ct_path"] = ct_path
                row["label_path"] = label_path

                label_img = nib.load(label_path)

                z0, z1 = find_z_range_for_label(label_img, vert_id)
                row["z0"] = z0
                row["z1"] = z1

                num_valid_slices, valid_slices = count_valid_slices(label_img, vert_id, z0, z1, MAXHEIGHT)
                row["num_valid_slices"] = num_valid_slices
                row["first_valid_slice"] = valid_slices[0] if valid_slices else ""

                if num_valid_slices < 1:
                    row["status"] = "filtered"
                    row["reason"] = "zero_valid_slices"
                    fail_reasons["zero_valid_slices"] += 1
                else:
                    clean_phase[sample_id] = grade
                    after_grade_counts[grade] += 1

            except Exception as e:
                row["status"] = "error"
                row["reason"] = str(e)
                fail_reasons[f"error_{type(e).__name__}"] += 1

            rows.append(row)

        clean[phase] = clean_phase
        summary["phases"][phase] = {
            "before_count": len(mapping),
            "after_count": len(clean_phase),
            "before_grades": dict(before_grade_counts),
            "after_grades": dict(after_grade_counts),
            "failures": dict(fail_reasons),
        }

    # Write clean json
    with open(out_clean_json, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, sort_keys=True)

    # Write report CSV
    if rows:
        with open(out_report_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Write summary JSON
    with open(out_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Clean splits written to {out_clean_json}")


def audit_dataset_labels(
    root: str,
    label_dir: str = "label",
    thresh: int = 40,
    min_pixels: int = 50,
    min_cc_size: int = 50,
    show_top: int = 15,
) -> List[InstanceStats]:
    target_dir = os.path.join(root, label_dir)
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(f"Could not find label folder: {target_dir}")

    paths = sorted(glob.glob(os.path.join(target_dir, "*.nii")) + glob.glob(os.path.join(target_dir, "*.nii.gz")))
    if not paths:
        raise FileNotFoundError(f"No NIfTI files found in: {target_dir}")

    stats_list: List[InstanceStats] = []

    for p in paths:
        stem = os.path.basename(p)
        if stem.endswith(".nii.gz"):
            stem = stem[:-7]
        elif stem.endswith(".nii"):
            stem = stem[:-4]

        vert_id = parse_vert_id_from_stem(stem)
        if vert_id is None:
            vert_id = 1

        try:
            img = nib.load(p)
            zooms = img.header.get_zooms()
            spacing_x = float(zooms[0]) if len(zooms) > 0 else 1.0

            heights = compute_heights_for_instance(img, vert_id, min_pixels, min_cc_size)
            if not heights:
                stats_list.append(
                    InstanceStats(
                        stem=stem,
                        vert_id=vert_id,
                        n_valid_slices=0,
                        min_height=None,
                        median_height=None,
                        max_height=None,
                        pct_ge_thresh=None,
                        max_height_mm=None,
                    )
                )
                continue

            n_ge = sum(1 for h in heights if h >= thresh)
            pct_ge = (n_ge / len(heights)) * 100.0
            max_h = max(heights)

            stats_list.append(
                InstanceStats(
                    stem=stem,
                    vert_id=vert_id,
                    n_valid_slices=len(heights),
                    min_height=min(heights),
                    median_height=float(statistics.median(heights)),
                    max_height=max_h,
                    pct_ge_thresh=pct_ge,
                    max_height_mm=max_h * spacing_x,
                )
            )

        except Exception:
            pass

    return stats_list


def parse_vert_id_from_stem(stem: str) -> Optional[int]:
    if "_" not in stem:
        return None
    try:
        return int(stem.rsplit("_", 1)[1])
    except ValueError:
        return None


# =====================================================================
# CLI Entrypoint Router
# =====================================================================

def main() -> None:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(description="QA Split validation and vertebra height checks.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions and exit.")
    parser.add_argument("--report-only", "--report", action="store_true", help="Print console summaries only.")

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # clean-split subcommand
    clean_parser = subparsers.add_parser("clean-split", help="Filter split JSON by slice connectivity.")
    clean_parser.add_argument("--dataroot", required=True)
    clean_parser.add_argument("--grade_json", required=True)
    clean_parser.add_argument("--out_clean_json", required=True)
    clean_parser.add_argument("--out_report_csv", required=True)
    clean_parser.add_argument("--out_summary_json", required=True)

    # check-heights subcommand
    heights_parser = subparsers.add_parser("check-heights", help="Check vertebrae heights for anomalously large masks.")
    heights_parser.add_argument("--root", default=".")
    heights_parser.add_argument("--label_dir", default="label")
    heights_parser.add_argument("--thresh", type=int, default=40)
    heights_parser.add_argument("--min_pixels", type=int, default=50)
    heights_parser.add_argument("--min_cc_size", type=int, default=50)
    heights_parser.add_argument("--show_top", type=int, default=15)

    args = parser.parse_args()

    if args.cmd == "clean-split":
        build_clean_split_json(
            dataroot=args.dataroot,
            grade_json=args.grade_json,
            out_clean_json=args.out_clean_json,
            out_report_csv=args.out_report_csv,
            out_summary_json=args.out_summary_json,
            report_only=args.report_only,
            dry_run=args.dry_run,
        )

    elif args.cmd == "check-heights":
        if args.report_only:
            print("\n============================================================")
            print("                VERTEBRA HEIGHT AUDIT REPORT")
            print("============================================================")
            print(f"Directory Root  : {args.root}")
            print(f"Label Subdir    : {args.label_dir}")
            print(f"Height Threshold: {args.thresh} pixels")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                VERTEBRA HEIGHT DRY RUN")
            print("============================================================")
            print(f"Would calculate vertebrae heights inside: {os.path.join(args.root, args.label_dir)}")
            print("============================================================\n")
            return

        try:
            stats = audit_dataset_labels(
                root=args.root,
                label_dir=args.label_dir,
                thresh=args.thresh,
                min_pixels=args.min_pixels,
                min_cc_size=args.min_cc_size,
            )
        except Exception as exc:
            logger.error(str(exc))
            sys.exit(1)

        empty_count = sum(1 for s in stats if s.n_valid_slices == 0)
        flagged = [s for s in stats if s.max_height is not None and s.max_height >= args.thresh]

        print(f"\nScanned {len(stats)} label files.")
        print(f"  Empty labels: {empty_count}")
        print(f"  Cases with max_height >= {args.thresh} pixels: {len(flagged)}")

        if flagged:
            print(f"\n--- Top {min(len(flagged), args.show_top)} Worst Flagged Cases (>= {args.thresh} px) ---")
            print(f"{'Stem':<30} | {'Vert':<4} | {'Slices':<6} | {'Max_h':<5} | {'Median_h':<8} | {'Max_h_mm':<8} | {'% >= Thresh':<10}")
            print("-" * 90)
            sorted_flagged = sorted(flagged, key=lambda s: s.max_height or 0, reverse=True)
            for s in sorted_flagged[:args.show_top]:
                print(f"{s.stem:<30} | {s.vert_id:<4} | {s.n_valid_slices:<6} | {s.max_height:<5} | {s.median_height:<8.1f} | {s.max_height_mm:<8.1f} | {s.pct_ge_thresh:<10.1f}%")
            print("")


if __name__ == "__main__":
    main()
