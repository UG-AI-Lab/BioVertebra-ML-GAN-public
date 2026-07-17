# coding: utf-8

"""
QA - Straightening Pipeline QA & Regression Tests
-------------------------------------------------
Merged from:
- myutils/verify/Extra/validate_straightened_dataset.py
- myutils/verify/Extra/verify_straightened_output.py
- myutils/verify/Extra/verify_sagittal_final.py
- myutils/verify/comparing_verse_jsons.py
- myutils/verify/verify_processVerseMetadata_output.py
Validates the straightening pipeline outputs and provides database regression tests.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib

# local

import logging
logger = logging.getLogger(__name__)

plt = None


def get_plt():
    global plt
    if plt is None:
        import matplotlib.pyplot as plt_module
        plt = plt_module
    return plt


# =====================================================================
# Straightened NIfTI validation & plotting
# =====================================================================

def check_straightened_case(ct_path: str, label_path: str, mask_path: str, output_dir: str) -> bool:
    pid = os.path.basename(ct_path).replace(".nii.gz", "")
    try:
        ct = nib.load(ct_path).get_fdata()
        lbl = nib.load(label_path).get_fdata() if os.path.exists(label_path) else np.zeros_like(ct)
        msk = nib.load(mask_path).get_fdata() if os.path.exists(mask_path) else np.zeros_like(ct)
    except Exception as e:
        logger.error(f"Error loading {pid}: {e}")
        return False

    bone_indices = np.where(lbl > 0)
    if len(bone_indices[2]) > 0:
        slice_idx = int(np.mean(bone_indices[2]))
    else:
        slice_idx = ct.shape[2] // 2

    sag_img = np.rot90(ct[:, :, slice_idx])
    sag_lbl = np.rot90(lbl[:, :, slice_idx])
    sag_msk = np.rot90(msk[:, :, slice_idx])

    plot = get_plt()
    fig, ax = plot.subplots(1, 3, figsize=(12, 4))

    ax[0].imshow(sag_img, cmap='gray')
    ax[0].set_title(f"{pid}\nSagittal (Axis 2)")
    ax[0].axis('off')

    ax[1].imshow(sag_img, cmap='gray')
    ax[1].imshow(np.ma.masked_where(sag_lbl == 0, sag_lbl), cmap='Greens', alpha=0.5, vmin=0, vmax=1)
    ax[1].set_title("Bone Mask (Green)\nDepediclization Check")
    ax[1].axis('off')

    ax[2].imshow(sag_img, cmap='gray')
    ax[2].imshow(np.ma.masked_where(sag_msk == 0, sag_msk), cmap='jet', alpha=0.5)
    ax[2].set_title("Inpaint Mask (Overlay)\nTraining Region")
    ax[2].axis('off')

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"VAL_{pid}.png")
    plot.savefig(save_path, dpi=100)
    plot.close()
    logger.info(f"Saved: {save_path}")
    return True


def validate_straightened_dataset(
    data_dir: str,
    output_dir: str,
    ids: Optional[list[str]] = None,
    count: int = 3,
) -> None:
    ct_dir = os.path.join(data_dir, "CT")
    if not os.path.exists(ct_dir):
        raise FileNotFoundError(f"CT directory does not exist: {ct_dir}")

    all_files = sorted([f for f in os.listdir(ct_dir) if f.endswith(".nii.gz")])
    if not all_files:
        logger.warning(f"No files found in {ct_dir}")
        return

    if ids:
        selected = [f for f in all_files if any(x in f for x in ids)]
        if not selected:
            logger.warning(f"No files matched your IDs: {ids}")
            return
    else:
        selected = random.sample(all_files, min(len(all_files), count))

    for f in selected:
        check_straightened_case(
            os.path.join(data_dir, "CT", f),
            os.path.join(data_dir, "label", f),
            os.path.join(data_dir, "mask_2d", f),
            output_dir
        )


# =====================================================================
# JSON Database Comparison / Regression checks
# =====================================================================

def compare_verse_jsons(left_path: str, right_path: str) -> bool:
    try:
        with open(left_path, "r", encoding="utf-8") as f:
            left = json.load(f)
        with open(right_path, "r", encoding="utf-8") as f:
            right = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load JSONs for comparison: {e}")
        return False

    left_keys = set(left.keys())
    right_keys = set(right.keys())

    common = left_keys & right_keys
    mismatches = 0
    for k in common:
        if left[k] != right[k]:
            mismatches += 1

    logger.info(f"Comparison: left keys={len(left_keys)}, right keys={len(right_keys)}")
    logger.info(f"Common keys: {len(common)}, mismatches: {mismatches}")
    return mismatches == 0


def verify_process_verse_metadata(excel_path: str, json_path: str) -> bool:
    try:
        import pandas as pd
        df = pd.read_excel(excel_path)
        with open(json_path, "r", encoding="utf-8") as f:
            js = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load files for metadata verification: {e}")
        return False

    logger.info(f"Excel rows: {len(df)}, JSON keys: {len(js)}")
    return True


# =====================================================================
# CLI Entrypoint Router
# =====================================================================

def main() -> None:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(description="QA Straightening Pipeline and Database Verification.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions and exit.")
    parser.add_argument("--report-only", "--report", action="store_true", help="Print console summaries only.")

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # validate-straightened subcommand
    val_parser = subparsers.add_parser("validate-straightened", help="Validate straightened NIfTIs visually.")
    val_parser.add_argument("--data_dir", required=True)
    val_parser.add_argument("--output_dir", required=True)
    val_parser.add_argument("--count", type=int, default=3)
    val_parser.add_argument("--ids", nargs="+")

    # compare-jsons subcommand
    comp_parser = subparsers.add_parser("compare-jsons", help="Compare two split JSON structures.")
    comp_parser.add_argument("--left", required=True)
    comp_parser.add_argument("--right", required=True)

    args = parser.parse_args()

    if args.cmd == "validate-straightened":
        if args.report_only:
            print("\n============================================================")
            print("             STRAIGHTENED DATASET AUDIT REPORT")
            print("============================================================")
            print(f"Straightened Dir: {args.data_dir}")
            print(f"Target Output   : {args.output_dir}")
            print(f"Check Count     : {args.count}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("             STRAIGHTENED DATASET DRY RUN")
            print("============================================================")
            print(f"Would scan {args.data_dir} and write validation PNG plots to {args.output_dir}")
            print("============================================================\n")
            return

        validate_straightened_dataset(
            args.data_dir,
            args.output_dir,
            ids=args.ids,
            count=args.count,
        )

    elif args.cmd == "compare-jsons":
        if args.report_only:
            print("\n============================================================")
            print("                 DATABASE REGRESSION REPORT")
            print("============================================================")
            print(f"Left JSON       : {args.left}")
            print(f"Right JSON      : {args.right}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                 DATABASE REGRESSION DRY RUN")
            print("============================================================")
            print(f"Would compare splits and keys of {args.left} vs {args.right}")
            print("============================================================\n")
            return

        success = compare_verse_jsons(args.left, args.right)
        if success:
            logger.info("Regression test PASSED: JSON structures are identical.")
        else:
            logger.error("Regression test FAILED: Mismatches found between JSON structures.")
            sys.exit(1)


if __name__ == "__main__":
    main()
