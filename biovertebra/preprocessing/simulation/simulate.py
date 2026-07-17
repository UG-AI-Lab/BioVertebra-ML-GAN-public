# coding: utf-8

"""
Debug - Masked Volume Emulator
-------------------------------
Ported from myutils/make_training_masked_input_volume.py.
Generates masked/stitched CT inputs replicating the training dataloader logic.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple, Optional

import nibabel as nib
import numpy as np
from scipy.ndimage import label as cc_label

# local

import logging
logger = logging.getLogger(__name__)


def remove_small_connected_components(input_array: np.ndarray, min_size: int) -> np.ndarray:
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, ncomponents = cc_label(input_array, structure)
    for i in range(1, ncomponents + 1):
        if np.sum(labeled == i) < min_size:
            input_array[labeled == i] = 0
    return input_array


def preferred_nifti_by_stem(folder: str) -> Dict[str, str]:
    best: Dict[str, str] = {}
    for fn in os.listdir(folder):
        if fn.endswith('.nii'):
            stem = fn[:-4]
            best[stem] = os.path.join(folder, fn)
        elif fn.endswith('.nii.gz'):
            stem = fn[:-7]
            if stem not in best:
                best[stem] = os.path.join(folder, fn)
    return best


def find_matching_label(label_dir: str, stem: str) -> str:
    p_nii = os.path.join(label_dir, stem + '.nii')
    if os.path.exists(p_nii):
        return p_nii
    p_gz = os.path.join(label_dir, stem + '.nii.gz')
    if os.path.exists(p_gz):
        return p_gz
    raise FileNotFoundError(f'Missing label for stem={stem} in {label_dir}')


def parse_vert_id_from_stem(stem: str) -> Optional[int]:
    if '_' not in stem:
        return None
    try:
        return int(stem.rsplit('_', 1)[1])
    except Exception:
        return None


def compute_minmax_band(width: int, x1: int, x2: int, maxheight: int) -> Tuple[int, int]:
    mask_x = (x1 + x2) // 2
    h2 = maxheight

    if mask_x <= h2 // 2:
        min_x = 0
        max_x = min_x + h2
    elif width - mask_x <= h2 / 2:
        max_x = width
        min_x = max_x - h2
    else:
        min_x = mask_x - h2 // 2
        max_x = min_x + h2

    return int(min_x), int(max_x)


def make_masked_slice_training_like(
        ct_slice: np.ndarray,
        label_slice: np.ndarray,
        vert_id: int,
        maxheight: int,
        min_pixels: int,
        min_component: int,
) -> np.ndarray:
    raw = (label_slice == vert_id).astype(np.float64, copy=False)
    if np.sum(raw) <= min_pixels:
        return ct_slice

    cleaned = remove_small_connected_components(raw.copy(), min_component)
    if np.sum(cleaned) <= min_pixels:
        return ct_slice

    coords = np.argwhere(cleaned)
    x1 = int(coords[:, 0].min())
    x2 = int(coords[:, 0].max())
    height = x2 - x1

    if height >= maxheight:
        return ct_slice

    width, length = cleaned.shape
    min_x, max_x = compute_minmax_band(width, x1, x2, maxheight)

    out = np.zeros((width, length), dtype=np.float64)
    out[:min_x, :] = ct_slice[(x1 - min_x): x1, :]
    out[max_x:, :] = ct_slice[x2: x2 + (width - max_x), :]

    return out


def find_z_range(label_vol: np.ndarray, vert_id: int) -> Optional[Tuple[int, int]]:
    depth = int(label_vol.shape[2])
    z0 = None
    z1 = None
    for k in range(depth):
        if np.any(label_vol[:, :, k] == vert_id):
            if z0 is None:
                z0 = k
            z1 = k
    if z0 is None or z1 is None:
        return None
    return int(z0), int(z1)


def main() -> None:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    ap = argparse.ArgumentParser(
        description="Generate training-like masked/stitched CT input volumes."
    )
    ap.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        "--input_ct",
        dest="input_ct",
        required=True,
        help="Path to CT folder.",
    )
    ap.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        "--output_masked",
        dest="output_masked",
        required=True,
        help="Output folder for masked CT volumes.",
    )
    ap.add_argument(
        "--label-dir",
        "--label_dir",
        dest="label_dir",
        default=None,
        help="Optional label folder.",
    )
    ap.add_argument('--maxheight', type=int, default=40, help='Fixed band height (default: 40).')
    ap.add_argument('--min_pixels', type=int, default=50, help='Min pixels to accept a vertebra slice (default: 50).')
    ap.add_argument('--min_component', type=int, default=50, help='Remove connected components smaller than this (default: 50).')
    ap.add_argument('--mask_only_in_zrange', action='store_true', help='Only apply masking inside z0..z1.')
    ap.add_argument('--dry-run', action='store_true', help="Print plan without execution.")
    ap.add_argument('--report-only', "--report", action='store_true', help="Print summary of files to be processed and exit.")

    args = ap.parse_args()

    ct_dir = os.path.abspath(args.input_ct)
    if not os.path.isdir(ct_dir):
        logger.error(f'--input_ct is not a folder: {ct_dir}')
        sys.exit(1)

    if args.label_dir is None:
        parent = os.path.dirname(ct_dir.rstrip(os.sep))
        args.label_dir = os.path.join(parent, 'label')
    label_dir = os.path.abspath(args.label_dir)
    if not os.path.isdir(label_dir):
        logger.error(f'Label folder not found: {label_dir}')
        sys.exit(1)

    out_dir = os.path.abspath(args.output_masked)
    ct_map = preferred_nifti_by_stem(ct_dir)
    if not ct_map:
        logger.error(f'No .nii or .nii.gz files found in {ct_dir}')
        sys.exit(1)

    stems = sorted(ct_map.keys())

    run_list = []
    skip_list = []

    for stem in stems:
        vert_id = parse_vert_id_from_stem(stem)
        if vert_id is None:
            skip_list.append((stem, "unparsable vert_id"))
            continue

        ct_path = ct_map[stem]
        try:
            label_path = find_matching_label(label_dir, stem)
            out_path = os.path.join(out_dir, stem + '.nii.gz')
            if os.path.exists(out_path):
                skip_list.append((stem, "output file exists"))
            else:
                run_list.append((stem, ct_path, label_path, out_path, vert_id))
        except FileNotFoundError as e:
            skip_list.append((stem, str(e)))

    if args.report_only:
        print("\n============================================================")
        print("                 MASK SIMULATION REPORT")
        print("============================================================")
        print(f"CT Input Directory  : {ct_dir}")
        print(f"Label Directory     : {label_dir}")
        print(f"Total Stems Found   : {len(stems)}")
        print(f"Queued to run       : {len(run_list)}")
        print(f"Skipped/Completed   : {len(skip_list)}")
        print("============================================================\n")
        return

    if args.dry_run:
        print("\n============================================================")
        print("                 MASK SIMULATION DRY RUN")
        print("============================================================")
        print(f"Would mask {len(run_list)} cases → {out_dir}")
        for idx, item in enumerate(run_list[:10]):
            print(f"  [Plan] Case: {item[0]} | CT: {os.path.basename(item[1])} | Label: {os.path.basename(item[2])}")
        if len(run_list) > 10:
            print(f"  ... and {len(run_list) - 10} more cases.")
        print("============================================================\n")
        return

    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"Processing {len(run_list)} CT volumes → {out_dir}")

    for stem, ct_path, label_path, out_path, vert_id in run_list:
        logger.info(f'[RUN] {stem}  CT={os.path.basename(ct_path)}  LABEL={os.path.basename(label_path)}')

        try:
            ct_img = nib.load(ct_path)
            ct_vol = ct_img.get_fdata()

            label_img = nib.load(label_path)
            label_vol = np.asanyarray(label_img.dataobj)

            if ct_vol.shape != label_vol.shape:
                logger.warning(f'[SKIP] Shape mismatch CT {ct_vol.shape} vs LABEL {label_vol.shape} for {stem}')
                continue

            z_rng = find_z_range(label_vol, vert_id)
            if z_rng is None:
                logger.warning(f'[SKIP] Vertebra id {vert_id} not found in label for {stem}')
                continue
            z0, z1 = z_rng

            masked = np.empty_like(ct_vol, dtype=np.uint8)
            depth = int(ct_vol.shape[2])

            for k in range(depth):
                ct_slice = ct_vol[:, :, k].astype(np.float64, copy=False)
                label_slice = label_vol[:, :, k]

                if args.mask_only_in_zrange and not (z0 <= k <= z1):
                    out_slice = ct_slice
                else:
                    out_slice = make_masked_slice_training_like(
                        ct_slice=ct_slice,
                        label_slice=label_slice,
                        vert_id=vert_id,
                        maxheight=args.maxheight,
                        min_pixels=args.min_pixels,
                        min_component=args.min_component,
                    )

                masked[:, :, k] = out_slice.astype(np.uint8)

            out_img = nib.Nifti1Image(masked, affine=ct_img.affine, header=ct_img.header.copy())
            out_img.set_data_dtype(np.uint8)
            nib.save(out_img, out_path)

        except Exception as e:
            logger.error(f'Error processing {stem}: {e}')

    logger.info('Done.')


if __name__ == '__main__':
    main()
