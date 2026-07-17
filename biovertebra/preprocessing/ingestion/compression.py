# coding: utf-8
"""
Ingestion Preprocessing: Volume Compression Utility
---------------------------------------------------
Provides high-performance recursive compression (.nii to .nii.gz) and
decompression (.nii.gz to .nii) using raw block gzip streams and
header-only validation checks with nibabel.
"""

import os
import sys
import gzip
import shutil
import logging
import argparse
from pathlib import Path
from typing import List, Tuple

import nibabel as nib


import logging
logger = logging.getLogger(__name__)


def get_size_mb(path: Path) -> float:
    """Return file size in megabytes."""
    try:
        return path.stat().st_size / (1024.0 * 1024.0)
    except OSError:
        return 0.0


def verify_nifti_readable(path: Path) -> bool:
    """Verify that a NIfTI file is valid and readable (header check)."""
    try:
        img = nib.load(str(path))
        # Access shape to verify header parses correctly
        _ = img.shape
        return True
    except Exception as e:
        logger.error("NIfTI validation failed for %s: %s", path.name, e)
        return False


def compress_file(
    nii_path: Path,
    gz_path: Path,
    delete_original: bool = False,
    dry_run: bool = False,
    verify: bool = True,
) -> Tuple[bool, float, float]:
    """
    Compress a .nii file to .nii.gz using high-performance block-gzip.
    Returns: (success, original_size_mb, compressed_size_mb)
    """
    orig_size = get_size_mb(nii_path)
    if dry_run:
        logger.info("[DRY-RUN] Would compress: %s (%.2f MB)", nii_path.name, orig_size)
        return True, orig_size, 0.0

    try:
        # Fast binary compression stream
        with open(nii_path, "rb") as f_in:
            with gzip.open(gz_path, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)

        # Sanity Check validation
        if verify:
            if not gz_path.exists() or gz_path.stat().st_size == 0:
                raise ValueError("Compressed file is empty or missing.")
            if not verify_nifti_readable(gz_path):
                raise ValueError("Compressed file is corrupt or unreadable.")

        comp_size = get_size_mb(gz_path)
        logger.info(
            "[COMPRESS] %s: %.1f MB -> %.1f MB",
            nii_path.name,
            orig_size,
            comp_size,
        )

        if delete_original:
            nii_path.unlink()

        return True, orig_size, comp_size

    except Exception as e:
        logger.error("Failed to compress %s: %s", nii_path.name, e)
        if gz_path.exists():
            gz_path.unlink()
        return False, orig_size, 0.0


def decompress_file(
    gz_path: Path,
    nii_path: Path,
    delete_original: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    verify: bool = True,
) -> Tuple[bool, float, float]:
    """
    Decompress a .nii.gz file to .nii using high-performance block-gzip.
    Returns: (success, original_size_mb, decompressed_size_mb)
    """
    orig_size = get_size_mb(gz_path)
    if nii_path.exists() and not overwrite:
        logger.info("[SKIP] %s -> destination .nii already exists.", gz_path.name)
        return False, orig_size, get_size_mb(nii_path)

    if dry_run:
        logger.info("[DRY-RUN] Would decompress: %s (%.2f MB)", gz_path.name, orig_size)
        return True, orig_size, 0.0

    try:
        # Fast binary decompression stream
        with gzip.open(gz_path, "rb") as f_in:
            with open(nii_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        # Sanity Check validation
        if verify:
            if not nii_path.exists() or nii_path.stat().st_size == 0:
                raise ValueError("Decompressed file is empty or missing.")
            if not verify_nifti_readable(nii_path):
                raise ValueError("Decompressed file is corrupt or unreadable.")

        decomp_size = get_size_mb(nii_path)
        logger.info(
            "[DECOMPRESS] %s: %.1f MB -> %.1f MB",
            gz_path.name,
            orig_size,
            decomp_size,
        )

        if delete_original:
            gz_path.unlink()

        return True, orig_size, decomp_size

    except Exception as e:
        logger.error("Failed to decompress %s: %s", gz_path.name, e)
        if nii_path.exists():
            nii_path.unlink()
        return False, orig_size, 0.0


def process_directory(
    root_dir: Path,
    action: str,
    delete_original: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    report_only: bool = False,
) -> Tuple[int, float]:
    """
    Process all NIfTI volumes in directory recursively.
    Returns: (count of processed files, reclaimed_space_mb_or_bytes_changed)
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Directory {root_dir} does not exist.")

    action = action.lower()
    if action not in ("compress", "decompress"):
        raise ValueError("Action must be 'compress' or 'decompress'.")

    # Scan directory
    nii_files: List[Path] = []
    gz_files: List[Path] = []

    for dirpath, _, filenames in os.walk(root_dir):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if fn.endswith(".nii") and not fn.endswith(".nii.gz"):
                nii_files.append(fp)
            elif fn.endswith(".nii.gz"):
                gz_files.append(fp)

    total_scanned = len(nii_files) + len(gz_files)
    logger.info("Scanned directory: %s", root_dir)
    logger.info("Found %d NIfTI files (%d .nii, %d .nii.gz)", total_scanned, len(nii_files), len(gz_files))

    if report_only:
        print("============================================================")
        print("               BIOVERTEBRA COMPRESSION REPORT               ")
        print("============================================================")
        print(f"Data Directory  : {root_dir}")
        print(f"Total .nii      : {len(nii_files)} files ({sum(get_size_mb(f) for f in nii_files):.2f} MB)")
        print(f"Total .nii.gz   : {len(gz_files)} files ({sum(get_size_mb(f) for f in gz_files):.2f} MB)")
        print("============================================================")
        return 0, 0.0

    count = 0
    space_changed = 0.0

    if action == "compress":
        for fp in nii_files:
            gz_path = fp.with_suffix(".nii.gz")
            if gz_path.exists():
                logger.info("[SKIP] %s -> already compressed.", fp.name)
                continue
            success, orig, comp = compress_file(fp, gz_path, delete_original, dry_run)
            if success:
                count += 1
                if not dry_run:
                    space_changed += (orig - comp)

    elif action == "decompress":
        for fp in gz_files:
            nii_path = fp.parent / fp.name[:-3]  # strip .gz
            success, orig, decomp = decompress_file(fp, nii_path, delete_original, overwrite, dry_run)
            if success:
                count += 1
                if not dry_run:
                    space_changed += (orig - decomp)

    return count, space_changed


def main():
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(
        description="Recursively compress (.nii to .nii.gz) or decompress (.nii.gz to .nii) NIfTI volumes."
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        dest="data_dir",
        required=True,
        type=Path,
        help="Root data folder containing NIfTI files recursively.",
    )
    parser.add_argument(
        "--action",
        required=True,
        choices=["compress", "decompress"],
        help="Compression action to run.",
    )
    parser.add_argument(
        "--delete-original",
        action="store_true",
        help="Delete source files after successful conversion.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (only during decompression).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log actions and show plans without writing/deleting files.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Scan and print a dataset volume report on the console.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug log prints.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        count, space = process_directory(
            root_dir=args.data_dir,
            action=args.action,
            delete_original=args.delete_original,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            report_only=args.report_only,
        )

        if not args.report_only:
            logger.info("=== FINISHED ===")
            logger.info("Processed files: %d", count)
            if args.action == "compress":
                logger.info("Reclaimed space: %.2f MB", space)
            else:
                logger.info("Expanded space: %.2f MB", abs(space))

    except Exception as e:
        logger.error("Operation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
