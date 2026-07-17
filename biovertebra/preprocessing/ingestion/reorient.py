# coding: utf-8

"""
Ingestion - Reorientation & Resampling
--------------------------------------
Ported from myutils/reorganize_verse.py.
Reorients raw NIfTI files to standard orientation (default IPL) and resamples to isotropic spacing.
Supports dry-run and report-only options.
"""

import argparse
import csv
import shutil
from pathlib import Path
import os
import numpy as np

# local

import logging
logger = logging.getLogger(__name__)

try:
    import nibabel as nib
    import nibabel.orientations as nio
    import nibabel.processing as nibproc  # needs scipy
except Exception:
    nib = None
    nio = None
    nibproc = None


def require_deps():
    if nib is None or nio is None:
        raise RuntimeError("Missing dependency: nibabel. Install with: pip install nibabel")
    if nibproc is None:
        raise RuntimeError("Missing dependency: scipy (needed for resampling). Install with: pip install scipy")


def place_file(
        src: Path,
        dst: Path,
        mode: str = "copy",
        overwrite: bool = False,
        verbose: bool = True,
):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        if not overwrite:
            if verbose:
                logger.info(f"  exists, skip: {dst}")
            return
        else:
            if verbose:
                logger.info(f"  overwrite: {dst}")
            dst.unlink()  # remove existing file

    if mode == "hardlink":
        try:
            os.link(src, dst)
            if verbose:
                logger.info(f"  hardlink: {src} -> {dst}")
            return
        except Exception:
            shutil.copy2(src, dst)
            if verbose:
                logger.info(f"  copy (fallback): {src} -> {dst}")
            return

    if mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            if verbose:
                logger.info(f"  symlink: {src} -> {dst}")
            return
        except Exception:
            shutil.copy2(src, dst)
            if verbose:
                logger.info(f"  copy (fallback): {src} -> {dst}")
            return

    shutil.copy2(src, dst)
    if verbose:
        logger.info(f"  copy: {src} -> {dst}")


def process_ct_mask_pair_reorganize_only(
        ct_path: Path,
        mask_path: Path,
        out_ct_path: Path,
        out_mask_path: Path,
        mode: str = "copy",
        overwrite=False
):
    place_file(ct_path, out_ct_path, mode=mode, overwrite=overwrite)
    place_file(mask_path, out_mask_path, mode=mode, overwrite=overwrite)


def validate_axcodes(orientation: str):
    s = str(orientation).strip().upper()
    if len(s) != 3:
        raise ValueError("orientation must be 3 letters like IPL or RAS")
    allowed = {"R", "L", "A", "P", "S", "I"}
    ax = tuple(s)
    if any(c not in allowed for c in ax):
        raise ValueError("orientation letters must be one of R L A P S I")
    if {"R", "L"}.issubset(set(ax)) or {"A", "P"}.issubset(set(ax)) or {"S", "I"}.issubset(set(ax)):
        raise ValueError("orientation cannot contain both members of a pair (R/L, A/P, S/I)")
    return ax


def harmonize_header_geometry(img):
    try:
        img.update_header()
    except Exception:
        pass

    aff = img.affine
    try:
        if hasattr(img, "set_qform"):
            img.set_qform(aff, code=1)
        if hasattr(img, "set_sform"):
            img.set_sform(aff, code=1)
    except Exception:
        pass

    return img


def get_axcodes(img):
    try:
        return nib.aff2axcodes(img.affine)
    except Exception:
        return None


def reorient_image(img, target_axcodes):
    start_ornt = nio.io_orientation(img.affine)
    end_ornt = nio.axcodes2ornt(target_axcodes)
    xform = nio.ornt_transform(start_ornt, end_ornt)

    out = img.as_reoriented(xform)
    out = harmonize_header_geometry(out)

    ax = get_axcodes(out)
    if ax is not None and tuple(ax) != tuple(target_axcodes):
        start_ornt2 = nio.io_orientation(out.affine)
        xform2 = nio.ornt_transform(start_ornt2, end_ornt)
        out = out.as_reoriented(xform2)
        out = harmonize_header_geometry(out)

    return out


def check_match(ct_img, mask_img, atol=1e-3):
    if ct_img.shape != mask_img.shape:
        return False, f"shape mismatch CT={ct_img.shape} mask={mask_img.shape}"
    if not np.allclose(ct_img.affine, mask_img.affine, atol=atol):
        return False, "affine mismatch"
    return True, "OK"


def build_target_grid_preserve_orientation(reference_img, target_spacing):
    aff = reference_img.affine
    M = aff[:3, :3]

    col_norms = np.linalg.norm(M, axis=0)
    if np.any(col_norms == 0):
        raise RuntimeError("invalid affine: zero scale axis")

    dirs = M / col_norms

    zooms = np.array(
        [float(target_spacing[0]), float(target_spacing[1]), float(target_spacing[2])],
        dtype=float,
    )
    new_M = dirs * zooms

    base_aff = np.eye(4, dtype=float)
    base_aff[:3, :3] = new_M
    base_aff[:3, 3] = aff[:3, 3]

    shape = reference_img.shape[:3]
    corners = np.array(
        [
            [0, 0, 0],
            [shape[0] - 1, 0, 0],
            [0, shape[1] - 1, 0],
            [0, 0, shape[2] - 1],
            [shape[0] - 1, shape[1] - 1, 0],
            [shape[0] - 1, 0, shape[2] - 1],
            [0, shape[1] - 1, shape[2] - 1],
            [shape[0] - 1, shape[1] - 1, shape[2] - 1],
        ],
        dtype=float,
    )
    corners_h = np.c_[corners, np.ones((8, 1), dtype=float)]
    world = (aff @ corners_h.T).T

    inv_base = np.linalg.inv(base_aff)
    vox = (inv_base @ world.T).T[:, :3]

    min_idx = np.floor(vox.min(axis=0)).astype(int)
    max_idx = np.ceil(vox.max(axis=0)).astype(int)

    out_shape = (max_idx - min_idx + 1).astype(int)
    out_shape = tuple(int(x) for x in out_shape.tolist())

    out_aff = base_aff.copy()
    out_aff[:3, 3] = base_aff[:3, 3] + base_aff[:3, :3] @ min_idx

    return out_shape, out_aff


def resample_from_to(img, to_shape, to_affine, order, cval=0.0):
    out = nibproc.resample_from_to(
        img,
        (tuple(to_shape), to_affine),
        order=int(order),
        mode="constant",
        cval=float(cval),
    )
    out = harmonize_header_geometry(out)
    return out


def cast_mask_dtype(mask_img, out_img):
    target_dtype = mask_img.get_data_dtype()
    data = np.asanyarray(out_img.dataobj)
    if np.issubdtype(target_dtype, np.integer):
        data = np.rint(data).astype(target_dtype, copy=False)
    else:
        data = data.astype(target_dtype, copy=False)
    out2 = out_img.__class__(data, out_img.affine, header=out_img.header)
    out2 = harmonize_header_geometry(out2)
    return out2


def ensure_float32(img):
    data = np.asanyarray(img.dataobj).astype(np.float32, copy=False)
    out = img.__class__(data, img.affine, header=img.header)
    out = harmonize_header_geometry(out)
    return out


def process_ct_mask_pair(
        ct_path: Path,
        mask_path: Path,
        out_ct_path: Path,
        out_mask_path: Path,
        target_axcodes,
        resample_spacing,
        ct_interp_order,
        fast,
        keep_mismatch,
):
    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    if not fast:
        ok, reason = check_match(ct_img, mask_img)
        if not ok and not keep_mismatch:
            raise RuntimeError(reason)

    # 1) Reorient both to the same fixed orientation
    ct_r = reorient_image(ct_img, target_axcodes)
    mask_r = reorient_image(mask_img, target_axcodes)

    # 2) Resample onto a target grid that preserves orientation direction signs
    if resample_spacing is not None:
        to_shape, to_aff = build_target_grid_preserve_orientation(ct_r, resample_spacing)
        ct_o = resample_from_to(ct_r, to_shape, to_aff, order=ct_interp_order, cval=0.0)
        mask_o = resample_from_to(mask_r, to_shape, to_aff, order=0, cval=0.0)
    else:
        ct_o = ct_r
        mask_o = resample_from_to(mask_r, ct_o.shape, ct_o.affine, order=0, cval=0.0)

    # 3) Dtypes for training
    ct_data = np.asanyarray(ct_o.dataobj).astype(np.float32, copy=False)
    ct_o = ct_o.__class__(ct_data, ct_o.affine, header=ct_o.header)
    ct_o = harmonize_header_geometry(ct_o)

    mask_dtype = mask_img.get_data_dtype()
    mask_data = np.asanyarray(mask_o.dataobj)
    if np.issubdtype(mask_dtype, np.integer):
        mask_data = np.rint(mask_data).astype(mask_dtype, copy=False)
    else:
        mask_data = mask_data.astype(mask_dtype, copy=False)
    mask_o = mask_o.__class__(mask_data, mask_o.affine, header=mask_o.header)
    mask_o = harmonize_header_geometry(mask_o)

    ok_final, reason_final = check_match(ct_o, mask_o, atol=1e-5)
    if not ok_final:
        raise RuntimeError(f"post-process CT/mask mismatch: {reason_final}")

    ax_ct = get_axcodes(ct_o)
    ax_m = get_axcodes(mask_o)
    if ax_ct is not None and tuple(ax_ct) != tuple(target_axcodes):
        raise RuntimeError(f"CT orientation is {ax_ct} but expected {target_axcodes}")
    if ax_m is not None and tuple(ax_m) != tuple(target_axcodes):
        raise RuntimeError(f"Mask orientation is {ax_m} but expected {target_axcodes}")

    out_ct_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(ct_o, str(out_ct_path))
    nib.save(mask_o, str(out_mask_path))


def strip_suffix(name: str, suffix: str):
    if suffix == "":
        return name
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return None


def discover_raw_pairs(input_path: Path, ct_suffix_in: str, mask_suffix_in: str):
    pairs = []
    dataset_roots = sorted([d for d in input_path.glob("dataset-verse19*") if d.is_dir()])
    if not dataset_roots:
        raise RuntimeError(f"No dataset-verse19* folders found inside {input_path}")

    for dataset_root in dataset_roots:
        rawdata_dir = dataset_root / "rawdata"
        derivatives_dir = dataset_root / "derivatives"

        if not rawdata_dir.is_dir() or not derivatives_dir.is_dir():
            continue

        subjects = sorted([d for d in rawdata_dir.iterdir() if d.is_dir()])
        for subj_raw in subjects:
            subject_name = subj_raw.name
            subj_deriv = derivatives_dir / subject_name
            if not subj_deriv.is_dir():
                continue

            ct_files = sorted(subj_raw.glob(f"*{ct_suffix_in}"))
            mask_files = sorted(subj_deriv.glob(f"*{mask_suffix_in}"))

            mask_map = {}
            for m in mask_files:
                base = strip_suffix(m.name, mask_suffix_in)
                if base is not None:
                    mask_map[base] = m

            subject_pairs = []
            for ct in ct_files:
                base = strip_suffix(ct.name, ct_suffix_in)
                if base is not None and base in mask_map:
                    subject_pairs.append((ct, mask_map[base]))

            if not subject_pairs:
                continue

            for idx, (ct_path, mask_path) in enumerate(subject_pairs):
                series_name = subject_name if len(subject_pairs) == 1 else f"{subject_name}_series{idx}"
                pairs.append((series_name, ct_path, mask_path))

    return pairs


def discover_reorganized_pairs(input_path: Path, ct_suffix_in: str, mask_suffix_in: str):
    pairs = []
    subject_dirs = sorted([d for d in input_path.iterdir() if d.is_dir()])
    if not subject_dirs:
        raise RuntimeError(f"No subfolders found inside {input_path}")

    for subject_dir in subject_dirs:
        ct_files_all = sorted(subject_dir.glob(f"*{ct_suffix_in}"))
        mask_files = sorted(subject_dir.glob(f"*{mask_suffix_in}"))
        if not ct_files_all or not mask_files:
            continue

        mask_names = {m.name for m in mask_files}
        ct_files = [ct for ct in ct_files_all if ct.name not in mask_names]
        if not ct_files:
            continue

        mask_map = {}
        for m in mask_files:
            base = strip_suffix(m.name, mask_suffix_in)
            if base is not None:
                mask_map[base] = m

        for ct_path in ct_files:
            base = strip_suffix(ct_path.name, ct_suffix_in)
            if base is None or base not in mask_map:
                continue
            pairs.append((base, ct_path, mask_map[base]))

    if not pairs:
        raise RuntimeError(
            f"No reorganized CT+mask pairs found inside {input_path} "
            f"(ct suffix: '{ct_suffix_in}', mask suffix: '{mask_suffix_in}')"
        )

    return pairs


def process_verse_dataset(
        input_dir: str,
        output_dir: str,
        orientation: str,
        out_mask_suffix: str,
        ct_suffix_in: str,
        mask_suffix_in: str,
        input_layout: str,
        reorg_ct_suffix_in: str,
        reorg_mask_suffix_in: str,
        resample_spacing,
        ct_interp_order: int,
        fast: bool,
        keep_mismatch: bool,
        reorganize_only: bool,
        io_mode: str,
        overwrite: bool,
        dry_run: bool = False,
        report_only: bool = False,
):
    target_axcodes = None
    if not reorganize_only:
        require_deps()
        target_axcodes = validate_axcodes(orientation)

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    layout = str(input_layout).strip().lower()
    if layout == "auto":
        has_raw = any(d.is_dir() and d.name.startswith("dataset-verse19") for d in input_path.iterdir())
        layout = "raw" if has_raw else "reorganized"

    if layout == "raw":
        discovered_pairs = discover_raw_pairs(input_path, ct_suffix_in, mask_suffix_in)
    elif layout == "reorganized":
        discovered_pairs = discover_reorganized_pairs(input_path, reorg_ct_suffix_in, reorg_mask_suffix_in)
    else:
        raise ValueError("input_layout must be one of: raw, reorganized, auto")

    if report_only:
        print("\n============================================================")
        print("            VERSE REORIENTATION/RESAMPLE REPORT")
        print("============================================================")
        print(f"Input Directory  : {input_dir}")
        print(f"Layout Detected  : {layout}")
        print(f"Orientation      : {orientation}")
        print(f"Spacing          : {resample_spacing if resample_spacing is not None else 'OFF'}")
        print(f"Pairs Discovered : {len(discovered_pairs)}")
        print(f"Output Directory : {output_dir}")
        print("============================================================\n")
        return

    if dry_run:
        print("\n============================================================")
        print("            VERSE REORIENTATION/RESAMPLE DRY RUN")
        print("============================================================")
        print(f"Would process {len(discovered_pairs)} cases → {output_dir}")
        for idx, (series_name, ct_path, mask_path) in enumerate(discovered_pairs[:10]):
            print(f"  [Plan] Case: {series_name} | CT: {ct_path.name} | Mask: {mask_path.name}")
        if len(discovered_pairs) > 10:
            print(f"  ... and {len(discovered_pairs) - 10} more cases.")
        print("============================================================\n")
        return

    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Processing {len(discovered_pairs)} CT+mask pairs → {output_dir}")

    mapping = []
    corrupted = []

    for series_name, ct_path, mask_path in discovered_pairs:
        out_dir = output_path / series_name
        out_ct = out_dir / f"{series_name}.nii.gz"
        out_mask = out_dir / f"{series_name}{out_mask_suffix}.nii.gz"

        try:
            if reorganize_only:
                process_ct_mask_pair_reorganize_only(
                    ct_path=ct_path,
                    mask_path=mask_path,
                    out_ct_path=out_ct,
                    out_mask_path=out_mask,
                    mode=io_mode,
                    overwrite=overwrite
                )
            else:
                process_ct_mask_pair(
                    ct_path=ct_path,
                    mask_path=mask_path,
                    out_ct_path=out_ct,
                    out_mask_path=out_mask,
                    target_axcodes=target_axcodes,
                    resample_spacing=resample_spacing,
                    ct_interp_order=ct_interp_order,
                    fast=fast,
                    keep_mismatch=keep_mismatch,
                )

            mapping.append([series_name, ct_path.name, mask_path.name])
            logger.info(f"  ok: {series_name}")
        except Exception as e:
            msg = str(e)
            corrupted.append([series_name, ct_path.name, mask_path.name, msg])
            logger.error(f"  skip: {series_name} -> {msg}")

    # Reports
    try:
        with open(output_path / "file_mapping_report.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["new_series_name", "original_ct_file", "original_mask_file"])
            w.writerows(mapping)
    except Exception:
        pass

    if corrupted:
        try:
            with open(output_path / "corrupted_files.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["new_series_name", "ct_file", "mask_file", "error"])
                w.writerows(corrupted)
        except Exception:
            pass

    logger.info("Done processing verse dataset.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Reorient and resample Verse CT+mask pairs for training."
    )
    p.add_argument("input_dir", type=str)
    p.add_argument("output_dir", type=str)
    p.add_argument(
        "--input_layout",
        type=str,
        default="raw",
        choices=["raw", "reorganized", "auto"],
        help="Input folder layout. Default: raw (dataset-verse19*/rawdata+derivatives).",
    )
    p.add_argument("--orientation", type=str, default="IPL", help="Default: IPL")
    p.add_argument(
        "--resample_spacing",
        "--resample",
        nargs=3,
        type=float,
        default=[1.0, 1.0, 1.0],
        metavar=("S0", "S1", "S2"),
        help="Default: 1 1 1 mm. Use --no_resample to disable.",
    )
    p.add_argument("--no_resample", action="store_true", help="Disable resampling.")
    p.add_argument("--ct_interp_order", type=int, default=1, help="CT interpolation for resampling. Default: 1")
    p.add_argument("--ct_suffix_in", type=str, default="_ct.nii.gz", help="Default: _ct.nii.gz")
    p.add_argument("--mask_suffix_in", type=str, default="_seg-vert_msk.nii.gz", help="Default: _seg-vert_msk.nii.gz")
    p.add_argument(
        "--reorg_ct_suffix_in",
        type=str,
        default=".nii.gz",
        help="For --input_layout reorganized/auto: CT file suffix. Default: .nii.gz",
    )
    p.add_argument(
        "--reorg_mask_suffix_in",
        type=str,
        default="_seg.nii.gz",
        help="For --input_layout reorganized/auto: mask file suffix. Default: _seg.nii.gz",
    )
    p.add_argument("--out_mask_suffix", type=str, default="_seg", help="Default: _seg")
    p.add_argument("--fast", action="store_true", help="Skip CT/mask affine+shape check.")
    p.add_argument(
        "--keep_mismatch",
        action="store_true",
        help="If CT/mask mismatch, still process.",
    )
    p.add_argument(
        "--reorganize_only",
        action="store_true",
        help="Only reorganize folders and rename files.",
    )
    p.add_argument(
        "--io_mode",
        type=str,
        default="copy",
        choices=["copy", "hardlink", "symlink"],
        help="How to place files in output. Default: copy.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of skipping.",
    )
    p.add_argument("--dry-run", action="store_true", help="Dry-run reorientation and exit.")
    p.add_argument("--report-only", "--report", action="store_true", help="Log discovery report and exit.")
    return p.parse_args()


def main():
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    args = parse_args()

    if args.no_resample:
        resample_spacing = None
    else:
        resample_spacing = tuple(float(x) for x in args.resample_spacing)
        if len(resample_spacing) != 3 or any(x <= 0 for x in resample_spacing):
            raise ValueError("resample spacing must be 3 positive numbers, like 1 1 1")

    process_verse_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        orientation=args.orientation,
        out_mask_suffix=args.out_mask_suffix,
        ct_suffix_in=args.ct_suffix_in,
        mask_suffix_in=args.mask_suffix_in,
        input_layout=args.input_layout,
        reorg_ct_suffix_in=args.reorg_ct_suffix_in,
        reorg_mask_suffix_in=args.reorg_mask_suffix_in,
        resample_spacing=resample_spacing,
        ct_interp_order=args.ct_interp_order,
        fast=args.fast,
        keep_mismatch=args.keep_mismatch,
        reorganize_only=args.reorganize_only,
        io_mode=args.io_mode,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        report_only=args.report_only,
    )


if __name__ == "__main__":
    main()
