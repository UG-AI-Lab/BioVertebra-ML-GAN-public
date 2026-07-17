# coding: utf-8

"""
Straighten Mask 3D CLI
----------------------
Command-line interface for the spine straightening pipeline.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# stdlib
import argparse
import concurrent.futures
import json
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# third-party
import numpy as np

# local
from .pipeline import (
    process_mask3d,
    build_patient_vertebrae_map,
    discover_cases_in_directory,
    locate_patient_files,
    build_processing_summary,
    write_processing_summary,
    resolve_num_workers,
)

import logging
logger = logging.getLogger(__name__)

class ProgressTracker:
    """Minimal live progress bar on stderr. Zero overhead."""

    def __init__(self, total, desc="Processing"):
        self.total = total
        self.desc = desc
        self.current = 0
        self.start_time = time.time()
        self._last_draw = 0.0

    def update(self):
        self.current += 1
        now = time.time()
        if (now - self._last_draw) < 0.1 and self.current < self.total:
            return
        self._last_draw = now
        elapsed = now - self.start_time
        pct = self.current / self.total * 100 if self.total > 0 else 0
        eta = int((elapsed / self.current) * (self.total - self.current)) if self.current > 0 else 0
        filled = int(25 * self.current / self.total) if self.total > 0 else 0
        bar = "█" * filled + "░" * (25 - filled)
        sys.stderr.write(
            f"\r[{self.desc}] |{bar}| {self.current:4d}/{self.total:4d}"
            f" ({pct:5.1f}%) ETA:{eta:4d}s"
        )
        sys.stderr.flush()
        if self.current >= self.total:
            sys.stderr.write("\n")
            sys.stderr.flush()



# -----------------------------
# Parsing helpers
# -----------------------------

def parse_2ints(s: str) -> Tuple[int, int]:
    parts = s.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected two comma-separated ints like 256,256")
    return int(parts[0]), int(parts[1])


def parse_3ints(s: str) -> Tuple[int, int, int]:
    parts = s.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated ints like 256,256,64")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _suppress_console_logging() -> None:
    import logging as _logging

    for _h in _logging.getLogger().handlers:
        if isinstance(_h, _logging.StreamHandler) and getattr(_h, "stream", None) in (sys.stdout, sys.stderr):
            _h.setLevel(_logging.CRITICAL)


def _process_work_item(work_item: Tuple[str, Optional[List[int]], Optional[str], Optional[str], Optional[str]],
                       args: argparse.Namespace,
                       wmin: float,
                       wmax: float,
                       fix_curve_direction: bool) -> Tuple[int, Dict[str, Any]]:
    pid, vids, ct, seg, js = work_item
    if not args.verbose:
        _suppress_console_logging()

    if not args.auto_from_seg:
        ct, seg, js = locate_patient_files(args.data_dir, pid)
        if ct is None or seg is None:
            logger.warning(f"[Skip] Missing CT/seg for {pid}")
            return 0, {
                "case_id": pid,
                "status": "skipped_missing_inputs",
                "case_issues": [{"code": "missing_ct_or_seg", "severity": "fatal"}],
                "counts": {"requested": 0, "saved": 0, "skipped": 0},
                "labels": [],
            }
    else:
        if ct is None or seg is None:
            logger.warning(f"[Skip] Missing CT/seg for {pid}")
            return 0, {
                "case_id": pid,
                "status": "skipped_missing_inputs",
                "case_issues": [{"code": "missing_ct_or_seg", "severity": "fatal"}],
                "counts": {"requested": 0, "saved": 0, "skipped": 0},
                "labels": [],
            }

    try:
        report = process_mask3d(
            ct_path=ct,
            label_path=seg,
            json_path=js,
            vertebrae_ids=vids,
            output_folder=args.output_dir,
            straight_shape_ap_lr=args.straight_shape,
            crop_size_t_ap_lr=args.crop_size,
            step_mm=float(args.step_mm),
            basis_mode=args.basis_mode,
            save_mode=args.save_mode,
            win_min=wmin,
            win_max=wmax,
            curve_extend=args.curve_extend,
            area_threshold=args.area_threshold,
            fix_curve_direction=fix_curve_direction,
            qa=args.qa,
            qa_fast=args.qa_fast,
            full_volume=args.full_volume,
            full_volume_crop=args.full_volume_crop,
            full_volume_fix_t=args.full_volume_fix_t,
            body_only_center=args.body_only_center,
            out_ext=args.out_ext,
            verbose=args.verbose,
            clean_boundary_labels=args.clean_boundary_labels,
            boundary_label_ratio=args.boundary_label_ratio,
            clean_fragments=args.clean_fragments,
            fragment_size_ratio=args.fragment_size_ratio,
            fragment_spill_min_voxels=args.fragment_spill_min_voxels,
            fragment_spill_global_ratio=args.fragment_spill_global_ratio,
            fragment_spill_edge_margin_t=args.fragment_spill_edge_margin_t,
            safe_mode=args.safe_mode,
            curve_anchor_mode=args.curve_anchor_mode,
            curve_smooth_mm=args.curve_smooth_mm,
            labels_distance_reject_outliers=args.labels_distance_reject_outliers,
            interp_backend=args.interp_backend,
            gpu_device=args.gpu_device,
            slice_batch_size=args.slice_batch_size,
            save_windowed_hu_ct=args.save_windowed_hu_ct,
            problematic_action=args.problematic_action,
            smart_crop=args.smart_crop,
            aoi_padding=args.aoi_padding,
            aoi_recenter=args.aoi_recenter,
            min_target_coverage=args.min_target_coverage,
            max_crop_edge_touch_fraction=args.max_crop_edge_touch_fraction,
            max_full_edge_touch_fraction=args.max_full_edge_touch_fraction,
            min_full_volume_ratio=args.min_full_volume_ratio,
            max_full_volume_ratio=args.max_full_volume_ratio,
            lateral_straighten=args.lateral_straighten,
            lateral_straighten_smooth_mm=args.lateral_straighten_smooth_mm,
        )
        return 1, report
    except Exception as e:
        logger.error(f"Error processing {pid}: {e}")
        return 0, {
            "case_id": pid,
            "status": "error",
            "error": str(e),
            "case_issues": [{"code": "unhandled_exception", "severity": "fatal", "detail": str(e)}],
            "counts": {"requested": 0, "saved": 0, "skipped": 0},
            "labels": [],
        }


def main(argv: list[str] | None = None):
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)

    parser = argparse.ArgumentParser(
        description="Straighten spine, depedicle, crop per vertebra (training-safe defaults)."
    )

    ROOT = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        dest="data_dir",
        type=str,
        default=str(ROOT / "datasets" / "raw"),
        help="Root folder containing patient subfolders (or category/patient subfolders).",
    )
    parser.add_argument(
        "--json-path",
        "--json_path",
        dest="json_path",
        type=str,
        default=str(ROOT / "vertebra_data.json"),
        help="Global vertebra_data.json (category->patient_vertebra keys).",
    )
    parser.add_argument("--auto_from_seg", action="store_true",
                        help="Auto-discover cases by scanning --data_dir for CT + segmentation pairs "
                             "(uses discover_cases_in_directory). "
                             "Vertebra labels come from the segmentation; --json-path is not used "
                             "to restrict the label set in this mode.")
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        dest="output_dir",
        type=str,
        default=str(ROOT / "datasets" / "raw" / "straightened"),
        help="Output folder. Creates CT/, label/, mask_2d/ inside it.",
    )

    parser.add_argument("--full_volume", action="store_true",
                        help="Straighten CT + segmentation once per case (no per-vertebra crops/masks).")
    parser.add_argument("--full_volume_crop", action="store_true",
                        help="(full_volume) Crop/pad the straightened outputs to --crop_size (T,AP,LR) around the spine.")
    parser.add_argument("--full_volume_fix_t", action="store_true",
                        help="(full_volume) Normalize only T length to --crop_size[0] (tube cross-section stays --straight_shape).")

    parser.add_argument("--body_only_center", action="store_true",
                        help="Center crops using an anterior-biased estimate from the straightened label distribution (does not remove posterior elements).")

    parser.add_argument("--straight_shape", type=parse_2ints, default=(128, 128),
                        help="Cross-section sampling size during straightening as AP,LR. Expected two comma-separated ints like: 256,256")
    parser.add_argument("--crop_size", type=parse_3ints, default=(256, 128, 128),
                        help="Final per-vertebra crop size in straightened space as T,AP,LR. Example: 256,128,128.")
    parser.add_argument("--aoi_padding", type=int, default=0,
                        help="Per-crop AP/LR area-of-interest padding in voxels after cleanup. "
                             "Use this to remove unrelated anatomy while keeping the final output size fixed. "
                             "0 disables AOI tightening and preserves current behavior.")
    parser.add_argument("--aoi_recenter", action="store_true",
                        help="When AOI tightening is enabled, paste the tightened AP/LR region into the center of the "
                             "fixed output canvas instead of keeping it at its original in-crop location. "
                             "Useful when you want more normalized vertebra placement for training. "
                             "Has no effect unless --aoi_padding > 0.")

    parser.add_argument("--step_mm", type=float, default=1.0,
                        help="Sampling step along the centerline in millimeters. Default 1.0. Input does not need 1x1x1 spacing.")
    parser.add_argument("--interp_backend", choices=["cpu", "gpu", "auto"], default="cpu",
                        help="Resampling backend for the straightening interpolation. cpu = current behavior, gpu = require CuPy/CUDA, auto = use GPU when available.")
    parser.add_argument("--gpu_device", type=int, default=0,
                        help="CUDA device index used when --interp_backend resolves to GPU.")
    parser.add_argument("--slice_batch_size", type=int, default=0,
                        help="Number of straightened T slices to interpolate per batch. 0 = auto (GPU uses a moderate batch, CPU keeps the full-grid path).")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of cases to process in parallel. 1 = current serial behavior. "
                             "0 = use all CPU cores. Automatically forced to 1 when the interpolation backend resolves to GPU.")

    parser.add_argument("--basis_mode", choices=["auto", "legacy", "stable"], default="auto",
                        help="legacy: use old hard-coded get_local_basis. "
                             "auto: infer LR axis from affine + stabilize basis. "
                             "stable: anatomy-guided AP/LR frame for stronger left-right curvature.")
    parser.add_argument("--save_mode", choices=["local", "ras_header"], default="local",
                        help="local: save identity affine (recommended for training). "
                             "ras_header: export true RAS by permuting/flipping data (for viewing).")

    parser.add_argument("--hu-window", "--window", dest="hu_window", nargs=2, type=float,
                        metavar=("MIN", "MAX"), default=None,
                        help="CT window in HU, for example: --hu-window -300 900")
    parser.add_argument("--save_windowed_hu_ct", action="store_true",
                        help="Also save a second CT copy in folder CT_windowed_hu/ with the same geometry but windowed HU values instead of the normalized 0..255 output.")
    parser.add_argument("--curve_extend", type=float, default=20.0,
                        help="Extend curve endpoints (voxels). Default 20.")
    parser.add_argument("--area_threshold", type=int, default=20,
                        help="Min connected-component area for mask cleanup. Default 20.")
    parser.add_argument("--no_fix_curve_direction", action="store_true",
                        help="Disable auto curve direction fix (auto mode flips curve so T increases toward +S).")
    parser.add_argument(
        "--qa",
        action="store_true",
        help="Enable QA warnings (off-center / border-touch / missing label in crop)."
    )
    parser.add_argument(
        "--qa_fast",
        action="store_true",
        help="Enable FAST QA (checks global_to_local coordinate ranges and possible AP/LR swap)."
    )
    parser.add_argument("--out_ext", choices=[".nii.gz", ".nii"], default=".nii.gz",
                        help="Output extension. .nii may provide faster training I/O; compatibility depends on the model input pipeline.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output mode (shows detailed messages during progress).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run data discovery and log plans without running the CPU/GPU straightening.")
    parser.add_argument("--report-only", "--report", action="store_true",
                        help="Scan inputs, perform verification checks, and display a report, then exit.")

    # Boundary label cleaning
    boundary_clean = parser.add_argument_group(
        "Boundary label cleaning",
        "Each crop naturally contains several neighbouring vertebra labels — that is fine. "
        "But the top-most or bottom-most label of the spine can appear as a tiny useless "
        "fragment at the crop edge. This option zeros out those tiny end-of-spine labels "
        "inside each crop so they do not confuse the model."
    )
    boundary_clean.add_argument(
        "--clean_boundary_labels", action="store_true",
        help="Enable cleaning of tiny end-of-spine label fragments inside each crop."
    )
    boundary_clean.add_argument(
        "--boundary_label_ratio", type=float, default=0.5,
        help="An end-of-spine label is removed from a crop if its voxel count is less "
             "than this fraction of the median label size in the same crop. "
             "Default: 0.5 (50%% of median). Lower values remove fewer labels."
    )

    # Disconnected fragment cleaning (professional best practice)
    fragment_clean = parser.add_argument_group(
        "Disconnected fragment cleaning",
        "After straightening and depedicling, small vertebra fragments can become disconnected "
        "and persist in neighboring crops. This option removes those artifacts using 3D connected "
        "component analysis. Recommended professional best practice."
    )
    fragment_clean.add_argument(
        "--clean_fragments", action="store_true",
        help="Enable disconnected-fragment cleanup (global pre-crop + per-crop pass; best practice)."
    )
    fragment_clean.add_argument(
        "--fragment_size_ratio", type=float, default=0.1,
        help="Remove fragments smaller than this fraction of the largest component in each label. "
             "Default: 0.1 (10%% of largest). Lower = more aggressive removal."
    )
    fragment_clean.add_argument(
        "--fragment_spill_min_voxels", type=int, default=64,
        help="Remove a non-target label from a crop when it appears as tiny edge spillover and its "
             "voxel count is below this absolute threshold. Default: 64."
    )
    fragment_clean.add_argument(
        "--fragment_spill_global_ratio", type=float, default=0.01,
        help="Adaptive spillover threshold factor: tiny spillover is removed when local voxels are "
             "below this fraction of that label's global (straightened) voxel count. Default: 0.01."
    )
    fragment_clean.add_argument(
        "--fragment_spill_edge_margin_t", type=int, default=1,
        help="Minimum T-edge margin for tiny spillover detection. Effective margin is "
             "max(this value, 6%% of crop T size). Default: 1."
    )

    safe_group = parser.add_argument_group(
        "Safe straightening and QC",
        "Use a more stable curve/basis and report or skip problematic outputs. "
        "Helpful for scoliosis, strong left-right curvature, or overly tight crop widths."
    )
    safe_group.add_argument(
        "--safe_mode", action="store_true",
        help="Enable safer defaults: segmentation-body anchors, curve smoothing, and QC-driven reporting."
    )
    safe_group.add_argument(
        "--curve_anchor_mode", choices=["auto", "json", "seg_centroid", "seg_body", "labels_distance"], default="auto",
        help="How curve anchor points are chosen. labels_distance uses segmentation distance-core anchors plus a world-space spline fit. safe_mode defaults this to seg_body."
    )
    safe_group.add_argument(
        "--curve_smooth_mm", type=float, default=0.0,
        help="Optional spline smoothing applied to the curve anchors in mm. safe_mode defaults to 10 mm."
    )
    safe_group.add_argument(
        "--labels_distance_reject_outliers", action="store_true",
        help="For --curve_anchor_mode labels_distance, allow the spline fitter to exclude seed anchors "
             "that look like outliers. Off by default so every vertebra anchor remains part of the "
             "centerline fit."
    )
    safe_group.add_argument(
        "--problematic_action", choices=["warn", "skip"], default=None,
        help="What to do with problematic outputs. warn = save but report. skip = do not save unsafe outputs. "
             "When omitted, safe_mode uses skip and normal mode uses warn."
    )
    safe_group.add_argument(
        "--smart_crop", action="store_true",
        help="Shift crop windows inside the straightened volume to fully include the target vertebra when possible "
             "and, along T, prefer windows that contain complete neighbouring vertebrae instead of bisecting them."
    )
    safe_group.add_argument(
        "--min_target_coverage", type=float, default=0.9,
        help="Minimum fraction of a target label's straightened voxels that must remain inside its crop. Default: 0.9."
    )
    safe_group.add_argument(
        "--max_crop_edge_touch_fraction", type=float, default=0.02,
        help="Flag a crop when more than this fraction of target-label voxels touch AP/LR crop borders. Default: 0.02."
    )
    safe_group.add_argument(
        "--max_full_edge_touch_fraction", type=float, default=0.02,
        help="Flag a straightened case when more than this fraction of a label touches AP/LR borders of the straightening tube. Default: 0.02."
    )
    safe_group.add_argument(
        "--min_full_volume_ratio", type=float, default=0.35,
        help="Warn when straightened physical label volume drops below this ratio of the input label volume. Default: 0.35."
    )
    safe_group.add_argument(
        "--max_full_volume_ratio", type=float, default=3.0,
        help="Warn when straightened physical label volume exceeds this ratio of the input label volume. Default: 3.0."
    )

    lateral_group = parser.add_argument_group(
        "Lateral drift correction",
        "After the main straightening aligns the spine along T, a scoliotic spine can still "
        "drift left-right across slices. This second-pass step detects that residual LR drift "
        "from the already-straightened label volume, fits a smooth correction curve, and applies "
        "a T-dependent in-plane shift to keep the spine centred laterally throughout the tube."
    )
    lateral_group.add_argument(
        "--lateral_straighten", action="store_true",
        help="Enable lateral (LR) drift correction as a second-pass step after the main "
             "straightening. Detects the per-slice LR centroid of vertebra voxels, fits a "
             "smooth drift curve (--lateral_straighten_smooth_mm), and shifts each slice so "
             "the spine stays centred. Recommended for spines with scoliotic lateral curvature."
    )
    lateral_group.add_argument(
        "--lateral_straighten_smooth_mm", type=float, default=20.0,
        help="Gaussian smoothing (mm) applied to the detected LR centroid curve before "
             "computing the per-slice correction shifts. Larger values produce a slower, "
             "more gradual correction. Default: 20 mm."
    )

    args = parser.parse_args(argv)
    args.argv = list(sys.argv)
    args.command = shlex.join(sys.argv)

    hu_window = args.hu_window if args.hu_window is not None else (-300.0, 900.0)
    wmin, wmax = float(hu_window[0]), float(hu_window[1])
    if wmax <= wmin:
        raise SystemExit(f"Invalid --hu-window range: min={wmin}, max={wmax}. Expected max > min.")
    if int(args.aoi_padding) < 0:
        raise SystemExit(f"Invalid --aoi_padding {args.aoi_padding}. Expected a non-negative integer.")
    if int(args.num_workers) < 0:
        raise SystemExit(f"Invalid --num_workers {args.num_workers}. Expected a non-negative integer.")

    patient_map = None
    cases = None

    if args.auto_from_seg:
        logger.warning(
            "--auto_from_seg processes every segmentation label and does not use "
            "--json-path to restrict the vertebra set."
        )
        cases = list(discover_cases_in_directory(args.data_dir))
    else:
        if not os.path.exists(args.json_path):
            raise SystemExit("JSON file not found: " + args.json_path)
        patient_map = build_patient_vertebrae_map(args.json_path)

    output_folders = ["CT", "label", "mask_2d"]
    if args.save_windowed_hu_ct:
        output_folders.append("CT_windowed_hu")

    for folder_name in output_folders:
        os.makedirs(os.path.join(args.output_dir, folder_name), exist_ok=True)

    fix_curve_direction = (not args.no_fix_curve_direction)

    if args.auto_from_seg:
        # Auto-discover CT + segmentation pairs and process all labels present in each segmentation.
        work_items = [(pid, None, ct, seg, js) for (pid, ct, seg, js) in cases]
    else:
        work_items = [(pid, vids, None, None, None) for pid, vids in patient_map.items()]

    if args.report_only:
        print("\n============================================================")
        print("          STRAIGHTENING PIPELINE REPORT (CONSOLE ONLY)")
        print("============================================================")
        print(f"Data Directory  : {args.data_dir}")
        print(f"JSON path       : {args.json_path if not args.auto_from_seg else 'auto-discovered'}")
        print(f"Cases Found     : {len(work_items)}")
        
        # We can compile a small summary of labels
        all_labels = []
        if patient_map:
            for pid, vids in patient_map.items():
                if vids:
                    all_labels.extend(vids)
        print(f"Total Vertebrae : {len(all_labels) if all_labels else 'unknown (needs segmentation loading)'}")
        print(f"Output Directory: {args.output_dir}")
        print("============================================================\n")
        return

    if args.dry_run:
        print("\n============================================================")
        print("                 STRAIGHTENING PIPELINE DRY RUN")
        print("============================================================")
        print(f"Would process {len(work_items)} cases → {args.output_dir}")
        for idx, item in enumerate(work_items[:10]):
            pid = item[0]
            vids = item[1]
            print(f"  [Plan] Case: {pid} | Vertebrae: {vids if vids else 'auto-detect'}")
        if len(work_items) > 10:
            print(f"  ... and {len(work_items) - 10} more cases.")
        print("============================================================\n")
        return

    # Log start of processing
    logger.info(f"Processing {len(work_items)} cases → {args.output_dir}")
    num_workers, num_workers_reason = resolve_num_workers(
        args.num_workers,
        total_items=len(work_items),
        interp_backend=args.interp_backend,
        gpu_device=args.gpu_device,
    )
    args.effective_num_workers = int(num_workers)
    if num_workers_reason.startswith("gpu"):
        logger.warning(f"  --num_workers {args.num_workers} requested, but {num_workers_reason}.")
    if args.verbose:
        logger.info(f"  Data directory: {args.data_dir}")
        logger.info(f"  Straight shape (AP x LR): {args.straight_shape}")
        logger.info(f"  Crop size (T x AP x LR): {args.crop_size}")
        logger.info(f"  AOI padding (AP/LR voxels): {args.aoi_padding}")
        logger.info(f"  AOI recenter: {args.aoi_recenter}")
        logger.info(f"  Step size (mm): {args.step_mm}")
        logger.info(f"  Interp backend: {args.interp_backend} (gpu_device={args.gpu_device})")
        logger.info(f"  Slice batch size: {args.slice_batch_size}")
        logger.info(f"  Num workers: {num_workers} ({num_workers_reason})")
        logger.info(f"  Save extra windowed HU CT: {args.save_windowed_hu_ct}")
        logger.info(f"  Basis mode: {args.basis_mode}")
        logger.info(f"  Save mode: {args.save_mode}")
        if args.safe_mode:
            logger.info(
                f"  Safe mode: ENABLED "
                f"(curve_anchor_mode={args.curve_anchor_mode}, curve_smooth_mm={args.curve_smooth_mm}, "
                f"problematic_action={args.problematic_action or 'auto'})"
            )
        if args.smart_crop:
            logger.info("  Smart crop: ENABLED")
        if args.clean_boundary_labels:
            logger.info(f"  Boundary label cleaning: ENABLED (ratio={args.boundary_label_ratio})")
        if args.clean_fragments:
            logger.info(f"  Fragment cleaning: ENABLED (size_ratio={args.fragment_size_ratio})")
            logger.info(
                f"  Spillover cleaning: min_vox={args.fragment_spill_min_voxels}, "
                f"global_ratio={args.fragment_spill_global_ratio}, "
                f"edge_margin_t={args.fragment_spill_edge_margin_t}"
            )

    tracker = ProgressTracker(len(work_items), desc="Items") if not args.verbose else None

    processed = 0
    case_reports: List[Dict[str, Any]] = []

    # While the progress bar is active, suppress console logging so it stays clean.
    # All warnings/errors still go to the log file. We report skips/errors after.
    import logging as _logging
    _console_handlers = []
    if tracker:
        for _h in _logging.getLogger().handlers:
            if isinstance(_h, _logging.StreamHandler) and getattr(_h, 'stream', None) in (sys.stdout, sys.stderr):
                _console_handlers.append(_h)
                _h.setLevel(_logging.CRITICAL)

    if num_workers <= 1:
        for work_item in work_items:
            processed_delta, report = _process_work_item(work_item, args, wmin, wmax, fix_curve_direction)
            case_reports.append(report)
            processed += int(processed_delta)
            if tracker:
                tracker.update()
    else:
        indexed_reports: Dict[int, Dict[str, Any]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(_process_work_item, work_item, args, wmin, wmax, fix_curve_direction): idx
                for idx, work_item in enumerate(work_items)
            }
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                try:
                    processed_delta, report = future.result()
                except Exception as e:
                    pid = work_items[idx][0]
                    logger.error(f"Error processing {pid}: {e}")
                    processed_delta = 0
                    report = {
                        "case_id": pid,
                        "status": "error",
                        "error": str(e),
                        "case_issues": [{"code": "worker_exception", "severity": "fatal", "detail": str(e)}],
                        "counts": {"requested": 0, "saved": 0, "skipped": 0},
                        "labels": [],
                    }
                indexed_reports[idx] = report
                processed += int(processed_delta)
                if tracker:
                    tracker.update()
        case_reports = [indexed_reports[idx] for idx in range(len(work_items))]

    # Restore console logging
    if tracker:
        for _h in _console_handlers:
            _h.setLevel(_logging.NOTSET)

    summary = build_processing_summary(args, case_reports, len(work_items))
    summary_json, summary_txt = write_processing_summary(args.output_dir, summary)
    status_counts = summary.get("status_counts", {})

    logger.info(
        f"Done. processed={processed} status_counts={status_counts} / {len(work_items)} total"
    )
    logger.info(f"Summary JSON: {summary_json}")
    logger.info(f"Summary TXT:  {summary_txt}")
    if summary.get("problematic_cases"):
        logger.warning(f"Problematic cases: {', '.join(summary['problematic_cases'])}")


if __name__ == "__main__":
    main()
