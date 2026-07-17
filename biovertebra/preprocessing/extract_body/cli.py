from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .pipeline import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_TS_CMD,
    SubjectResult,
    find_subject_jobs,
    load_default_license_number,
    process_jobs,
    resolve_run_base_dir,
    resolve_totalsegmentator_command,
    validate_jobs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create vertebral-body-only segmentations from existing multi-label vertebra masks "
            "that include posterior elements."
        )
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        dest="input_root",
        type=Path,
        default=Path.cwd(),
        help="Dataset root containing subject folders. Ignored when --input-seg is used.",
    )
    parser.add_argument(
        "--input-seg",
        type=Path,
        default=None,
        help="Optional single segmentation file to process instead of scanning --input-root.",
    )
    parser.add_argument(
        "--input-ct",
        type=Path,
        default=None,
        help="Optional CT path for --input-seg, used by --method totalseg_guided and mirrored output copy.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        dest="output_root",
        type=Path,
        default=None,
        help=(
            "Output root for mirrored_dataset mode. "
            "In sibling_file mode, this is used only as the base directory for reports and _totalseg_home. "
            "Default: <input-root>/BODY_ONLY_FROM_LABELS or <input-seg-parent>/BODY_ONLY_FROM_LABELS"
        ),
    )
    parser.add_argument(
        "--output-mode",
        choices=["mirrored_dataset", "sibling_file"],
        default="mirrored_dataset",
        help=(
            "Output strategy. "
            "'mirrored_dataset' recreates the subject-folder structure in a new root. "
            "'sibling_file' writes the output segmentation next to the input with a new postfix."
        ),
    )
    parser.add_argument(
        "--output-postfix",
        default="_clean",
        help="Filename postfix for sibling_file mode. Default: _clean",
    )
    parser.add_argument(
        "--seg-suffix",
        default="_seg.nii.gz",
        help="Segmentation filename suffix inside each subject directory. Default: _seg.nii.gz",
    )
    parser.add_argument(
        "--copy-ct",
        action="store_true",
        default=True,
        help="Copy the CT volume into the output subject folder. Enabled by default.",
    )
    parser.add_argument(
        "--no-copy-ct",
        action="store_true",
        help="Do not copy the CT volume into the output subject folder.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output folders.")
    parser.add_argument("--dry-run", action="store_true", help="List planned work without generating outputs.")
    parser.add_argument(
        "--report-only",
        "--report",
        action="store_true",
        help="Scan directories and print a summary report of subject jobs without execution.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help=(
            "Number of parallel subject workers. Default: 1. "
            "Increase for faster CPU-only cleanup/heuristic processing; keep low for TotalSegmentator runs "
            "unless you have enough CPU/GPU memory."
        ),
    )
    parser.add_argument(
        "--method",
        choices=["cleanup_only", "totalseg_guided", "heuristic"],
        default="heuristic",
        help=(
            "Extraction method. "
            "'cleanup_only' only removes small leftover fragments from the existing segmentation. "
            "'totalseg_guided' uses TotalSegmentator vertebrae_body plus the existing labels. "
            "'heuristic' uses only the segmentation geometry."
        ),
    )
    parser.add_argument(
        "--totalsegmentator-cmd",
        default=DEFAULT_TS_CMD,
        help=f"TotalSegmentator command. Default: {DEFAULT_TS_CMD}",
    )
    parser.add_argument(
        "--license-number",
        default=None,
        help="Optional TotalSegmentator license number. If omitted, the script tries the default user config.",
    )
    parser.add_argument(
        "--max-fill-distance-mm",
        type=float,
        default=6.0,
        help=(
            "Maximum distance in mm used to keep/fill the TotalSegmentator body region from existing labels. "
            "Used only with --method totalseg_guided."
        ),
    )
    parser.add_argument(
        "--min-direct-body-coverage",
        type=float,
        default=0.80,
        help=(
            "Minimum direct overlap between the TotalSegmentator body mask and the original labeled segmentation "
            "before nearest-label filling. Used only with --method totalseg_guided."
        ),
    )
    parser.add_argument(
        "--min-anterior-fraction",
        type=float,
        default=0.25,
        help="Minimum anterior-side voxel fraction required when selecting the body cut. Default: 0.25",
    )
    parser.add_argument(
        "--min-posterior-fraction",
        type=float,
        default=0.15,
        help="Minimum posterior-side voxel fraction required when selecting the body cut. Default: 0.15",
    )
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma for the anterior-posterior occupancy profile. Default: 1.0",
    )
    parser.add_argument(
        "--si-bin-size-mm",
        type=float,
        default=2.0,
        help="Local superior-inferior slab size in mm for the heuristic method. Default: 2.0",
    )
    parser.add_argument(
        "--fallback-anterior-percentile",
        type=float,
        default=35.0,
        help="Fallback anterior percentile used when no clear pedicle cut is found. Default: 35.0",
    )
    parser.add_argument(
        "--min-retained-ratio",
        type=float,
        default=0.35,
        help="Fail a subject if too little of the original segmentation is retained. Default: 0.35",
    )
    parser.add_argument(
        "--qa-min-label-retained-ratio",
        type=float,
        default=0.20,
        help=(
            "Report QA warning for any original label retaining less than this fraction of its voxels. "
            "This does not fail the subject. Default: 0.20"
        ),
    )
    parser.add_argument(
        "--cleanup-mode",
        choices=["off", "robust"],
        default="robust",
        help=(
            "Optional cleanup after body extraction. "
            "'robust' removes only small disconnected leftovers per vertebra label. "
            "Default: robust"
        ),
    )
    parser.add_argument(
        "--cleanup-min-near-fragment-mm3",
        type=float,
        default=150.0,
        help=(
            "Minimum fragment volume in mm^3 to preserve a non-main disconnected fragment "
            "when it is close to the main vertebral body. Default: 150.0"
        ),
    )
    parser.add_argument(
        "--cleanup-min-large-fragment-ratio",
        type=float,
        default=0.08,
        help=(
            "Minimum size ratio versus the main component required to preserve a large "
            "disconnected fragment automatically. Default: 0.08"
        ),
    )
    parser.add_argument(
        "--cleanup-max-gap-mm",
        type=float,
        default=2.5,
        help=(
            "Maximum physical gap in mm for preserving a non-main disconnected fragment "
            "as a plausible nearby body fragment. Default: 2.5"
        ),
    )
    return parser.parse_args(argv)


def write_reports(report_dir: Path, results: Iterable[SubjectResult], args: argparse.Namespace) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    results = list(results)

    csv_path = report_dir / "body_only_from_labels_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject_id",
                "status",
                "source_seg",
                "output_seg",
                "elapsed_seconds",
                "retained_voxel_ratio",
                "direct_body_coverage",
                "cleanup_removed_voxels",
                "original_voxels",
                "output_voxels",
                "input_label_count",
                "output_label_count",
                "dropped_labels",
                "low_retained_labels",
                "min_label_retained_ratio",
                "median_label_retained_ratio",
                "max_label_retained_ratio",
                "qa_status",
                "message",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_root": str(args.input_root),
        "input_seg": None if args.input_seg is None else str(args.input_seg),
        "input_ct": None if args.input_ct is None else str(args.input_ct),
        "output_root": str(args.output_root),
        "output_mode": args.output_mode,
        "output_postfix": args.output_postfix,
        "copy_ct": args.copy_ct,
        "method": args.method,
        "dry_run": args.dry_run,
        "overwrite": args.overwrite,
        "max_fill_distance_mm": args.max_fill_distance_mm,
        "min_direct_body_coverage": args.min_direct_body_coverage,
        "min_anterior_fraction": args.min_anterior_fraction,
        "min_posterior_fraction": args.min_posterior_fraction,
        "gaussian_sigma": args.gaussian_sigma,
        "si_bin_size_mm": args.si_bin_size_mm,
        "fallback_anterior_percentile": args.fallback_anterior_percentile,
        "min_retained_ratio": args.min_retained_ratio,
        "qa_min_label_retained_ratio": args.qa_min_label_retained_ratio,
        "cleanup_mode": args.cleanup_mode,
        "cleanup_min_near_fragment_mm3": args.cleanup_min_near_fragment_mm3,
        "cleanup_min_large_fragment_ratio": args.cleanup_min_large_fragment_ratio,
        "cleanup_max_gap_mm": args.cleanup_max_gap_mm,
        "counts": {
            "total": len(results),
            "success": sum(1 for result in results if result.status == "success"),
            "skipped": sum(1 for result in results if result.status == "skipped"),
            "dry_run": sum(1 for result in results if result.status == "dry_run"),
            "error": sum(1 for result in results if result.status == "error"),
            "qa_warning": sum(1 for result in results if result.qa_status == "warning"),
        },
        "results": [asdict(result) for result in results],
    }
    json_path = report_dir / "body_only_from_labels_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def print_console_summary(results: list[SubjectResult], output_root: Path, output_mode: str) -> None:
    success_count = sum(1 for result in results if result.status == "success")
    skipped_count = sum(1 for result in results if result.status == "skipped")
    dry_run_count = sum(1 for result in results if result.status == "dry_run")
    error_count = sum(1 for result in results if result.status == "error")
    qa_warning_count = sum(1 for result in results if result.qa_status == "warning")
    label = "Output root" if output_mode == "mirrored_dataset" else "Run/report root"
    print(f"{label}: {output_root}")
    print(
        "Summary: "
        f"{success_count} success, "
        f"{skipped_count} skipped, "
        f"{dry_run_count} dry-run, "
        f"{error_count} error, "
        f"{qa_warning_count} QA warning."
    )
    if qa_warning_count:
        print("QA warning subjects:")
        for result in results:
            if result.qa_status == "warning":
                details = []
                if result.dropped_labels:
                    details.append(f"dropped labels {result.dropped_labels}")
                if result.low_retained_labels:
                    details.append(f"low retained labels {result.low_retained_labels}")
                print(f"  - {result.subject_id}: {'; '.join(details)}")
    if error_count:
        print("Failed subjects:")
        for result in results:
            if result.status == "error":
                print(f"  - {result.subject_id}: {result.message}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_workers < 1:
        print(f"Invalid --num-workers {args.num_workers}. Expected an integer >= 1.")
        return 1
    args.input_root = args.input_root.resolve()
    if args.input_seg is not None:
        args.input_seg = args.input_seg.resolve()
        if not args.input_seg.exists():
            print(f"Input segmentation not found: {args.input_seg}")
            return 1
    if args.input_ct is not None:
        args.input_ct = args.input_ct.resolve()
        if not args.input_ct.exists():
            print(f"Input CT not found: {args.input_ct}")
            return 1

    args.output_root = resolve_run_base_dir(args)
    args.copy_ct = args.copy_ct and not args.no_copy_ct and args.output_mode == "mirrored_dataset"

    if args.method == "totalseg_guided":
        if not args.license_number:
            args.license_number = load_default_license_number()
        try:
            args.totalsegmentator_cmd = resolve_totalsegmentator_command(args.totalsegmentator_cmd)
        except FileNotFoundError as exc:
            print(str(exc))
            return 1

    jobs = find_subject_jobs(
        input_root=args.input_root,
        output_root=args.output_root,
        seg_suffix=args.seg_suffix,
        output_mode=args.output_mode,
        output_postfix=args.output_postfix,
        input_seg=args.input_seg,
        input_ct=args.input_ct,
    )
    if not jobs:
        if args.input_seg is not None:
            print(f"No job could be created for input segmentation: {args.input_seg}")
        else:
            print(f"No subject segmentations matching *{args.seg_suffix} found under {args.input_root}")
        return 1
    try:
        validate_jobs(jobs)
    except ValueError as exc:
        print(str(exc))
        return 1

    if args.report_only:
        print("\n============================================================")
        print("            BIOVERTEBRA BODY EXTRACTION REPORT")
        print("============================================================")
        print(f"Dataset Root    : {args.input_root}")
        print(f"Output Mode     : {args.output_mode}")
        print(f"Total Jobs Found: {len(jobs)}")
        for i, job in enumerate(jobs[:10]):
            print(f"  - Job {i+1}: Subject ID {job.subject_id} (CT: {job.ct_path.name if job.ct_path else 'None'}, Seg: {job.seg_path.name})")
        if len(jobs) > 10:
            print(f"  ... and {len(jobs) - 10} more.")
        print("============================================================\n")
        return 0

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.totalseg_home_dir = (args.output_root / "_totalseg_home").resolve()
    args.totalseg_home_dir.mkdir(parents=True, exist_ok=True)
    if args.method == "totalseg_guided" and args.num_workers > 1:
        print(
            "Warning: --method totalseg_guided with multiple workers can be CPU/GPU-memory heavy. "
            "Reduce --num-workers if TotalSegmentator fails or slows down."
        )
    results = process_jobs(jobs, args)
    report_dir = args.output_root / DEFAULT_REPORT_DIRNAME
    write_reports(report_dir=report_dir, results=results, args=args)
    print_console_summary(results=results, output_root=args.output_root, output_mode=args.output_mode)
    return 0 if all(result.status != "error" for result in results) else 2


if __name__ == "__main__":
    import sys
    sys.exit(main())
