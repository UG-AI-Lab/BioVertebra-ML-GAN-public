# coding: utf-8

"""
QA - Voxel Spacing & Resolution Filter
--------------------------------------
Ported from myutils/filter_low_resolution_niftis.py.
Flags and filters out scans with bad voxel resolutions or high slice anisotropy.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib

# local

import logging
logger = logging.getLogger(__name__)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_: object):
        return iterable

DEFAULT_REPORT_DIRNAME = "_resolution_filter_reports"
DEFAULT_CT_SUFFIXES = (".nii.gz", ".nii")


@dataclass
class CaseRecord:
    subject_id: str
    layout: str
    ct_path: Path
    seg_path: Path | None
    relative_ct_path: Path
    shape: tuple[int, int, int] | None
    spacing_mm: tuple[float, float, float] | None
    max_spacing_mm: float | None
    min_spacing_mm: float | None
    anisotropy_ratio: float | None
    status: str
    reason: str


@dataclass
class ActionResult:
    subject_id: str
    status: str
    action: str
    source_ct: str
    source_seg: str
    target_ct: str
    target_seg: str
    message: str


def strip_nifti_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def is_nifti(path: Path) -> bool:
    return path.name.endswith(DEFAULT_CT_SUFFIXES)


def paired_seg_path(ct_path: Path, seg_suffix: str) -> Path:
    return ct_path.with_name(f"{strip_nifti_suffix(ct_path)}{seg_suffix}")


def is_segmentation_file(path: Path, seg_suffix: str) -> bool:
    return path.name.endswith(seg_suffix)


def iter_candidate_ct_paths(input_root: Path, layout: str, seg_suffix: str) -> list[tuple[Path, str]]:
    candidates: list[tuple[Path, str]] = []

    if layout in {"auto", "flat"}:
        for path in sorted(input_root.iterdir()):
            if path.is_file() and is_nifti(path) and not is_segmentation_file(path, seg_suffix):
                candidates.append((path, "flat"))

    if layout in {"auto", "subject_dirs"}:
        for subject_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
            if subject_dir.name.startswith("."):
                continue
            subject_id = subject_dir.name
            possible_paths = [
                subject_dir / f"{subject_id}.nii.gz",
                subject_dir / f"{subject_id}.nii",
            ]
            ct_path = next((path for path in possible_paths if path.exists()), None)
            if ct_path is not None and not is_segmentation_file(ct_path, seg_suffix):
                candidates.append((ct_path, "subject_dirs"))

    if layout == "recursive":
        for path in sorted(input_root.rglob("*")):
            if path.is_file() and is_nifti(path) and not is_segmentation_file(path, seg_suffix):
                candidates.append((path, "recursive"))

    seen: set[Path] = set()
    unique_candidates: list[tuple[Path, str]] = []
    for path, detected_layout in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_candidates.append((path, detected_layout))
    return unique_candidates


def scan_case(input_root: Path, ct_path: Path, layout: str, args: argparse.Namespace) -> CaseRecord:
    subject_id = strip_nifti_suffix(ct_path)
    seg_path = paired_seg_path(ct_path, args.seg_suffix)
    if not seg_path.exists():
        seg_path = None

    try:
        img = nib.load(str(ct_path))
        shape = tuple(int(value) for value in img.shape[:3])
        spacing = tuple(float(value) for value in img.header.get_zooms()[:3])
        max_spacing = max(spacing)
        min_spacing = min(spacing)
        anisotropy_ratio = max_spacing / min_spacing if min_spacing > 0 else None
    except Exception as exc:
        return CaseRecord(
            subject_id=subject_id,
            layout=layout,
            ct_path=ct_path,
            seg_path=seg_path,
            relative_ct_path=ct_path.relative_to(input_root),
            shape=None,
            spacing_mm=None,
            max_spacing_mm=None,
            min_spacing_mm=None,
            anisotropy_ratio=None,
            status="error",
            reason=str(exc),
        )

    reasons: list[str] = []
    if max_spacing > args.max_any_spacing_mm:
        reasons.append(f"max_spacing {max_spacing:.3f} > {args.max_any_spacing_mm:.3f} mm")
    if args.max_anisotropy_ratio > 0 and anisotropy_ratio is not None:
        if anisotropy_ratio > args.max_anisotropy_ratio:
            reasons.append(f"anisotropy {anisotropy_ratio:.3f} > {args.max_anisotropy_ratio:.3f}")
    if args.min_slices > 0 and min(shape) < args.min_slices:
        reasons.append(f"min_shape_dim {min(shape)} < {args.min_slices}")

    return CaseRecord(
        subject_id=subject_id,
        layout=layout,
        ct_path=ct_path,
        seg_path=seg_path,
        relative_ct_path=ct_path.relative_to(input_root),
        shape=shape,
        spacing_mm=spacing,
        max_spacing_mm=max_spacing,
        min_spacing_mm=min_spacing,
        anisotropy_ratio=anisotropy_ratio,
        status="flagged" if reasons else "ok",
        reason="; ".join(reasons),
    )


def format_tuple(values: tuple[int, int, int] | tuple[float, float, float] | None) -> str:
    if values is None:
        return ""
    return "x".join(f"{value:g}" for value in values)


def write_reports(report_dir: Path, cases: Iterable[CaseRecord], actions: Iterable[ActionResult], args: argparse.Namespace) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    cases = list(cases)
    actions = list(actions)

    csv_path = report_dir / "resolution_filter_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "subject_id",
            "status",
            "reason",
            "layout",
            "ct_path",
            "seg_path",
            "relative_ct_path",
            "shape",
            "spacing_mm",
            "max_spacing_mm",
            "min_spacing_mm",
            "anisotropy_ratio",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "subject_id": case.subject_id,
                    "status": case.status,
                    "reason": case.reason,
                    "layout": case.layout,
                    "ct_path": str(case.ct_path),
                    "seg_path": "" if case.seg_path is None else str(case.seg_path),
                    "relative_ct_path": str(case.relative_ct_path),
                    "shape": format_tuple(case.shape),
                    "spacing_mm": format_tuple(case.spacing_mm),
                    "max_spacing_mm": case.max_spacing_mm,
                    "min_spacing_mm": case.min_spacing_mm,
                    "anisotropy_ratio": case.anisotropy_ratio,
                }
            )

    actions_csv_path = report_dir / "resolution_filter_actions.csv"
    with actions_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject_id",
                "status",
                "action",
                "source_ct",
                "source_seg",
                "target_ct",
                "target_seg",
                "message",
            ],
        )
        writer.writeheader()
        for result in actions:
            writer.writerow(asdict(result))

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_root": str(args.input_root),
        "layout": args.layout,
        "seg_suffix": args.seg_suffix,
        "max_any_spacing_mm": args.max_any_spacing_mm,
        "max_anisotropy_ratio": args.max_anisotropy_ratio,
        "min_slices": args.min_slices,
        "action": args.action,
        "dry_run": args.dry_run,
        "target_root": None if args.target_root is None else str(args.target_root),
        "counts": {
            "total": len(cases),
            "ok": sum(1 for case in cases if case.status == "ok"),
            "flagged": sum(1 for case in cases if case.status == "flagged"),
            "error": sum(1 for case in cases if case.status == "error"),
            "actions_success": sum(1 for result in actions if result.status == "success"),
            "actions_dry_run": sum(1 for result in actions if result.status == "dry_run"),
            "actions_error": sum(1 for result in actions if result.status == "error"),
        },
        "flagged_cases": [asdict(case) for case in cases if case.status == "flagged"],
        "errors": [asdict(case) for case in cases if case.status == "error"],
        "actions": [asdict(result) for result in actions],
    }
    json_path = report_dir / "resolution_filter_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


def target_path_for(source_path: Path, input_root: Path, target_root: Path) -> Path:
    return target_root / source_path.relative_to(input_root)


def copy_or_move_file(source_path: Path, target_path: Path, action: str, overwrite: bool) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        if not overwrite:
            raise FileExistsError(f"Target already exists: {target_path}")
        if target_path.is_dir():
            raise IsADirectoryError(f"Target is a directory: {target_path}")
        target_path.unlink()
    if action == "copy":
        shutil.copy2(source_path, target_path)
    elif action == "move":
        shutil.move(str(source_path), str(target_path))


def apply_action(case: CaseRecord, args: argparse.Namespace) -> ActionResult:
    source_seg = "" if case.seg_path is None else str(case.seg_path)
    target_ct = ""
    target_seg = ""

    if args.action == "report" or args.dry_run or args.report_only:
        return ActionResult(
            subject_id=case.subject_id,
            status="dry_run" if args.dry_run else "success",
            action=args.action,
            source_ct=str(case.ct_path),
            source_seg=source_seg,
            target_ct="",
            target_seg="",
            message="No files changed.",
        )

    try:
        if args.action in {"copy", "move"}:
            if args.target_root is None:
                raise ValueError("--target-root is required for copy/move actions.")
            target_ct_path = target_path_for(case.ct_path, args.input_root, args.target_root)
            target_ct = str(target_ct_path)
            copy_or_move_file(case.ct_path, target_ct_path, args.action, args.overwrite)
            if args.include_seg and case.seg_path is not None:
                target_seg_path = target_path_for(case.seg_path, args.input_root, args.target_root)
                target_seg = str(target_seg_path)
                copy_or_move_file(case.seg_path, target_seg_path, args.action, args.overwrite)
            message = f"{args.action} completed."
        elif args.action == "delete":
            case.ct_path.unlink()
            if args.include_seg and case.seg_path is not None:
                case.seg_path.unlink()
            message = "delete completed."
        else:
            raise ValueError(f"Unsupported action: {args.action}")
        return ActionResult(
            subject_id=case.subject_id,
            status="success",
            action=args.action,
            source_ct=str(case.ct_path),
            source_seg=source_seg,
            target_ct=target_ct,
            target_seg=target_seg,
            message=message,
        )
    except Exception as exc:
        return ActionResult(
            subject_id=case.subject_id,
            status="error",
            action=args.action,
            source_ct=str(case.ct_path),
            source_seg=source_seg,
            target_ct=target_ct,
            target_seg=target_seg,
            message=str(exc),
        )


def resolve_report_dir(args: argparse.Namespace) -> Path:
    if args.report_root is not None:
        return args.report_root.resolve()
    if args.action in {"copy", "move"} and args.target_root is not None:
        return (args.target_root / DEFAULT_REPORT_DIRNAME).resolve()
    return (args.input_root / DEFAULT_REPORT_DIRNAME).resolve()


def check_voxel_resolution(
    input_root: Path,
    layout: str = "auto",
    seg_suffix: str = "_seg.nii.gz",
    max_any_spacing_mm: float = 3.0,
    max_anisotropy_ratio: float = 4.0,
    min_slices: int = 0,
) -> list[CaseRecord]:
    class DummyArgs:
        def __init__(self):
            self.seg_suffix = seg_suffix
            self.max_any_spacing_mm = max_any_spacing_mm
            self.max_anisotropy_ratio = max_anisotropy_ratio
            self.min_slices = min_slices
    dummy = DummyArgs()
    candidates = iter_candidate_ct_paths(input_root, layout, seg_suffix)
    return [scan_case(input_root, ct_path, detected_layout, dummy) for ct_path, detected_layout in candidates]


def main() -> int:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(
        description="Find CT NIfTI cases with poor voxel spacing."
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        dest="input_root",
        type=Path,
        required=True,
        help="Root containing CT files directly or subject subfolders.",
    )
    parser.add_argument(
        "--layout",
        choices=["auto", "flat", "subject_dirs", "recursive"],
        default="auto",
    )
    parser.add_argument(
        "--seg-suffix",
        default="_seg.nii.gz",
    )
    parser.add_argument(
        "--max-any-spacing-mm",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--max-anisotropy-ratio",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--min-slices",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--action",
        choices=["report", "copy", "move", "delete"],
        default="report",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        "--target-root",
        dest="target_root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--include-seg",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-include-seg",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
    )
    parser.add_argument(
        "--report-only", "--report",
        action="store_true",
        help="Display scan details and report on console only.",
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    args.input_root = args.input_root.resolve()
    if not args.input_root.exists():
        logger.error(f"Input root not found: {args.input_root}")
        return 1
    args.include_seg = args.include_seg and not args.no_include_seg
    if args.target_root is not None:
        args.target_root = args.target_root.resolve()
    if args.action in {"copy", "move"} and args.target_root is None:
        logger.error("--target-root is required for --action copy or --action move.")
        return 1

    candidates = iter_candidate_ct_paths(args.input_root, args.layout, args.seg_suffix)
    cases = [
        scan_case(args.input_root, ct_path, detected_layout, args)
        for ct_path, detected_layout in tqdm(candidates, desc="Scanning NIfTI headers", unit="case")
    ]
    flagged_cases = [case for case in cases if case.status == "flagged"]

    if args.report_only:
        print("\n============================================================")
        print("                 RESOLUTION AUDIT REPORT")
        print("============================================================")
        print(f"Input Directory  : {args.input_root}")
        print(f"Total Scanned    : {len(cases)}")
        print(f"Flagged Cases    : {len(flagged_cases)}")
        print(f"Read Errors      : {sum(1 for c in cases if c.status == 'error')}")
        print("============================================================\n")
        return 0

    actions = [
        apply_action(case, args)
        for case in tqdm(flagged_cases, desc=f"{args.action}: flagged cases", unit="case")
    ]

    report_dir = resolve_report_dir(args)
    write_reports(report_dir=report_dir, cases=cases, actions=actions, args=args)

    logger.info(f"Report dir: {report_dir}")
    logger.info(
        "Summary: "
        f"{len(cases)} scanned, "
        f"{len(flagged_cases)} flagged, "
        f"{sum(1 for case in cases if case.status == 'error')} read errors."
    )
    return 0 if all(case.status != "error" for case in cases) and all(result.status != "error" for result in actions) else 2


if __name__ == "__main__":
    raise SystemExit(main())
