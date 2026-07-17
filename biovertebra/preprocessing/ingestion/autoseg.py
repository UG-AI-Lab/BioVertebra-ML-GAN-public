# coding: utf-8

"""
Ingestion - TotalSegmentator Auto-Segmentation
----------------------------------------------
Ported from myutils/build_new_ct_seg.py.
Creates a NEW_CT_SEG dataset by copying each CT volume and generating a new TotalSegmentator vertebra multilabel segmentation.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

# local

import logging
logger = logging.getLogger(__name__)

try:
    from tqdm.auto import tqdm as tqdm_factory
except ImportError:  # pragma: no cover
    tqdm_factory = None

DEFAULT_TASK = "vertebrae_body"
DEFAULT_OUTPUT_ROOT = "NEW_CT_SEG"
DEFAULT_REPORT_DIRNAME = "_reports"
DEFAULT_TS_CMD = "TotalSegmentator"
FAST_UNSUPPORTED_TASKS = {"vertebrae_body"}
LICENSE_REQUIRED_TASKS = {"vertebrae_body"}
VERTEBRAE_BODY_MASK_NAME = "vertebrae_body.nii.gz"
DEFAULT_OUTPUT_LABEL_MODE = "binary"
DEFAULT_MIN_DIRECT_COVERAGE = 0.90
COMPLETED_SUBJECT_STATUSES = {"success", "skipped"}
DEFAULT_VERTEBRA_ROIS = [
    "vertebrae_S1",
    "vertebrae_L5",
    "vertebrae_L4",
    "vertebrae_L3",
    "vertebrae_L2",
    "vertebrae_L1",
    "vertebrae_T12",
    "vertebrae_T11",
    "vertebrae_T10",
    "vertebrae_T9",
    "vertebrae_T8",
    "vertebrae_T7",
    "vertebrae_T6",
    "vertebrae_T5",
    "vertebrae_T4",
    "vertebrae_T3",
    "vertebrae_T2",
    "vertebrae_T1",
    "vertebrae_C7",
    "vertebrae_C6",
    "vertebrae_C5",
    "vertebrae_C4",
    "vertebrae_C3",
    "vertebrae_C2",
    "vertebrae_C1",
]
VERSE_LABEL_MAP = {
    "vertebrae_C1": 1,
    "vertebrae_C2": 2,
    "vertebrae_C3": 3,
    "vertebrae_C4": 4,
    "vertebrae_C5": 5,
    "vertebrae_C6": 6,
    "vertebrae_C7": 7,
    "vertebrae_T1": 8,
    "vertebrae_T2": 9,
    "vertebrae_T3": 10,
    "vertebrae_T4": 11,
    "vertebrae_T5": 12,
    "vertebrae_T6": 13,
    "vertebrae_T7": 14,
    "vertebrae_T8": 15,
    "vertebrae_T9": 16,
    "vertebrae_T10": 17,
    "vertebrae_T11": 18,
    "vertebrae_T12": 19,
    "vertebrae_L1": 20,
    "vertebrae_L2": 21,
    "vertebrae_L3": 22,
    "vertebrae_L4": 23,
    "vertebrae_L5": 24,
    "vertebrae_S1": 25,
}


@dataclass
class SubjectJob:
    subject_id: str
    source_dir: Path
    ct_path: Path
    existing_seg_path: Path | None
    output_dir: Path
    output_ct_path: Path
    output_seg_path: Path


@dataclass
class SubjectResult:
    subject_id: str
    status: str
    source_ct: str
    output_ct: str
    output_seg: str
    elapsed_seconds: float
    message: str
    command: str


class NullProgressBar:
    def __init__(self, total: int, desc: str) -> None:
        self.total = total
        self.desc = desc
        self.n = 0

    def update(self, n: int = 1) -> None:
        self.n += n

    def set_postfix(self, **kwargs: int) -> None:
        return

    def write(self, message: str) -> None:
        logger.info(message)

    def close(self) -> None:
        return


class ActiveProcessRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, subprocess.Popen[str]] = {}

    def register(self, subject_id: str, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._entries[subject_id] = process

    def unregister(self, subject_id: str, process: subprocess.Popen[str]) -> None:
        with self._lock:
            current = self._entries.get(subject_id)
            if current is process:
                self._entries.pop(subject_id, None)

    def terminate_all(self) -> list[str]:
        with self._lock:
            subject_ids = list(self._entries.keys())
            for process in self._entries.values():
                try:
                    process.terminate()
                except OSError:
                    pass
            self._entries.clear()
            return subject_ids


def create_progress_bar(total: int, desc: str):
    if tqdm_factory is not None:
        return tqdm_factory(total=total, desc=desc)
    return NullProgressBar(total=total, desc=desc)


def resolve_totalsegmentator_command(raw_command: str) -> str:
    if os.path.isabs(raw_command) and Path(raw_command).exists():
        return raw_command

    resolved = shutil.which(raw_command)
    if resolved:
        return resolved

    python_path = Path(sys.executable).resolve()
    candidate_paths = [
        python_path.parent / "Scripts" / f"{raw_command}.exe",
        python_path.parent / "Scripts" / raw_command,
        python_path.parent / f"{raw_command}.exe",
        python_path.parent / raw_command,
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        f"Could not resolve TotalSegmentator command '{raw_command}'. "
        "Run this script inside the correct environment or pass --totalsegmentator-cmd."
    )


def load_default_license_number() -> str | None:
    config_path = Path.home() / ".totalsegmentator" / "config.json"
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    license_number = config.get("license_number")
    return license_number or None


def load_nifti_array(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(str(path))
    array = np.asanyarray(img.dataobj)
    return array, img


def save_like_reference(array: np.ndarray, reference_img: nib.Nifti1Image, output_path: Path) -> None:
    header = reference_img.header.copy()
    header.set_data_dtype(array.dtype)
    header.set_data_shape(array.shape)
    nib.save(nib.Nifti1Image(array, reference_img.affine, header), str(output_path))


def create_labeled_body_mask(body_mask_path: Path, vertebra_label_dir: Path, output_path: Path) -> tuple[int, int]:
    body_mask, reference_img = load_nifti_array(body_mask_path)
    body_mask = body_mask > 0
    labeled = np.zeros(body_mask.shape, dtype=np.uint16)

    for roi_name in DEFAULT_VERTEBRA_ROIS:
        roi_path = vertebra_label_dir / f"{roi_name}.nii.gz"
        if not roi_path.exists():
            continue
        roi_mask, _ = load_nifti_array(roi_path)
        overlap = body_mask & (roi_mask > 0)
        if not np.any(overlap):
            continue
        labeled[overlap] = VERSE_LABEL_MAP[roi_name]

    covered_voxels = int(np.count_nonzero(labeled))
    total_body_voxels = int(np.count_nonzero(body_mask))

    uncovered = body_mask & (labeled == 0)
    if covered_voxels > 0 and np.any(uncovered):
        _, nearest_indices = distance_transform_edt(labeled == 0, return_indices=True)
        labeled[uncovered] = labeled[tuple(nearest_indices[:, uncovered])]

    save_like_reference(labeled, reference_img, output_path)
    return covered_voxels, total_body_voxels


def find_subject_jobs(input_root: Path, output_root: Path) -> list[SubjectJob]:
    jobs: list[SubjectJob] = []
    if not input_root.exists():
        return jobs
    for subject_dir in sorted(p for p in input_root.iterdir() if p.is_dir()):
        subject_id = subject_dir.name
        ct_path = subject_dir / f"{subject_id}.nii.gz"
        existing_seg_path = subject_dir / f"{subject_id}_seg.nii.gz"
        if not ct_path.exists():
            continue
        output_dir = output_root / subject_id
        jobs.append(
            SubjectJob(
                subject_id=subject_id,
                source_dir=subject_dir,
                ct_path=ct_path,
                existing_seg_path=existing_seg_path if existing_seg_path.exists() else None,
                output_dir=output_dir,
                output_ct_path=output_dir / ct_path.name,
                output_seg_path=output_dir / f"{subject_id}_seg.nii.gz",
            )
        )
    return jobs


def make_skipped_result(job: SubjectJob, message: str) -> SubjectResult:
    return SubjectResult(
        subject_id=job.subject_id,
        status="skipped",
        source_ct=str(job.ct_path),
        output_ct=str(job.output_ct_path),
        output_seg=str(job.output_seg_path),
        elapsed_seconds=0.0,
        message=message,
        command="",
    )


def has_completed_output(job: SubjectJob) -> bool:
    required_paths = [job.output_ct_path, job.output_seg_path]
    for path in required_paths:
        if not path.exists():
            return False
        try:
            if path.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def classify_subject_jobs(jobs: list[SubjectJob], overwrite: bool) -> tuple[list[SubjectJob], list[SubjectJob]]:
    completed_jobs: list[SubjectJob] = []
    pending_jobs: list[SubjectJob] = []
    for job in jobs:
        if has_completed_output(job) and not overwrite:
            completed_jobs.append(job)
        else:
            pending_jobs.append(job)
    return completed_jobs, pending_jobs


def ensure_clean_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def collect_remaining_subject_ids(all_jobs: list[SubjectJob], results: Iterable[SubjectResult]) -> list[str]:
    finished_subject_ids = {result.subject_id for result in results if result.status in COMPLETED_SUBJECT_STATUSES}
    return sorted(job.subject_id for job in all_jobs if job.subject_id not in finished_subject_ids)


def print_preflight_summary(
    all_jobs: list[SubjectJob],
    completed_jobs: list[SubjectJob],
    pending_jobs: list[SubjectJob],
    output_root: Path,
) -> None:
    partial_jobs = [job for job in pending_jobs if job.output_dir.exists()]
    fresh_count = len(pending_jobs) - len(partial_jobs)
    logger.info(f"Output root: {output_root}")
    logger.info(f"Discovered subjects: {len(all_jobs)}")
    logger.info(f"Already finished: {len(completed_jobs)}")
    logger.info(f"Remaining to run: {len(pending_jobs)}")
    if pending_jobs:
        logger.info(f"Pending breakdown: {len(partial_jobs)} incomplete, {fresh_count} fresh.")


def build_ts_command(
    ts_cmd: str,
    task: str,
    roi_subset: list[str] | None,
    input_path: Path,
    output_path: Path,
    multilabel: bool,
    use_fast: bool,
    device: str | None,
    nr_thr_resamp: int | None,
    nr_thr_saving: int | None,
    license_number: str | None,
) -> list[str]:
    command = [
        ts_cmd,
        "-i",
        str(input_path),
        "-o",
        str(output_path),
        "-ta",
        task,
        "-q",
    ]
    if multilabel:
        command.append("--ml")
    if roi_subset:
        command.extend(["-rs", *roi_subset])
    if use_fast:
        command.append("-f")
    if device:
        command.extend(["-d", device])
    if nr_thr_resamp is not None:
        command.extend(["-nr", str(nr_thr_resamp)])
    if nr_thr_saving is not None:
        command.extend(["-ns", str(nr_thr_saving)])
    if license_number:
        command.extend(["-l", license_number])
    return command


def process_subject(
    job: SubjectJob,
    ts_cmd: str,
    task: str,
    roi_subset: list[str] | None,
    output_label_mode: str,
    min_direct_coverage: float,
    use_fast: bool,
    device: str | None,
    nr_thr_resamp: int | None,
    nr_thr_saving: int | None,
    overwrite: bool,
    dry_run: bool,
    totalseg_home_dir: Path,
    license_number: str | None,
    active_process_registry: ActiveProcessRegistry,
) -> SubjectResult:
    started = time.perf_counter()
    command_str = ""
    coverage = None
    try:
        if has_completed_output(job) and not overwrite:
            result = make_skipped_result(
                job,
                message="Output segmentation already exists. Use --overwrite to regenerate.",
            )
            result.elapsed_seconds = round(time.perf_counter() - started, 3)
            return result

        commands: list[list[str]] = []
        if task == "vertebrae_body":
            body_output_dir = job.output_dir / "_ts_raw_body"
            body_output_dir.mkdir(parents=True, exist_ok=True)
            body_command = build_ts_command(
                ts_cmd=ts_cmd,
                task=task,
                roi_subset=None,
                input_path=job.output_ct_path,
                output_path=body_output_dir,
                multilabel=False,
                use_fast=use_fast,
                device=device,
                nr_thr_resamp=nr_thr_resamp,
                nr_thr_saving=nr_thr_saving,
                license_number=license_number,
            )
            commands.append(body_command)
            label_output_dir = None
            if output_label_mode == "vertebra_ids":
                label_output_dir = job.output_dir / "_ts_raw_labels"
                label_output_dir.mkdir(parents=True, exist_ok=True)
                label_command = build_ts_command(
                    ts_cmd=ts_cmd,
                    task="total",
                    roi_subset=list(DEFAULT_VERTEBRA_ROIS),
                    input_path=job.output_ct_path,
                    output_path=label_output_dir,
                    multilabel=False,
                    use_fast=False,
                    device=device,
                    nr_thr_resamp=nr_thr_resamp,
                    nr_thr_saving=nr_thr_saving,
                    license_number=None,
                )
                commands.append(label_command)
        else:
            body_output_dir = None
            label_output_dir = None
            final_command = build_ts_command(
                ts_cmd=ts_cmd,
                task=task,
                roi_subset=roi_subset,
                input_path=job.output_ct_path,
                output_path=job.output_seg_path,
                multilabel=True,
                use_fast=use_fast,
                device=device,
                nr_thr_resamp=nr_thr_resamp,
                nr_thr_saving=nr_thr_saving,
                license_number=license_number,
            )
            commands.append(final_command)
        command_str = " && ".join(subprocess.list2cmdline(command) for command in commands)

        if dry_run:
            return SubjectResult(
                subject_id=job.subject_id,
                status="dry_run",
                source_ct=str(job.ct_path),
                output_ct=str(job.output_ct_path),
                output_seg=str(job.output_seg_path),
                elapsed_seconds=round(time.perf_counter() - started, 3),
                message="Dry run only. No segmentation executed.",
                command=command_str,
            )

        ensure_clean_output_dir(job.output_dir)
        shutil.copy2(job.ct_path, job.output_ct_path)

        for command in commands:
            completed = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={
                    **os.environ,
                    "TOTALSEG_HOME_DIR": str(totalseg_home_dir),
                },
            )
            active_process_registry.register(job.subject_id, completed)
            try:
                stdout, stderr = completed.communicate()
            finally:
                active_process_registry.unregister(job.subject_id, completed)
            if completed.returncode != 0:
                stderr = (stderr or stdout or "").strip()
                raise RuntimeError(stderr or f"TotalSegmentator failed with exit code {completed.returncode}.")

        if task == "vertebrae_body":
            vertebrae_body_mask = body_output_dir / VERTEBRAE_BODY_MASK_NAME
            if not vertebrae_body_mask.exists():
                raise FileNotFoundError(
                    f"TotalSegmentator completed but did not create {vertebrae_body_mask}"
                )
            if output_label_mode == "vertebra_ids":
                if label_output_dir is None:
                    raise RuntimeError("Internal error: missing vertebra label output directory.")
                covered_voxels, total_body_voxels = create_labeled_body_mask(
                    body_mask_path=vertebrae_body_mask,
                    vertebra_label_dir=label_output_dir,
                    output_path=job.output_seg_path,
                )
                coverage = covered_voxels / total_body_voxels if total_body_voxels else 0.0
                if coverage < min_direct_coverage:
                    raise RuntimeError(
                        f"Labeled body coverage too low for {job.subject_id}: "
                        f"{covered_voxels}/{total_body_voxels} voxels ({coverage:.2%})."
                    )
            else:
                shutil.copy2(vertebrae_body_mask, job.output_seg_path)
            shutil.rmtree(body_output_dir, ignore_errors=True)
            if label_output_dir is not None:
                shutil.rmtree(label_output_dir, ignore_errors=True)
        elif not job.output_seg_path.exists():
            raise FileNotFoundError(
                f"TotalSegmentator completed but output file was not created: {job.output_seg_path}"
            )

        message = "Segmentation generated successfully."
        if task == "vertebrae_body":
            if output_label_mode == "vertebra_ids":
                message = (
                    "Body-only vertebra mask generated successfully with vertebra IDs; "
                    f"intervertebral discs excluded. Coverage: {coverage:.2%}."
                )
            else:
                message = "Body-only vertebra mask generated successfully; intervertebral discs excluded."
        if job.existing_seg_path is None:
            message += " Original _seg.nii.gz was not present in source folder."
        return SubjectResult(
            subject_id=job.subject_id,
            status="success",
            source_ct=str(job.ct_path),
            output_ct=str(job.output_ct_path),
            output_seg=str(job.output_seg_path),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            message=message,
            command=command_str,
        )
    except Exception as exc:
        return SubjectResult(
            subject_id=job.subject_id,
            status="error",
            source_ct=str(job.ct_path),
            output_ct=str(job.output_ct_path),
            output_seg=str(job.output_seg_path),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            message=str(exc),
            command=command_str,
        )


def build_status_counts(results: Iterable[SubjectResult]) -> dict[str, int]:
    results = list(results)
    return {
        "total": len(results),
        "success": sum(1 for r in results if r.status == "success"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "dry_run": sum(1 for r in results if r.status == "dry_run"),
        "error": sum(1 for r in results if r.status == "error"),
    }


def write_reports(
    report_dir: Path,
    results: Iterable[SubjectResult],
    args: argparse.Namespace,
    all_jobs: list[SubjectJob],
    queued_jobs: list[SubjectJob],
    interrupted: bool = False,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    results = sorted(results, key=lambda result: result.subject_id)
    counts = build_status_counts(results)
    remaining_subject_ids = collect_remaining_subject_ids(all_jobs, results)

    # Save run settings
    try:
        report_dir.joinpath("run_settings.json").write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "input_root": str(args.input_root),
                    "output_root": str(args.output_root),
                    "task": args.task,
                    "roi_subset": args.roi_subset,
                    "totalsegmentator_cmd": args.totalsegmentator_cmd,
                    "output_label_mode": args.output_label_mode,
                    "min_direct_coverage": args.min_direct_coverage,
                    "workers": args.workers,
                    "device": args.device,
                    "fast": args.fast,
                    "nr_thr_resamp": args.nr_thr_resamp,
                    "nr_thr_saving": args.nr_thr_saving,
                    "overwrite": args.overwrite,
                    "dry_run": args.dry_run,
                    "totalseg_home_dir": str(args.totalseg_home_dir),
                    "interrupted": interrupted,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass

    # Save CSV reports
    try:
        with open(report_dir / "subjects.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "subject_id",
                    "status",
                    "source_ct",
                    "output_ct",
                    "output_seg",
                    "elapsed_seconds",
                    "message",
                    "command",
                ]
            )
            for res in results:
                writer.writerow(
                    [
                        res.subject_id,
                        res.status,
                        res.source_ct,
                        res.output_ct,
                        res.output_seg,
                        f"{res.elapsed_seconds:.3f}",
                        res.message,
                        res.command,
                    ]
                )
    except Exception:
        pass

    try:
        report_dir.joinpath("status.json").write_text(
            json.dumps(
                {
                    "counts": counts,
                    "interrupted": interrupted,
                    "remaining_subject_ids": remaining_subject_ids,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def print_console_summary(results: list[SubjectResult], output_root: Path, all_jobs: list[SubjectJob]) -> None:
    counts = build_status_counts(results)
    remaining_subject_ids = collect_remaining_subject_ids(all_jobs, results)

    print("\n" + "=" * 60)
    print("                AUTO-SEGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Output root: {output_root}")
    print(f"Total subjects: {counts['total']}")
    print(f"  - Success:    {counts['success']}")
    print(f"  - Skipped:    {counts['skipped']}")
    print(f"  - Dry-run:    {counts['dry_run']}")
    print(f"  - Error:      {counts['error']}")
    print("-" * 60)

    errors = [res for res in results if res.status == "error"]
    if errors:
        print("Failed subjects:")
        for res in errors:
            print(f"  - {res.subject_id}: {res.message}")
        print("-" * 60)

    if remaining_subject_ids:
        print("Subjects still not finished:")
        for subject_id in remaining_subject_ids:
            print(f"  - {subject_id}")


def main() -> int:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(
        description=(
            "Create a NEW_CT_SEG dataset by copying each CT volume and generating "
            "a new TotalSegmentator vertebra multilabel segmentation."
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
        help="Root directory containing the original sub-verse* folders.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        dest="output_root",
        type=Path,
        default=None,
        help="Output dataset directory. Default: <input-root>/NEW_CT_SEG",
    )
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK,
        help=f"TotalSegmentator task to use. Default: {DEFAULT_TASK}",
    )
    parser.add_argument(
        "--roi-subset",
        nargs="+",
        default=None,
        help="Optional ROI subset for TotalSegmentator.",
    )
    parser.add_argument(
        "--totalsegmentator-cmd",
        default=DEFAULT_TS_CMD,
        help=f"TotalSegmentator command. Default: {DEFAULT_TS_CMD}",
    )
    parser.add_argument(
        "--license-number",
        default=None,
        help="Optional TotalSegmentator license number.",
    )
    parser.add_argument(
        "--output-label-mode",
        choices=["binary", "vertebra_ids"],
        default=DEFAULT_OUTPUT_LABEL_MODE,
        help="Output segmentation format.",
    )
    parser.add_argument(
        "--min-direct-coverage",
        type=float,
        default=DEFAULT_MIN_DIRECT_COVERAGE,
        help="Minimum direct overlap coverage required before nearest-label filling.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of subjects to process in parallel. Default: 1",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional TotalSegmentator device.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use TotalSegmentator fast mode.",
    )
    parser.add_argument(
        "--no-fast",
        action="store_true",
        help="Disable fast mode.",
    )
    parser.add_argument(
        "--full-resolution",
        action="store_true",
        help="Disable fast mode and run full resolution segmentation.",
    )
    parser.add_argument(
        "--nr-thr-resamp",
        type=int,
        default=None,
        help="Optional TotalSegmentator resampling thread count.",
    )
    parser.add_argument(
        "--nr-thr-saving",
        type=int,
        default=None,
        help="Optional TotalSegmentator saving thread count.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite subject outputs that already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned work without running TotalSegmentator.",
    )
    parser.add_argument(
        "--report-only", "--report",
        action="store_true",
        help="Perform preflight check, print report on console and exit.",
    )
    parser.add_argument(
        "--totalseg-home-dir",
        type=Path,
        default=None,
        help="Directory for TotalSegmentator weights cache.",
    )
    args = parser.parse_args()
    args.input_root = args.input_root.resolve()
    args.output_root = (args.output_root or (args.input_root / DEFAULT_OUTPUT_ROOT)).resolve()

    args.fast = not args.no_fast
    if args.full_resolution:
        args.fast = False
    if args.task in FAST_UNSUPPORTED_TASKS and args.fast:
        logger.warning(
            f"Task '{args.task}' does not support fast mode. Falling back to full resolution."
        )
        args.fast = False
    if args.roi_subset is None and args.task == "total":
        args.roi_subset = list(DEFAULT_VERTEBRA_ROIS)
    if args.task in LICENSE_REQUIRED_TASKS and not args.license_number:
        args.license_number = load_default_license_number()
    if args.output_label_mode == "vertebra_ids" and args.task != "vertebrae_body":
        logger.error(
            "--output-label-mode vertebra_ids currently requires --task vertebrae_body."
        )
        return 1

    try:
        args.totalsegmentator_cmd = resolve_totalsegmentator_command(args.totalsegmentator_cmd)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        return 1

    jobs = find_subject_jobs(args.input_root, args.output_root)
    if not jobs:
        logger.error(f"No subject folders with <subject_id>.nii.gz found under {args.input_root}")
        return 1

    completed_jobs, pending_jobs = classify_subject_jobs(jobs, overwrite=args.overwrite)

    if args.report_only:
        print("\n============================================================")
        print("          TOTALSEGMENTATOR AUTO-SEGMENTATION REPORT")
        print("============================================================")
        print(f"Input Directory  : {args.input_root}")
        print(f"Output Directory : {args.output_root}")
        print(f"Task             : {args.task}")
        print(f"Label Mode       : {args.output_label_mode}")
        print(f"Jobs Discovered  : {len(jobs)}")
        print(f"Completed        : {len(completed_jobs)}")
        print(f"Pending          : {len(pending_jobs)}")
        print("============================================================\n")
        return 0

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.totalseg_home_dir = (args.totalseg_home_dir or (args.output_root / "_totalseg_home")).resolve()
    args.totalseg_home_dir.mkdir(parents=True, exist_ok=True)
    report_dir = args.output_root / DEFAULT_REPORT_DIRNAME

    results: list[SubjectResult] = [
        make_skipped_result(job, "Output segmentation already exists. Use --overwrite to regenerate.")
        for job in completed_jobs
    ]
    print_preflight_summary(
        all_jobs=jobs,
        completed_jobs=completed_jobs,
        pending_jobs=pending_jobs,
        output_root=args.output_root,
    )
    write_reports(
        report_dir=report_dir,
        results=results,
        args=args,
        all_jobs=jobs,
        queued_jobs=pending_jobs,
        interrupted=False,
    )

    if not pending_jobs:
        logger.info("No remaining subjects to process.")
        print_console_summary(results=results, output_root=args.output_root, all_jobs=jobs)
        return 0

    if args.workers > 4 and args.task == "vertebrae_body":
        logger.warning(
            "Warning: high worker counts can exhaust RAM/VRAM for vertebrae_body. "
            "Resume is supported; reduce --workers if subjects fail or stall."
        )

    active_process_registry = ActiveProcessRegistry()
    executor = ThreadPoolExecutor(max_workers=max(1, args.workers))
    future_map = {}
    interrupted = False
    processed_pending = 0
    progress = create_progress_bar(total=len(pending_jobs), desc="TotalSegmentator batch")
    try:
        future_map = {
            executor.submit(
                process_subject,
                job,
                args.totalsegmentator_cmd,
                args.task,
                args.roi_subset,
                args.output_label_mode,
                args.min_direct_coverage,
                args.fast,
                args.device,
                args.nr_thr_resamp,
                args.nr_thr_saving,
                args.overwrite,
                args.dry_run,
                args.totalseg_home_dir,
                args.license_number,
                active_process_registry,
            ): job
            for job in pending_jobs
        }
        for future in as_completed(future_map):
            result = future.result()
            results.append(result)
            processed_pending += 1
            remaining_count = len(pending_jobs) - processed_pending
            error_count = sum(1 for item in results if item.status == "error")
            progress.update(1)
            progress.set_postfix(done=processed_pending, remaining=remaining_count, error=error_count)
            progress.write(
                f"[{result.status.upper():7}] {result.subject_id} ({result.elapsed_seconds:.2f}s) {result.message}"
            )
            write_reports(
                report_dir=report_dir,
                results=results,
                args=args,
                all_jobs=jobs,
                queued_jobs=pending_jobs,
                interrupted=False,
            )
    except KeyboardInterrupt:
        interrupted = True
        terminated_subject_ids = active_process_registry.terminate_all()
        for future in future_map:
            future.cancel()
        collected_subject_ids = {result.subject_id for result in results}
        for future, job in future_map.items():
            if not future.done() or future.cancelled():
                continue
            try:
                result = future.result()
            except Exception as exc:
                result = SubjectResult(
                    subject_id=job.subject_id,
                    status="error",
                    source_ct=str(job.ct_path),
                    output_ct=str(job.output_ct_path),
                    output_seg=str(job.output_seg_path),
                    elapsed_seconds=0.0,
                    message=f"Interrupted while collecting result: {exc}",
                    command="",
                )
            if result.subject_id not in collected_subject_ids:
                results.append(result)
                collected_subject_ids.add(result.subject_id)
        progress.write("Interrupted by user. Writing partial reports for completed subjects.")
        if terminated_subject_ids:
            progress.write("Terminated active subjects: " + ", ".join(sorted(terminated_subject_ids)))
    finally:
        progress.close()
        if interrupted:
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True, cancel_futures=False)
        results.sort(key=lambda item: item.subject_id)
        write_reports(
            report_dir=report_dir,
            results=results,
            args=args,
            all_jobs=jobs,
            queued_jobs=pending_jobs,
            interrupted=interrupted,
        )

    print_console_summary(results=results, output_root=args.output_root, all_jobs=jobs)
    if interrupted:
        return 130
    return 0 if all(result.status != "error" for result in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
