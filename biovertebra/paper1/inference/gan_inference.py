from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from biovertebra.paper1.data.variants import enabled_dataset_variants
from biovertebra.paper1.training.validation import validate_gan_crop_shape


INFERENCE_JOB_COLUMNS = [
    "dataset_variant",
    "fold",
    "method",
    "preset",
    "status",
    "job_status",
    "expected_checkpoint_path",
    "checkpoint_path",
    "checkpoint_exists",
    "outputs_complete",
    "command",
    "output_dir",
]


def _write_inference_jobs_csv(jobs: list[dict], path: Path) -> None:
    pd.DataFrame(jobs, columns=INFERENCE_JOB_COLUMNS).to_csv(path, index=False)


def _is_nonempty_path(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return bool(str(value).strip())


def _job_checkpoint(job) -> str:
    for attr in ("expected_checkpoint_path", "checkpoint_path"):
        value = getattr(job, attr, "")
        if _is_nonempty_path(value):
            return str(value)
    return ""


def _job_output_complete(output_dir: str | Path) -> bool:
    path = Path(output_dir)
    return path.exists() and any(item.is_file() for item in path.rglob("*"))


def _stage_status(inference_cfg: dict, jobs: list[dict]) -> str:
    if not inference_cfg.get("enabled", False):
        return "disabled"
    if not jobs:
        return "manifest_only_pending"
    if any(job.get("job_status") == "blocked_missing_checkpoint" for job in jobs):
        return "failed"
    if all(job.get("job_status") == "completed" and job.get("outputs_complete") for job in jobs):
        return "completed"
    return "manifest_only_pending"


def create_inference_jobs(cfg: dict, manifest: pd.DataFrame, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inference_cfg = cfg.get("inference", {}) or {}
    variants = {variant["name"]: variant for variant in enabled_dataset_variants(cfg)}
    jobs = []
    generated_sets = []
    if not inference_cfg.get("enabled", False):
        _write_inference_jobs_csv(jobs, out / "inference_jobs.csv")
        (out / "pseudo_mask_sets.generated.yaml").write_text("pseudo_mask_sets: []\n", encoding="utf-8")
        return {"status": "disabled", "mode": "disabled", "n_jobs": 0, "output_files": [str(out / "inference_jobs.csv"), str(out / "pseudo_mask_sets.generated.yaml")]}

    train_jobs_path = Path(cfg["output_root"]) / "01_training" / "jobs.csv"
    train_jobs = pd.read_csv(train_jobs_path) if train_jobs_path.exists() else pd.DataFrame()
    for job in train_jobs.itertuples(index=False):
        variant = variants.get(str(job.dataset_variant))
        if variant is None:
            continue
        validate_gan_crop_shape(variant, str(job.preset))
        for method_name, method in (inference_cfg.get("methods", {}) or {}).items():
            job_root = out / f"fold_{int(job.fold)}_{method_name}"
            output_dir = job_root / "label_fake"
            checkpoint = _job_checkpoint(job)
            checkpoint_exists = bool(checkpoint and Path(checkpoint).exists())
            command = str(method.get("command_template", "")).format(
                checkpoint=checkpoint,
                ct_dir=variant.get("ct_dir", ""),
                stage1_ct_dir=variant.get("ct_dir", ""),
                output_dir=str(job_root),
            )
            if not checkpoint or not checkpoint_exists:
                job_status = "blocked_missing_checkpoint"
            elif _job_output_complete(output_dir):
                job_status = "completed"
            else:
                job_status = "ready"
            job_root.mkdir(parents=True, exist_ok=True)
            jobs.append(
                {
                    "dataset_variant": job.dataset_variant,
                    "fold": int(job.fold),
                    "method": method_name,
                    "preset": job.preset,
                    "status": job_status,
                    "job_status": job_status,
                    "expected_checkpoint_path": checkpoint,
                    "checkpoint_path": checkpoint,
                    "checkpoint_exists": checkpoint_exists,
                    "outputs_complete": _job_output_complete(output_dir),
                    "command": command,
                    "output_dir": str(output_dir),
                }
            )
            generated_sets.append(
                {
                    "name": method_name,
                    "method_family": "gan",
                    "path": str(output_dir),
                    "fold_path_mode": "record_fold",
                    "enabled": True,
                }
            )

    if inference_cfg.get("execute", False) and jobs:
        _execute_jobs(jobs, Path(cfg["repo_root"]), int(inference_cfg.get("max_parallel_jobs", 1) or 1))
    _write_inference_jobs_csv(jobs, out / "inference_jobs.csv")
    import yaml

    with (out / "pseudo_mask_sets.generated.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"pseudo_mask_sets": generated_sets}, handle, sort_keys=False)
    (out / "status_details.json").write_text(json.dumps({"n_jobs": len(jobs)}, indent=2), encoding="utf-8")
    status = _stage_status(inference_cfg, jobs)
    return {
        "status": status,
        "n_jobs": int(len(jobs)),
        "output_files": [str(out / "inference_jobs.csv"), str(out / "pseudo_mask_sets.generated.yaml")],
        "n_expected": int(len(jobs)),
        "n_completed": int(sum(1 for job in jobs if job.get("job_status") == "completed" and job.get("outputs_complete"))),
    }


def _execute_jobs(jobs: list[dict], cwd: Path, max_parallel: int) -> None:
    pending = [job for job in jobs if job.get("job_status") == "ready"]
    running: list[tuple[dict, subprocess.Popen, object, object]] = []
    while pending or running:
        while pending and len(running) < max(1, max_parallel):
            job = pending.pop(0)
            job_dir = Path(job["output_dir"]).parent
            log_dir = job_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            stdout = (log_dir / "stdout.log").open("ab")
            stderr = (log_dir / "stderr.log").open("ab")
            env = os.environ.copy()
            job["status"] = "running"
            job["job_status"] = "running"
            (job_dir / "status.json").write_text(json.dumps({**job, "status": "running", "job_status": "running"}, indent=2), encoding="utf-8")
            process = subprocess.Popen(job["command"], cwd=cwd, shell=True, env=env, stdout=stdout, stderr=stderr)
            running.append((job, process, stdout, stderr))
        still_running = []
        for job, process, stdout, stderr in running:
            rc = process.poll()
            if rc is None:
                still_running.append((job, process, stdout, stderr))
                continue
            stdout.close()
            stderr.close()
            job["return_code"] = int(rc)
            job["outputs_complete"] = _job_output_complete(job["output_dir"])
            job_status = "completed" if rc == 0 and job["outputs_complete"] else "failed"
            job["status"] = job_status
            job["job_status"] = job_status
            Path(job["output_dir"]).parent.joinpath("status.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        running = still_running
        if running:
            time.sleep(5)
