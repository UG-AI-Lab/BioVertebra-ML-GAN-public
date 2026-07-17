from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from biovertebra.paper1.data.variants import enabled_dataset_variants
from biovertebra.paper1.training.validation import validate_gan_crop_shape, validate_training_presets


JOB_COLUMNS = [
    "dataset_variant",
    "fold",
    "preset",
    "method",
    "run_name",
    "gpu_id",
    "status",
    "job_status",
    "checkpoints_dir",
    "expected_checkpoint_path",
    "checkpoint_exists",
    "fold_train_grade_json",
    "command",
    "job_dir",
]


def _write_jobs_csv(jobs: list[dict], path: Path) -> None:
    pd.DataFrame(jobs, columns=JOB_COLUMNS).to_csv(path, index=False)


def _variant_root(variant: dict) -> str:
    ct = Path(variant.get("ct_dir", ""))
    label = Path(variant.get("label_dir", ""))
    if ct.parent == label.parent:
        return str(ct.parent)
    return str(label.parent if str(label) else ct.parent)


def _train_grade_json(records: pd.DataFrame, fold: int, output_path: Path) -> Path:
    train = records[records["fold_all"].astype(int) != int(fold)].copy()
    payload = {"train": {str(row.case_id): int(row.true_grade) for row in train.itertuples(index=False)}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _resolve_under_repo(repo_root: Path, value: str | Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else repo_root / path


def _checkpoints_dir(repo_root: Path, training_cfg: dict, preset: dict) -> Path:
    configured = preset.get("checkpoints_dir", training_cfg.get("checkpoints_dir", "checkpoints"))
    return _resolve_under_repo(repo_root, str(configured))


def _checkpoint_path(repo_root: Path, training_cfg: dict, preset: dict, run_name: str) -> Path:
    checkpoints_dir = _checkpoints_dir(repo_root, training_cfg, preset)
    pattern = str(preset.get("checkpoint_glob", "{checkpoints_dir}/{run_name}/latest_net_G.pth"))
    formatted = pattern.format(run_name=run_name, checkpoints_dir=str(checkpoints_dir))
    return _resolve_under_repo(repo_root, formatted)


def _stage_status(training_cfg: dict, jobs: list[dict]) -> str:
    if not training_cfg.get("enabled", False):
        return "disabled"
    if not jobs:
        return "manifest_only_pending"
    if training_cfg.get("execute", False):
        return "completed" if all(job.get("job_status") == "completed" and job.get("checkpoint_exists") for job in jobs) else "failed"
    return "completed" if all(job.get("job_status") == "completed" and job.get("checkpoint_exists") for job in jobs) else "manifest_only_pending"


def create_training_jobs(cfg: dict, manifest: pd.DataFrame, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    validation_rows = validate_training_presets(cfg)
    training_cfg = cfg.get("training", {}) or {}
    presets = cfg.get("training_presets", {}) or {}
    variants = {variant["name"]: variant for variant in enabled_dataset_variants(cfg)}
    gpu_ids = list(training_cfg.get("gpu_ids", [0]) or [0])
    jobs = []

    if not training_cfg.get("enabled", False):
        _write_jobs_csv(jobs, out / "jobs.csv")
        return {"status": "disabled", "mode": "disabled", "n_jobs": 0, "validation": validation_rows, "output_files": [str(out / "jobs.csv")]}

    if manifest.empty or "pseudo_set" not in manifest.columns:
        real_cases = pd.DataFrame(columns=["dataset_variant", "case_id", "fold_all"])
    else:
        real_cases = manifest[manifest["pseudo_set"].astype(str).eq("real_only")].drop_duplicates(["dataset_variant", "case_id"])
    for preset_name, preset in presets.items():
        if not preset.get("enabled", False):
            continue
        variant_name = str(preset.get("dataset_variant"))
        variant = variants.get(variant_name)
        if variant is None:
            raise ValueError(f"Training preset {preset_name} references unknown dataset_variant {variant_name}")
        validate_gan_crop_shape(variant, preset_name)
        records = real_cases[real_cases["dataset_variant"].astype(str).eq(variant_name)].copy()
        folds = sorted(int(v) for v in records["fold_all"].dropna().unique() if int(v) >= 0)
        for index, fold in enumerate(folds):
            run_name = f"paper1_{preset_name}_{variant_name}_fold_{fold}"
            job_dir = out / f"fold_{fold}_{preset_name}"
            grade_json = _train_grade_json(records, fold, job_dir / "fold_train_grade_json.json")
            checkpoints_dir = _checkpoints_dir(Path(cfg["repo_root"]), training_cfg, preset)
            command = str(preset["command_template"]).format(
                dataset_ct_label_root=_variant_root(variant),
                fold_train_grade_json=str(grade_json),
                run_name=run_name,
                gpu_id=gpu_ids[index % len(gpu_ids)],
                checkpoints_dir=str(checkpoints_dir),
            )
            checkpoint_path = _checkpoint_path(Path(cfg["repo_root"]), training_cfg, preset, run_name)
            checkpoint_exists = checkpoint_path.exists()
            if checkpoint_exists:
                print(f"⏭️  [Skip] Fold {fold} checkpoint already exists at: {checkpoint_path}")
            job_status = "completed" if checkpoint_exists else "manifest_only_pending"
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "train_command.txt").write_text(command + "\n", encoding="utf-8")
            (job_dir / "status.json").write_text(
                json.dumps(
                    {
                        "status": job_status,
                        "job_status": job_status,
                        "run_name": run_name,
                        "fold": fold,
                        "expected_checkpoint_path": str(checkpoint_path),
                        "checkpoint_exists": bool(checkpoint_exists),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            jobs.append(
                {
                    "dataset_variant": variant_name,
                    "fold": fold,
                    "preset": preset_name,
                    "method": preset.get("model_family", "gan"),
                    "run_name": run_name,
                    "gpu_id": gpu_ids[index % len(gpu_ids)],
                    "status": job_status,
                    "job_status": job_status,
                    "checkpoints_dir": str(checkpoints_dir),
                    "expected_checkpoint_path": str(checkpoint_path),
                    "checkpoint_exists": bool(checkpoint_exists),
                    "fold_train_grade_json": str(grade_json),
                    "command": command,
                    "job_dir": str(job_dir),
                }
            )

    if training_cfg.get("execute", False) and jobs:
        _execute_jobs(jobs, Path(cfg["repo_root"]), int(training_cfg.get("max_parallel_jobs", 1) or 1))
    _write_jobs_csv(jobs, out / "jobs.csv")
    status = _stage_status(training_cfg, jobs)
    return {
        "status": status,
        "mode": training_cfg.get("mode", "fold_contained"),
        "n_jobs": int(len(jobs)),
        "validation": validation_rows,
        "output_files": [str(out / "jobs.csv")],
        "n_expected": int(len(jobs)),
        "n_completed": int(sum(1 for job in jobs if job.get("job_status") == "completed" and job.get("checkpoint_exists"))),
    }


def _execute_jobs(jobs: list[dict], cwd: Path, max_parallel: int) -> None:
    pending = [job for job in jobs if job.get("job_status", job.get("status")) != "completed"]
    running: list[tuple[dict, subprocess.Popen, object, object]] = []
    if pending:
        print(f"\n⚡ Starting execution of {len(pending)} training jobs (max parallel: {max_parallel})...")
    while pending or running:
        while pending and len(running) < max(1, max_parallel):
            job = pending.pop(0)
            job_dir = Path(job["job_dir"])
            log_dir = job_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            stdout = (log_dir / "stdout.log").open("ab")
            stderr = (log_dir / "stderr.log").open("ab")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(job.get("gpu_id", 0))
            job["status"] = "running"
            job["job_status"] = "running"
            (job_dir / "status.json").write_text(json.dumps({**job, "status": "running", "job_status": "running"}, indent=2), encoding="utf-8")
            
            print("=" * 80)
            print(f"🚀 [Start] Training Fold {job['fold']} | Preset: {job['preset']}")
            print(f"   • Run Name:  {job['run_name']}")
            print(f"   • GPU ID:    {job.get('gpu_id', 0)}")
            print(f"   • Log Dir:   {log_dir}")
            print(f"   • Monitor:   tail -f {log_dir}/stdout.log")
            print("=" * 80)
            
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
            checkpoint = Path(str(job.get("expected_checkpoint_path", "")))
            job["checkpoint_exists"] = bool(checkpoint.exists())
            job["return_code"] = int(rc)
            job_status = "completed" if rc == 0 and job["checkpoint_exists"] else "failed"
            job["status"] = job_status
            job["job_status"] = job_status
            Path(job["job_dir"], "status.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
            
            if rc == 0 and job["checkpoint_exists"]:
                print(f"✅ [Completed] Fold {job['fold']} finished successfully. Checkpoint created at: {checkpoint}")
            else:
                print(f"❌ [Failed] Fold {job['fold']} failed with exit code {rc}.")
                print(f"   Check details in stderr log: {job_dir}/logs/stderr.log")
        running = still_running
        if running:
            time.sleep(5)
