"""Orchestration for the historical five-generator workflow.

Scientific work remains in the existing subcommands.  This module only builds
their commands, records durable state, and captures per-stage logs.
Use `biovertebra.jbhi` for the 30-generator JBHI study instead.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


STAGE_ORDER = (
    "01_build_cohort",
    "02_extract_body",
    "03_straighten",
    "04_prepare_folds",
    "05_train",
    "06_generate",
    "07_evaluate",
)


@dataclass(frozen=True)
class CommandStep:
    name: str
    command: list[str]
    expected_outputs: tuple[Path, ...]
    env: dict[str, str] | None = None


@dataclass(frozen=True)
class TrainingJob:
    fold: int
    gpu_id: str
    command: list[str]
    checkpoint: Path
    env: dict[str, str]


@dataclass(frozen=True)
class ReproductionPlan:
    repo_root: Path
    run_root: Path
    state_root: Path
    log_root: Path
    stages: dict[str, CommandStep | tuple[TrainingJob, ...]]
    max_parallel_folds: int


class StepFailed(RuntimeError):
    def __init__(self, stage: str, return_code: int, stderr_log: Path):
        super().__init__(f"{stage} failed with exit code {return_code}; see {stderr_log}")
        self.stage = stage
        self.return_code = return_code
        self.stderr_log = stderr_log


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _expand(value: Any, variables: dict[str, str]) -> Any:
    if isinstance(value, str):
        result = value
        for _ in range(10):
            previous = result
            for key, replacement in variables.items():
                result = result.replace("${" + key + "}", replacement)
            if result == previous:
                break
        return os.path.expanduser(result)
    if isinstance(value, list):
        return [_expand(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item, variables) for key, item in value.items()}
    return value


def load_reproduction_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"End-to-end config must be a mapping: {source}")

    variables = {"config_dir": str(source.parent)}
    expanded: dict[str, Any] = raw
    for _ in range(10):
        expanded = _expand(raw, variables)
        changed = False
        for key in ("repo_root", "workspace_root", "run_root", "raw_data_root", "fracture_labels"):
            value = expanded.get(key)
            if isinstance(value, str) and variables.get(key) != value:
                variables[key] = value
                changed = True
        if not changed:
            break
    expanded = _expand(raw, variables)
    expanded["config_path"] = str(source)
    return expanded


def _absolute(value: str | Path, base: Path) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _python_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "biovertebra", *args]


def _runtime_environment(repo_root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) if not existing else str(repo_root) + os.pathsep + existing
    if extra:
        env.update({str(key): str(value) for key, value in extra.items()})
    return env


def _load_mapping(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _write_mapping(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def build_reproduction_plan(cfg: dict[str, Any]) -> ReproductionPlan:
    config_path = Path(cfg["config_path"])
    repo_root = _absolute(cfg.get("repo_root", config_path.parent / "../.."), config_path.parent)
    workspace_root = _absolute(cfg.get("workspace_root", repo_root / "experiments"), repo_root)
    run_root = _absolute(cfg.get("run_root", workspace_root / "outputs/end_to_end"), repo_root)
    state_root = run_root / "state"
    log_root = run_root / "logs"
    runtime_root = run_root / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)

    raw_data_root = _absolute(cfg.get("raw_data_root", workspace_root / "data/raw/verse_all"), repo_root)
    fracture_labels = _absolute(
        cfg.get("fracture_labels", raw_data_root / "Genant_Fractures_thoracolumbar_reference.csv"),
        repo_root,
    )
    preprocessing = cfg.get("preprocessing", {}) or {}
    processed_root = workspace_root / "data/processed"
    cohort_report_root = processed_root / "verse_subject_research_ready_report_v4"
    cohort_root = processed_root / "verse_subject_ready"
    body_root = processed_root / "extract_body_only_from_seg"
    grade_json = cohort_report_root / "vertebra_data_local_clean_revised_v4.json"
    straightened_root = workspace_root / "data/straightened/verse_all_straightened_256x256x64"
    fold_root = processed_root / "paper1_folds"
    model_root = workspace_root / "outputs/fold_models"

    cohort_base = _absolute(
        preprocessing.get("cohort_config", "biovertebra/preprocessing/verse/research_config.json"),
        repo_root,
    )
    cohort_cfg = _load_mapping(cohort_base)
    cohort_cfg.setdefault("paths", {}).update(
        {
            "input_dir": str(raw_data_root),
            "genant_labels_file": str(fracture_labels),
            "output_dir": str(cohort_report_root),
            "filtered_output_dir": str(cohort_root),
            "copy_filtered_dataset": True,
        }
    )
    runtime_cohort = runtime_root / "cohort_config.json"
    _write_mapping(runtime_cohort, cohort_cfg)

    workers = int(preprocessing.get("num_workers", 8))
    straighten_workers = int(preprocessing.get("straighten_workers", workers))
    predefined_folds = _absolute(
        cfg.get("predefined_folds", "reproduction_reference/folds/verse_all_predefined_folds.json"),
        repo_root,
    )

    stages: dict[str, CommandStep | tuple[TrainingJob, ...]] = {
        "01_build_cohort": CommandStep(
            "01_build_cohort",
            _python_command("build-cohort", "--config", str(runtime_cohort), "--num-workers", str(workers)),
            (grade_json, cohort_root),
        ),
        "02_extract_body": CommandStep(
            "02_extract_body",
            _python_command(
                "extract-body",
                "--input-root",
                str(cohort_root),
                "--output-root",
                str(body_root),
                "--method",
                "heuristic",
                "--num-workers",
                str(workers),
            ),
            (body_root / "_reports/body_only_from_labels_summary.json",),
        ),
        "03_straighten": CommandStep(
            "03_straighten",
            _python_command(
                "straighten",
                "--data-dir",
                str(body_root),
                "--output-dir",
                str(straightened_root),
                "--json-path",
                str(grade_json),
                "--crop_size",
                "256,256,64",
                "--window",
                "-300",
                "1200",
                "--out_ext",
                ".nii",
                "--clean_boundary_labels",
                "--boundary_label_ratio",
                "0.45",
                "--clean_fragments",
                "--safe_mode",
                "--smart_crop",
                "--problematic_action",
                "warn",
                "--num_workers",
                str(straighten_workers),
            ),
            (
                straightened_root / "CT",
                straightened_root / "label",
                straightened_root / "mask_2d",
                straightened_root / "reports/straightening_summary.json",
            ),
        ),
        "04_prepare_folds": CommandStep(
            "04_prepare_folds",
            _python_command(
                "prepare-folds",
                "--grades",
                str(grade_json),
                "--folds",
                str(predefined_folds),
                "--output-root",
                str(fold_root),
            ),
            tuple(fold_root / f"fold_{fold}/labels.json" for fold in range(5)),
        ),
    }

    training = cfg.get("training", {}) or {}
    train_base = _absolute(training.get("config", "configs/paper1/gan_training.yaml"), repo_root)
    train_template = _load_mapping(train_base)
    requested_folds = [int(value) for value in training.get("folds", [0, 1, 2, 3, 4])]
    gpu_ids = [str(value) for value in training.get("gpu_ids", [0])]
    if not gpu_ids:
        gpu_ids = ["cpu"]
    training_jobs: list[TrainingJob] = []
    for index, fold in enumerate(requested_folds):
        physical_gpu = gpu_ids[index % len(gpu_ids)]
        fold_cfg = dict(train_template)
        fold_cfg.update(
            {
                "dataroot": str(straightened_root),
                "fold_root": str(fold_root),
                "folds": str(fold),
                "checkpoint_dir": str(model_root),
                "model_name": str(training.get("model_name", "paper1_generator")),
                "gpu_ids": "" if physical_gpu.lower() == "cpu" else "0",
            }
        )
        runtime_train = runtime_root / f"training_fold_{fold}.yaml"
        _write_mapping(runtime_train, fold_cfg)
        extra_env = {} if physical_gpu.lower() == "cpu" else {"CUDA_VISIBLE_DEVICES": physical_gpu}
        training_jobs.append(
            TrainingJob(
                fold=fold,
                gpu_id=physical_gpu,
                command=_python_command("train-gan", "--config", str(runtime_train)),
                checkpoint=model_root / f"{fold_cfg['model_name']}_fold_{fold}/latest_net_G.pth",
                env=_runtime_environment(repo_root, extra_env),
            )
        )
    stages["05_train"] = tuple(training_jobs)

    generation = cfg.get("generation", {}) or {}
    generation_base = _absolute(
        generation.get("config", "configs/paper1/fold_generation/paper_reproduction.yaml"),
        repo_root,
    )
    generation_cfg = _load_mapping(generation_base)
    generation_settings = generation_cfg.setdefault("fold_generation", {})
    output_name = str(generation.get("output_name", generation_settings.get("output_name", "generated_paper1")))
    generation_settings.update(
        {
            "fold_root": str(fold_root),
            "models_root": str(model_root),
            "base_name": str(training.get("model_name", "paper1_generator")),
            "dataroot": str(straightened_root),
            "output_name": output_name,
            "num_workers": int(generation.get("num_workers", 8)),
            "batch_size": int(generation.get("batch_size", 64)),
            "device": str(generation.get("device", "cuda:0")),
        }
    )
    runtime_generation = runtime_root / "fold_generation.yaml"
    _write_mapping(runtime_generation, generation_cfg)
    generated_root = model_root / output_name
    generation_gpu = str(generation.get("gpu_id", 0))
    stages["06_generate"] = CommandStep(
        "06_generate",
        _python_command("generate-folds", "--config", str(runtime_generation), "--resume"),
        (
            generated_root / "generation_jobs.csv",
            generated_root / "Paper1FoldLocalConfig",
            generated_root / "Paper1OutOfFoldConfig/paper1_out_of_fold.yaml",
        ),
        _runtime_environment(repo_root, {"CUDA_VISIBLE_DEVICES": generation_gpu}),
    )

    evaluation = cfg.get("evaluation", {}) or {}
    evaluation_root = _absolute(evaluation.get("run_dir", run_root / "evaluation"), repo_root)
    stages["07_evaluate"] = CommandStep(
        "07_evaluate",
        _python_command(
            "evaluate-generated",
            "--generated_root",
            str(generated_root),
            "--run_dir",
            str(evaluation_root),
            "--resume",
            "--num_workers",
            str(int(evaluation.get("num_workers", 8))),
        ),
        (evaluation_root,),
    )

    return ReproductionPlan(
        repo_root=repo_root,
        run_root=run_root,
        state_root=state_root,
        log_root=log_root,
        stages=stages,
        max_parallel_folds=max(1, int(training.get("max_parallel_folds", 1))),
    )


def _outputs_exist(paths: tuple[Path, ...]) -> bool:
    return bool(paths) and all(path.exists() for path in paths)


def _append_log_header(handle, *, stage: str, command: list[str], attempt: int) -> None:
    handle.write(f"\n===== {stage} attempt {attempt} at {_utc_now()} =====\n".encode())
    handle.write((shlex.join(command) + "\n").encode())
    handle.flush()


def run_command_step(
    plan: ReproductionPlan,
    step: CommandStep,
    *,
    resume: bool,
    force: bool,
) -> str:
    state_path = plan.state_root / f"{step.name}.json"
    previous = _read_json(state_path)
    if not force and resume and previous.get("status") == "completed" and _outputs_exist(step.expected_outputs):
        print(f"[skip] {step.name}: completed state and outputs verified")
        return "skipped"
    if not force and not resume and previous.get("status") == "completed":
        raise RuntimeError(f"{step.name} is already completed; use --resume to skip it or --force to rerun it")

    attempt = int(previous.get("attempt", 0) or 0) + 1
    stdout_log = plan.log_root / f"{step.name}.stdout.log"
    stderr_log = plan.log_root / f"{step.name}.stderr.log"
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "stage": step.name,
        "status": "running",
        "attempt": attempt,
        "started_utc": _utc_now(),
        "command": step.command,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "expected_outputs": [str(path) for path in step.expected_outputs],
    }
    _write_json(state_path, state)
    print(f"[run] {step.name}; logs: {stdout_log}, {stderr_log}")
    with stdout_log.open("ab") as stdout, stderr_log.open("ab") as stderr:
        _append_log_header(stdout, stage=step.name, command=step.command, attempt=attempt)
        _append_log_header(stderr, stage=step.name, command=step.command, attempt=attempt)
        completed = subprocess.run(
            step.command,
            cwd=plan.repo_root,
            env=step.env or _runtime_environment(plan.repo_root),
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    state.update(
        {
            "status": "completed" if completed.returncode == 0 and _outputs_exist(step.expected_outputs) else "failed",
            "completed_utc": _utc_now(),
            "return_code": int(completed.returncode),
            "outputs_verified": _outputs_exist(step.expected_outputs),
        }
    )
    if completed.returncode == 0 and not state["outputs_verified"]:
        state["failure_reason"] = "command exited successfully but one or more expected outputs are missing"
    _write_json(state_path, state)
    if state["status"] != "completed":
        if completed.returncode == 0:
            raise RuntimeError(f"{step.name} did not create all expected outputs; inspect {state_path}")
        raise StepFailed(step.name, int(completed.returncode), stderr_log)
    return "completed"


def _run_training_job(
    plan: ReproductionPlan,
    job: TrainingJob,
    *,
    resume: bool,
    force: bool,
) -> dict[str, Any]:
    name = f"05_train.fold_{job.fold}"
    state_path = plan.state_root / f"{name}.json"
    previous = _read_json(state_path)
    if not force and resume and job.checkpoint.exists():
        payload = {
            **previous,
            "stage": name,
            "status": "completed",
            "recovered_from_checkpoint": previous.get("status") != "completed",
            "checkpoint": str(job.checkpoint),
            "gpu_id": job.gpu_id,
            "completed_utc": previous.get("completed_utc", _utc_now()),
        }
        _write_json(state_path, payload)
        print(f"[skip] {name}: checkpoint verified")
        return payload

    attempt = int(previous.get("attempt", 0) or 0) + 1
    stdout_log = plan.log_root / f"{name}.stdout.log"
    stderr_log = plan.log_root / f"{name}.stderr.log"
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": name,
        "fold": job.fold,
        "gpu_id": job.gpu_id,
        "status": "running",
        "attempt": attempt,
        "started_utc": _utc_now(),
        "command": job.command,
        "checkpoint": str(job.checkpoint),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
    }
    _write_json(state_path, payload)
    print(f"[run] {name} on physical GPU {job.gpu_id}")
    with stdout_log.open("ab") as stdout, stderr_log.open("ab") as stderr:
        _append_log_header(stdout, stage=name, command=job.command, attempt=attempt)
        _append_log_header(stderr, stage=name, command=job.command, attempt=attempt)
        completed = subprocess.run(
            job.command,
            cwd=plan.repo_root,
            env=job.env,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    payload.update(
        {
            "status": "completed" if completed.returncode == 0 and job.checkpoint.exists() else "failed",
            "completed_utc": _utc_now(),
            "return_code": int(completed.returncode),
            "checkpoint_exists": job.checkpoint.exists(),
        }
    )
    if completed.returncode == 0 and not payload["checkpoint_exists"]:
        payload["failure_reason"] = "training exited successfully but the expected checkpoint is missing"
    _write_json(state_path, payload)
    return payload


def run_training_stage(
    plan: ReproductionPlan,
    jobs: tuple[TrainingJob, ...],
    *,
    resume: bool,
    force: bool,
) -> str:
    state_path = plan.state_root / "05_train.json"
    previous = _read_json(state_path)
    if not force and resume and previous.get("status") == "completed" and all(job.checkpoint.exists() for job in jobs):
        print("[skip] 05_train: all fold checkpoints verified")
        return "skipped"
    if not force and not resume and previous.get("status") == "completed":
        raise RuntimeError("05_train is already completed; use --resume to skip it or --force to retrain it")
    attempt = int(previous.get("attempt", 0) or 0) + 1
    _write_json(
        state_path,
        {
            "stage": "05_train",
            "status": "running",
            "attempt": attempt,
            "started_utc": _utc_now(),
            "max_parallel_folds": plan.max_parallel_folds,
        },
    )
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(plan.max_parallel_folds, max(1, len(jobs)))) as executor:
        futures = {
            executor.submit(_run_training_job, plan, job, resume=resume, force=force): job
            for job in jobs
        }
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: int(item["fold"]))
    failed = [item for item in results if item.get("status") != "completed"]
    payload = {
        "stage": "05_train",
        "status": "failed" if failed else "completed",
        "attempt": attempt,
        "completed_utc": _utc_now(),
        "max_parallel_folds": plan.max_parallel_folds,
        "jobs": results,
    }
    _write_json(state_path, payload)
    if failed:
        failed_folds = ", ".join(str(item["fold"]) for item in failed)
        raise RuntimeError(f"05_train failed for fold(s): {failed_folds}; inspect fold-specific logs")
    return "completed"


def reset_stage_state(plan: ReproductionPlan, stage: str) -> list[Path]:
    if stage not in STAGE_ORDER:
        raise ValueError(f"Unknown stage: {stage}")
    paths = [plan.state_root / f"{stage}.json"]
    if stage == "05_train":
        paths.extend(plan.state_root.glob("05_train.fold_*.json"))
    removed = []
    for path in paths:
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def _selected_stages(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(STAGE_ORDER)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in selected if item not in STAGE_ORDER]
    if invalid:
        raise ValueError(f"Unknown stages: {', '.join(invalid)}")
    return [stage for stage in STAGE_ORDER if stage in selected]


def print_plan(plan: ReproductionPlan, selected: list[str]) -> None:
    print(f"Repository: {plan.repo_root}")
    print(f"Run state/log root: {plan.run_root}")
    for stage in selected:
        item = plan.stages[stage]
        if stage == "05_train":
            print(f"{stage}: {len(item)} fold jobs, max parallel={plan.max_parallel_folds}")
            for job in item:
                print(f"  fold {job.fold} -> physical GPU {job.gpu_id}: {shlex.join(job.command)}")
        else:
            print(f"{stage}: {shlex.join(item.command)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the historical five-generator workflow. "
        "For the JBHI study, use python -m biovertebra.jbhi."
    )
    parser.add_argument("--config", required=True, help="End-to-end YAML configuration.")
    parser.add_argument("--resume", action="store_true", help="Skip verified completed stages and retry failed stages.")
    parser.add_argument("--force", action="store_true", help="Rerun selected stages even if their outputs exist.")
    parser.add_argument("--dry-run", action="store_true", help="Write runtime configs and print commands without executing them.")
    parser.add_argument("--steps", default="all", help="all or comma-separated canonical stage names.")
    parser.add_argument("--reset-step", choices=STAGE_ORDER, default=None, help="Delete only the selected stage state before running.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_reproduction_config(args.config)
    plan = build_reproduction_plan(cfg)
    selected = _selected_stages(args.steps)
    if args.reset_step:
        removed = reset_stage_state(plan, args.reset_step)
        print(f"Reset {args.reset_step}: removed {len(removed)} state file(s); outputs and logs were preserved")
    print_plan(plan, selected)
    if args.dry_run:
        return 0

    plan.state_root.mkdir(parents=True, exist_ok=True)
    plan.log_root.mkdir(parents=True, exist_ok=True)
    for stage in selected:
        item = plan.stages[stage]
        try:
            if stage == "05_train":
                run_training_stage(plan, item, resume=args.resume, force=args.force)
            else:
                run_command_step(plan, item, resume=args.resume, force=args.force)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            print(f"Fix the cause, then rerun with --resume. State: {plan.state_root / (stage + '.json')}", file=sys.stderr)
            return 1
    print(f"Complete. Final state and logs: {plan.run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
