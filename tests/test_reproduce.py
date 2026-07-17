from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from biovertebra.reproduce import (
    CommandStep,
    ReproductionPlan,
    StepFailed,
    TrainingJob,
    build_reproduction_plan,
    reset_stage_state,
    run_command_step,
    run_training_stage,
)


ROOT = Path(__file__).resolve().parents[1]


def _plan(tmp_path: Path, stages=None, max_parallel: int = 1) -> ReproductionPlan:
    run_root = tmp_path / "run"
    return ReproductionPlan(
        repo_root=ROOT,
        run_root=run_root,
        state_root=run_root / "state",
        log_root=run_root / "logs",
        stages=stages or {},
        max_parallel_folds=max_parallel,
    )


def _write_command(path: Path, text: str = "ok") -> list[str]:
    code = f"from pathlib import Path; p=Path({str(path)!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text({text!r})"
    return [sys.executable, "-c", code]


def test_failed_step_logs_state_and_can_resume_after_state_removal(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    output = tmp_path / "finished.txt"
    failed = CommandStep(
        "01_build_cohort",
        [sys.executable, "-c", "import sys; print('out'); print('failure detail', file=sys.stderr); sys.exit(7)"],
        (output,),
    )
    with pytest.raises(StepFailed):
        run_command_step(plan, failed, resume=True, force=False)

    state_path = plan.state_root / "01_build_cohort.json"
    state = json.loads(state_path.read_text())
    assert state["status"] == "failed"
    assert state["return_code"] == 7
    assert "failure detail" in (plan.log_root / "01_build_cohort.stderr.log").read_text()

    state_path.unlink()
    successful = CommandStep("01_build_cohort", _write_command(output), (output,))
    assert run_command_step(plan, successful, resume=True, force=False) == "completed"
    assert json.loads(state_path.read_text())["status"] == "completed"
    assert run_command_step(plan, successful, resume=True, force=False) == "skipped"

    assert reset_stage_state(plan, "01_build_cohort") == [state_path]
    assert output.exists(), "Resetting state must never delete scientific outputs"


def test_training_resume_keeps_completed_fold_and_retries_failed_fold(tmp_path: Path) -> None:
    plan = _plan(tmp_path, max_parallel=2)
    checkpoint_0 = tmp_path / "models/fold_0/latest_net_G.pth"
    checkpoint_1 = tmp_path / "models/fold_1/latest_net_G.pth"
    common_env = dict()
    job_0 = TrainingJob(0, "0", _write_command(checkpoint_0), checkpoint_0, common_env)
    job_1_failed = TrainingJob(
        1,
        "1",
        [sys.executable, "-c", "import sys; print('fold 1 failed', file=sys.stderr); sys.exit(9)"],
        checkpoint_1,
        common_env,
    )

    with pytest.raises(RuntimeError, match="fold\\(s\\): 1"):
        run_training_stage(plan, (job_0, job_1_failed), resume=True, force=False)
    state_0 = json.loads((plan.state_root / "05_train.fold_0.json").read_text())
    state_1 = json.loads((plan.state_root / "05_train.fold_1.json").read_text())
    assert state_0["status"] == "completed" and state_0["attempt"] == 1
    assert state_1["status"] == "failed" and state_1["attempt"] == 1

    job_1_success = TrainingJob(1, "1", _write_command(checkpoint_1), checkpoint_1, common_env)
    assert run_training_stage(plan, (job_0, job_1_success), resume=True, force=False) == "completed"
    state_0_after = json.loads((plan.state_root / "05_train.fold_0.json").read_text())
    state_1_after = json.loads((plan.state_root / "05_train.fold_1.json").read_text())
    assert state_0_after["attempt"] == 1
    assert state_1_after["attempt"] == 2
    assert json.loads((plan.state_root / "05_train.json").read_text())["status"] == "completed"


def test_plan_uses_exact_preprocessing_and_maps_folds_to_physical_gpus(tmp_path: Path) -> None:
    config_path = tmp_path / "end_to_end.yaml"
    config = {
        "config_path": str(config_path),
        "repo_root": str(ROOT),
        "workspace_root": str(tmp_path / "workspace"),
        "run_root": str(tmp_path / "orchestrator"),
        "raw_data_root": str(tmp_path / "raw"),
        "fracture_labels": str(tmp_path / "raw/grades.csv"),
        "predefined_folds": str(ROOT / "reproduction_reference/folds/verse_all_predefined_folds.json"),
        "preprocessing": {
            "cohort_config": str(ROOT / "biovertebra/preprocessing/verse/research_config.json"),
            "num_workers": 3,
            "straighten_workers": 4,
        },
        "training": {
            "config": str(ROOT / "configs/paper1/gan_training.yaml"),
            "folds": [0, 1, 2, 3, 4],
            "gpu_ids": [2, 3],
            "max_parallel_folds": 2,
        },
        "generation": {
            "config": str(ROOT / "configs/paper1/fold_generation/paper_reproduction.yaml"),
            "gpu_id": 4,
        },
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    plan = build_reproduction_plan(config)

    assert tuple(plan.stages) == (
        "01_build_cohort",
        "02_extract_body",
        "03_straighten",
        "04_prepare_folds",
        "05_train",
        "06_generate",
        "07_evaluate",
    )
    straighten = plan.stages["03_straighten"]
    command = straighten.command
    assert command[command.index("--boundary_label_ratio") + 1] == "0.45"
    assert "--safe_mode" in command and "--smart_crop" in command
    assert command[command.index("--problematic_action") + 1] == "warn"
    assert "--auto_from_seg" not in command

    jobs = plan.stages["05_train"]
    assert [job.gpu_id for job in jobs] == ["2", "3", "2", "3", "2"]
    assert [job.env["CUDA_VISIBLE_DEVICES"] for job in jobs] == ["2", "3", "2", "3", "2"]
    for job in jobs:
        runtime_cfg = yaml.safe_load(Path(job.command[-1]).read_text())
        assert runtime_cfg["folds"] == str(job.fold)
        assert runtime_cfg["gpu_ids"] == "0"

    generation = plan.stages["06_generate"]
    assert generation.env["CUDA_VISIBLE_DEVICES"] == "4"
