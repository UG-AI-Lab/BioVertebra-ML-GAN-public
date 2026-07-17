from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from .config import write_config_snapshot
from .data.audit import write_audit_tables
from .data.manifest import build_manifest
from .evaluation.protocols import run_evaluation
from .features.real_height import extract_real_height_features
from .inference.gan_inference import create_inference_jobs
from .reporting.summary import write_report
from .state import read_status, stage_incomplete_reasons, stage_is_complete, write_completed, write_failed, write_running
from .tests.synthetic_masks import ensure_smoke_pseudo_data, ensure_synthetic_smoke_data
from .training.jobs import create_training_jobs
from .validate_outputs import validate_output_dir


STAGE_DIRS = {
    "audit": "00_audit",
    "train": "01_training",
    "infer": "02_inference",
    "features": "03_features",
    "evaluate": "04_evaluation",
    "report": "06_tables",
    "validate-results": "07_validation",
}

FIGURE_SUBDIRS = ["confusion_matrices", "feature_distributions", "region_analysis", "case_studies"]


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _status_path(out_root: Path, stage: str, active_protocol: str | None = None) -> Path:
    if stage == "evaluate" and active_protocol:
        return out_root / STAGE_DIRS[stage] / f"status_{active_protocol}.json"
    return out_root / STAGE_DIRS[stage] / "status.json"


def _completed(out_root: Path, stage: str, active_protocol: str | None = None) -> bool:
    path = _status_path(out_root, stage, active_protocol)
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def _git_info(repo_root: Path) -> dict:
    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(args, cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(run(["git", "status", "--short"])),
    }


def _prepare_run(cfg: dict) -> Path:
    out_root = Path(cfg["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    for dirname in STAGE_DIRS.values():
        (out_root / dirname).mkdir(parents=True, exist_ok=True)
    for dirname in FIGURE_SUBDIRS:
        (out_root / "05_figures" / dirname).mkdir(parents=True, exist_ok=True)
    write_config_snapshot(cfg, out_root)
    repo_root = Path(cfg["repo_root"])
    _write_json(out_root / "git_info.json", _git_info(repo_root))
    _write_json(
        out_root / "run_manifest.json",
        {
            "project": cfg.get("project", {}).get("name"),
            "profile": cfg.get("profile"),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": cfg.get("config_path"),
        },
    )
    if cfg.get("synthetic", {}).get("enabled"):
        ensure_synthetic_smoke_data(cfg)
    ensure_smoke_pseudo_data(cfg)
    return out_root


def _run_with_status(
    cfg: dict,
    stage: str,
    action: Callable[[Path], dict],
    *,
    resume: bool,
    force: bool,
) -> dict:
    out_root = Path(cfg["output_root"])
    active_protocol = cfg.get('_active_protocol') if stage == "evaluate" else None
    status_path = _status_path(out_root, stage, active_protocol)
    state_stage = stage
    if stage == "evaluate":
        state_stage = f"evaluate_{cfg.get('_active_protocol', 'default')}"
    incomplete_reasons = stage_incomplete_reasons(out_root, state_stage, cfg)
    old_status_completed = _completed(out_root, stage, active_protocol)
    if not force and stage_is_complete(out_root, state_stage, cfg):
        payload = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"stage": stage, "status": "completed"}
        state_payload = read_status(out_root, state_stage)
        if state_payload:
            payload.update({"state": state_payload})
        payload["resumed"] = bool(resume)
        payload["reused_completed"] = True
        return payload
    rerun_diagnostic = None
    if not force and incomplete_reasons:
        rerun_diagnostic = {
            "state_stage": state_stage,
            "reasons": incomplete_reasons,
            "old_status_completed": bool(old_status_completed),
        }

    stage_dir = out_root / STAGE_DIRS[stage]
    stage_dir.mkdir(parents=True, exist_ok=True)
    write_running(out_root, state_stage, cfg)
    _write_json(status_path, {"stage": stage, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        result = action(stage_dir)
        output_files = result.get("output_files") or []
        payload = {
            "stage": stage,
            "status": result.get("status", "completed"),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            **result,
        }
        if rerun_diagnostic is not None:
            payload["rerun_diagnostic"] = rerun_diagnostic
        _write_json(status_path, payload)
        if payload["status"] == "completed":
            write_completed(
                out_root,
                state_stage,
                cfg,
                output_files,
                n_expected=int(result.get("n_expected", len(output_files)) or len(output_files)),
                n_completed=int(result.get("n_completed", len(output_files)) or len(output_files)),
            )
        return payload
    except Exception as exc:
        payload = {
            "stage": stage,
            "status": "failed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        }
        _write_json(status_path, payload)
        write_failed(out_root, state_stage, cfg, exc)
        raise


def _audit(cfg: dict, out_dir: Path) -> dict:
    manifest = build_manifest(cfg)
    manifest.to_csv(out_dir / "case_manifest.csv", index=False)
    write_audit_tables(manifest, out_dir)
    return {
        "status": "completed",
        "n_rows": int(len(manifest)),
        "output": str(out_dir / "case_manifest.csv"),
        "output_files": [str(path) for path in out_dir.glob("*") if path.is_file()],
    }


def _features(cfg: dict, out_dir: Path) -> dict:
    manifest_path = Path(cfg["output_root"]) / "00_audit" / "case_manifest.csv"
    generated_sets = Path(cfg["output_root"]) / "02_inference" / "pseudo_mask_sets.generated.yaml"
    include_generated = (cfg.get("features", {}) or {}).get("include_generated_pseudo_mask_sets") is not False
    if not manifest_path.exists() or (generated_sets.exists() and include_generated):
        manifest = build_manifest(cfg)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_path, index=False)
    else:
        manifest = pd.read_csv(manifest_path)
    return extract_real_height_features(cfg, manifest, out_dir)


def _training(cfg: dict, out_dir: Path) -> dict:
    manifest_path = Path(cfg["output_root"]) / "00_audit" / "case_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
    else:
        try:
            manifest = build_manifest(cfg)
        except Exception as exc:
            if not bool((cfg.get("training", {}) or {}).get("execute", False)):
                manifest = pd.DataFrame()
                (out_dir / "manifest_diagnostic.json").write_text(
                    json.dumps({"status": "manifest_unavailable", "reason": str(exc)}, indent=2),
                    encoding="utf-8",
                )
            else:
                raise
    return create_training_jobs(cfg, manifest, out_dir)


def _inference(cfg: dict, out_dir: Path) -> dict:
    manifest_path = Path(cfg["output_root"]) / "00_audit" / "case_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else build_manifest(cfg)
    return create_inference_jobs(cfg, manifest, out_dir)


def _evaluate(cfg: dict, out_dir: Path, protocol: str | None, allow_skip: bool) -> dict:
    selected = protocol or cfg.get("evaluation", {}).get("protocols", ["predefined_cv5"])[0]
    cfg["_active_protocol"] = selected
    return run_evaluation(cfg, out_dir, protocol=selected, allow_skip=allow_skip)


def _report(cfg: dict, _: Path) -> dict:
    return write_report(cfg)


def _validate(cfg: dict, _: Path) -> dict:
    report = validate_output_dir(cfg["output_root"])
    return {"status": "completed" if report["status"] == "passed" else "failed", "output_files": [str(Path(cfg["output_root"]) / "validation_report.json")], **report}


def _stage_action(stage: str, cfg: dict) -> Callable[[Path], dict]:
    def action(out_dir: Path) -> dict:
        if stage == "train":
            return _training(cfg, out_dir)
        if stage == "infer":
            return _inference(cfg, out_dir)
        return {"status": "completed", "note": f"{stage} completed with no configured action."}

    return action


def run_stage(
    cfg: dict,
    *,
    stage: str,
    protocol: str | None = None,
    resume: bool = False,
    force: bool = False,
    allow_skip: bool = False,
    feature_family: str | None = None,
) -> dict:
    if feature_family:
        enabled_features = cfg.setdefault("features", {}).setdefault("enabled", [])
        if feature_family not in enabled_features and feature_family in cfg.get("evaluation", {}).get("feature_groups", {}):
            enabled_features.append(feature_family)
        cfg["features"]["enabled"] = [feature_family]
        
        groups = cfg.setdefault("evaluation", {}).setdefault("feature_groups", {})
        if feature_family in groups:
            cfg["evaluation"]["feature_groups"] = {feature_family: groups[feature_family]}
        else:
            raise ValueError(f"Feature family '{feature_family}' is not configured in evaluation.feature_groups")

    out_root = _prepare_run(cfg)

    order = {
        "audit": ["audit"],
        "train": ["train"],
        "infer": ["infer"],
        "features": ["audit", "features"],
        "evaluate": ["evaluate"],
        "report": ["report"],
        "validate-results": ["validate-results"],
        "all": ["audit", "train", "infer", "features", "evaluate", "report"],
        "train-infer-evaluate": ["train", "infer", "features", "evaluate"],
    }[stage]

    results = {}
    for item in order:
        if item == "audit":
            results[item] = _run_with_status(cfg, item, lambda out: _audit(cfg, out), resume=resume, force=force)
        elif item == "features":
            results[item] = _run_with_status(cfg, item, lambda out: _features(cfg, out), resume=resume, force=force)
        elif item == "evaluate":
            protocols = [protocol] if protocol else cfg.get("evaluation", {}).get("protocols", ["predefined_cv5"])
            evaluate_results = {}
            for p in protocols:
                cfg["_active_protocol"] = p
                evaluate_results[p] = _run_with_status(cfg, item, lambda out, p_val=p: _evaluate(cfg, out, p_val, allow_skip), resume=resume, force=force)
            
            from biovertebra.paper1.evaluation.protocols import compile_final_paper_outputs
            out_dir = out_root / STAGE_DIRS[item]
            compile_final_paper_outputs(cfg, out_dir)
            
            results[item] = {"status": "completed", "protocols": evaluate_results}
        elif item == "report":
            results[item] = _run_with_status(cfg, item, lambda out: _report(cfg, out), resume=resume, force=force)
        elif item == "validate-results":
            results[item] = _run_with_status(cfg, item, lambda out: _validate(cfg, out), resume=resume, force=force)
        else:
            results[item] = _run_with_status(cfg, item, _stage_action(item, cfg), resume=resume, force=force)

    summary = {"status": "completed", "stage": stage, "results": results}
    _write_json(out_root / "run_summary.json", summary)
    return summary
