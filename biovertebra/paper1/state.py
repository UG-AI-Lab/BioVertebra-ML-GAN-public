from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config_hash(cfg: dict) -> str:
    payload = yaml.safe_dump(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: str | Path) -> str | None:
    source = Path(path)
    if not source.exists() or not source.is_file():
        return None
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def status_path(output_root: str | Path, stage: str) -> Path:
    safe_stage = str(stage).replace("/", "_").replace("\\", "_")
    return Path(output_root) / "state" / f"{safe_stage}.status.json"


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(target)


def read_status(output_root: str | Path, stage: str) -> dict[str, Any] | None:
    path = status_path(output_root, stage)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _configured_stale_reuse_allowed(cfg: dict | None) -> bool:
    if not cfg:
        return False
    for section in ("state", "runtime", "resume"):
        value = (cfg.get(section, {}) or {}).get("allow_stale_stage_reuse")
        if value is not None:
            return bool(value)
    return False


def _output_file_exists(output_root: str | Path, filename: str) -> bool:
    path = Path(filename)
    if path.exists():
        return True
    if not path.is_absolute():
        return (Path(output_root) / path).exists()
    return False


def stage_incomplete_reasons(output_root: str | Path, stage: str, cfg: dict | None = None) -> list[str]:
    status = read_status(output_root, stage)
    if status is None:
        return ["missing_state_status"]

    reasons: list[str] = []
    if status.get("status") != "completed":
        reasons.append(f"status_not_completed:{status.get('status')}")

    if cfg is not None and not _configured_stale_reuse_allowed(cfg):
        recorded_hash = status.get("config_hash")
        current_hash = config_hash(cfg)
        if recorded_hash != current_hash:
            reasons.append("config_hash_mismatch" if recorded_hash else "config_hash_missing")

    missing = [str(path) for path in status.get("output_files", []) or [] if not _output_file_exists(output_root, str(path))]
    if missing:
        reasons.append(f"missing_output_files:{len(missing)}")

    try:
        n_expected = int(status.get("n_expected", 0) or 0)
        n_completed = int(status.get("n_completed", 0) or 0)
    except Exception:
        reasons.append("invalid_completion_counts")
    else:
        if n_expected > 0 and n_completed < n_expected:
            reasons.append(f"incomplete_counts:{n_completed}/{n_expected}")

    return reasons


def stage_is_complete(output_root: str | Path, stage: str, cfg: dict | None = None) -> bool:
    return not stage_incomplete_reasons(output_root, stage, cfg)


def write_running(output_root: str | Path, stage: str, cfg: dict, input_hashes: dict | None = None) -> dict:
    payload = {
        "stage": stage,
        "status": "running",
        "started_utc": _now(),
        "completed_utc": None,
        "config_hash": config_hash(cfg),
        "input_hashes": input_hashes or {},
        "output_files": [],
        "n_expected": 0,
        "n_completed": 0,
        "error": None,
    }
    atomic_write_json(status_path(output_root, stage), payload)
    return payload


def write_completed(
    output_root: str | Path,
    stage: str,
    cfg: dict,
    output_files: list[str] | None = None,
    *,
    n_expected: int = 0,
    n_completed: int = 0,
    input_hashes: dict | None = None,
) -> dict:
    files = [str(path) for path in output_files or []]
    payload = {
        "stage": stage,
        "status": "completed",
        "started_utc": (read_status(output_root, stage) or {}).get("started_utc"),
        "completed_utc": _now(),
        "config_hash": config_hash(cfg),
        "input_hashes": input_hashes or {},
        "output_files": files,
        "n_expected": int(n_expected or len(files)),
        "n_completed": int(n_completed or len([p for p in files if Path(p).exists()])),
        "error": None,
    }
    atomic_write_json(status_path(output_root, stage), payload)
    return payload


def write_failed(output_root: str | Path, stage: str, cfg: dict, error: Exception | str) -> dict:
    payload = {
        "stage": stage,
        "status": "failed",
        "started_utc": (read_status(output_root, stage) or {}).get("started_utc"),
        "completed_utc": _now(),
        "config_hash": config_hash(cfg),
        "input_hashes": {},
        "output_files": [],
        "n_expected": 0,
        "n_completed": 0,
        "error": str(error),
    }
    atomic_write_json(status_path(output_root, stage), payload)
    return payload


def write_skipped(output_root: str | Path, stage: str, cfg: dict, reason: str) -> dict:
    payload = {
        "stage": stage,
        "status": "skipped",
        "started_utc": None,
        "completed_utc": _now(),
        "config_hash": config_hash(cfg),
        "input_hashes": {},
        "output_files": [],
        "n_expected": 0,
        "n_completed": 0,
        "error": reason,
    }
    atomic_write_json(status_path(output_root, stage), payload)
    return payload
