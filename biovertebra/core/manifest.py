from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


def make_manifest(config: dict, command: list[str] | None = None, workflow: str = "") -> dict[str, Any]:
    return {
        "created_at": datetime.now().isoformat(),
        "workflow": workflow,
        "config_path": config.get("config_path", ""),
        "profile": config.get("profile", ""),
        "command": command or [],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit(config.get("repo_root", ".")),
    }


def _git_commit(repo_root: str) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def write_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
