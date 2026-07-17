from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import yaml


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _expand_string(value: str, variables: Mapping[str, str]) -> str:
    out = value
    for key, repl in variables.items():
        out = out.replace("${" + key + "}", repl)
    return os.path.expandvars(os.path.expanduser(out))


def _expand(value: Any, variables: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _expand_string(value, variables)
    if isinstance(value, list):
        return [_expand(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v, variables) for k, v in value.items()}
    return value


def load_config(config_path: str | Path, profile: str = "default") -> dict:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must contain a mapping: {path}")

    profiles = raw.pop("profiles", {}) or {}
    if profile in profiles:
        raw = _deep_merge(raw, profiles[profile] or {})

    initial = {"config_dir": str(path.parent), "profile": profile}
    repo_root_value = raw.get("repo_root")
    if isinstance(repo_root_value, str):
        repo_root_value = _expand_string(repo_root_value, initial)
    repo_root = Path(repo_root_value or path.parents[2]).resolve()
    variables = {
        "repo_root": str(repo_root),
        "config_dir": str(path.parent),
        "profile": profile,
    }
    cfg = _expand(raw, variables)
    cfg["repo_root"] = str(repo_root)
    cfg["profile"] = profile
    cfg["config_path"] = str(path)

    project = cfg.setdefault("project", {})
    project.setdefault("name", "paper1_pseudohealthy_value")
    project.setdefault("seed", 42)
    project.setdefault("strict", False)
    project.setdefault("output_root", str(repo_root / "outputs" / "paper1" / profile))
    cfg["output_root"] = project["output_root"]
    return cfg


def write_config_snapshot(cfg: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config_snapshot.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

