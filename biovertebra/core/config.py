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
    out = os.path.expandvars(os.path.expanduser(out))
    return out


def _expand_paths(value: Any, variables: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _expand_string(value, variables)
    if isinstance(value, list):
        return [_expand_paths(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: _expand_paths(v, variables) for k, v in value.items()}
    return value


def load_paper_config(config_path: str | Path, profile: str = "local_windows") -> dict:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must contain a mapping: {path}")

    profiles = raw.pop("profiles", {}) or {}
    profile_cfg = profiles.get(profile, {})
    if profile and profile not in profiles:
        raise KeyError(f"Profile '{profile}' not found in {path}")

    cfg = _deep_merge(raw, profile_cfg)
    initial_variables = {
        "config_dir": str(path.parent),
        "profile": profile,
    }
    repo_root_value = cfg.get("repo_root")
    if isinstance(repo_root_value, str):
        repo_root_value = _expand_string(repo_root_value, initial_variables)
    repo_root = Path(repo_root_value or path.parents[2]).resolve()
    variables = {
        "repo_root": str(repo_root),
        "config_dir": str(path.parent),
        "profile": profile,
    }
    cfg = _expand_paths(cfg, variables)
    cfg["repo_root"] = str(repo_root)
    cfg["profile"] = profile
    cfg["config_path"] = str(path)
    return cfg
