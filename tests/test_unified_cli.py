from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from biovertebra import __version__
from biovertebra.cli import COMMANDS, main


ROOT = Path(__file__).resolve().parents[1]


def test_package_installs_only_unified_executable() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts = text.split("[project.scripts]", 1)[1].split("[", 1)[0]
    entries = [line.strip() for line in scripts.splitlines() if line.strip()]
    assert entries == ['biovertebra = "biovertebra.cli:main"']


def test_unified_help_lists_public_workflows() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "biovertebra", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    for command in COMMANDS:
        assert command in result.stdout


def test_historical_reproduction_help_points_to_jbhi() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "biovertebra", "reproduce-paper", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    help_text = " ".join(result.stdout.split())
    assert "historical five-generator workflow" in help_text
    assert "python -m biovertebra.jbhi" in help_text


def test_source_checkout_reports_package_version() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "biovertebra", "--version"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"biovertebra {__version__}"


def test_prepare_folds_dispatches_through_unified_cli(tmp_path: Path) -> None:
    grades = {"all": {f"case_{index}": index % 4 for index in range(10)}}
    folds = {f"case_{index}": index % 5 for index in range(10)}
    grades_path = tmp_path / "grades.json"
    folds_path = tmp_path / "folds.json"
    output_root = tmp_path / "prepared"
    grades_path.write_text(json.dumps(grades), encoding="utf-8")
    folds_path.write_text(json.dumps(folds), encoding="utf-8")

    result = main(
        [
            "prepare-folds",
            "--grades",
            str(grades_path),
            "--folds",
            str(folds_path),
            "--output-root",
            str(output_root),
        ]
    )

    assert result == 0
    assert sorted(path.name for path in output_root.iterdir()) == [f"fold_{i}" for i in range(5)]


def test_single_model_training_interface_is_exposed() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "biovertebra", "train-gan", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("usage: biovertebra train-gan")
    assert "--grade_json" in result.stdout
    assert "--fold_root" in result.stdout
    assert "--folds" in result.stdout
