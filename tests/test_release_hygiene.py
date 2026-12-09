from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def _tracked_files() -> list[Path]:
    if (REPO_ROOT / ".git").exists():
        output = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=REPO_ROOT
        )
        return [REPO_ROOT / item.decode() for item in output.split(b"\0") if item]

    excluded_roots = {"outputs", "logs", ".pytest_cache", "__pycache__"}
    files = []
    for path in REPO_ROOT.rglob("*"):
        relative = path.relative_to(REPO_ROOT)
        if not path.is_file() or any(part in excluded_roots for part in relative.parts):
            continue
        if relative.parts[:1] == ("experiments",) and relative.as_posix() != "experiments/README.md":
            continue
        files.append(path)
    return files


def test_no_patient_image_or_rating_files_are_tracked() -> None:
    forbidden_names = {
        "Genant_Fractures_thoracolumbar_reference.csv",
        "verse_all_clean_labels.json",
        "verse_fracture_labels_split_v4.json",
    }
    forbidden_suffixes = (".nii", ".nii.gz", ".mha", ".mhd", ".dcm")
    offenders = []
    for path in _tracked_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.name in forbidden_names or rel.lower().endswith(forbidden_suffixes):
            offenders.append(rel)
    assert not offenders, f"Patient data or grade files are tracked: {offenders}"


def test_tracked_text_has_no_machine_local_paths() -> None:
    forbidden = ["/" + "srv/", "/" + "home/conda/", "file:" + "///home/"]
    offenders = []
    for path in _tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if any(token in text for token in forbidden):
            offenders.append(path.relative_to(REPO_ROOT).as_posix())
    assert not offenders, f"Machine-local paths are tracked: {offenders}"


def test_grade_free_fold_manifest() -> None:
    path = REPO_ROOT / "reproduction_reference/folds/verse_all_predefined_folds.json"
    folds = json.loads(path.read_text(encoding="utf-8"))
    assert len(folds) == 3598
    assert set(folds.values()) == {0, 1, 2, 3, 4}
    assert all(isinstance(case_id, str) and case_id for case_id in folds)


def test_historical_config_preserves_readouts_and_public_fold_manifest() -> None:
    path = REPO_ROOT / "configs/paper1/paper_reproduction.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["features"]["enabled"] == [
        "real_height",
        "original_healthivert_rhlv_svm",
        "real_height_plus_original_healthivert",
        "optimized_rhlv_svm",
        "robust_lr_rhlv_svm",
        "legacy_aux_rhlv_svm",
    ]
    assert config["evaluation"]["protocols"] == [
        "predefined_cv5",
        "direct_binary_ge2",
    ]
    assert config["evaluation"]["primary_classifier"] == "linear_svm_balanced"
    assert config["project"]["strict"] is True
    template = config["training_presets"]["gan_grade0_contextual_attention"]["command_template"]
    assert "--ct_intensity_mode uint8" in template
    assert "hu_window_float" not in template
    for method in config["inference"]["methods"].values():
        assert "--failure_policy previous_fake" in method["command_template"]
    fold_path = config["paths"]["predefined_folds"]["all"]
    assert "reproduction_reference/folds/verse_all_predefined_folds.json" in fold_path
