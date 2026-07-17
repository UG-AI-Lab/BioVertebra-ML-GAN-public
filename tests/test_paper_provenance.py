from __future__ import annotations

import json
from pathlib import Path

import yaml
from sklearn.svm import LinearSVC

from biovertebra.gan.cli import load_config_overrides, parse_args
from biovertebra.paper1.evaluation.classifiers import build_classifier
from biovertebra.paper1.fold_generation import PAPER_PAIRED_COMPARISONS
from biovertebra.paper1.prepare_folds import prepare_fold_labels


ROOT = Path(__file__).resolve().parents[1]


def test_recorded_classifier_and_intensity_are_canonical() -> None:
    cfg = yaml.safe_load((ROOT / "configs/paper1/paper_reproduction.yaml").read_text())
    assert cfg["evaluation"]["primary_classifier"] == "linear_svm_balanced"
    assert all(v == ["linear_svm_balanced"] for v in cfg["evaluation"]["feature_group_classifiers"].values())
    assert isinstance(build_classifier("linear_svm_balanced").named_steps["model"], LinearSVC)
    assert parse_args([]).ct_intensity_mode == "uint8"


def test_five_fold_training_config_expands_to_recorded_settings() -> None:
    args = parse_args(["--config", str(ROOT / "configs/paper1/gan_training.yaml")])
    load_config_overrides(args)
    assert args.mode == "train"
    assert args.folds == "all"
    assert args.direction == "BtoA"
    assert args.normal_min_grade == args.normal_max_grade == 0
    assert args.n_epochs == 1200
    assert args.n_epochs_decay == 1000
    assert args.batch_size == 64
    assert args.ignore_cam is True
    assert args.ct_intensity_mode == "uint8"
    assert args.ct_window_min is None and args.ct_window_max is None
    assert args.dataroot.endswith("verse_all_straightened_256x256x64")
    assert not args.dataroot.endswith("/train")

    generation = yaml.safe_load(
        (ROOT / "configs/paper1/fold_generation/paper_reproduction.yaml").read_text()
    )["fold_generation"]
    assert generation["dataroot"].endswith("verse_all_straightened_256x256x64")
    assert not generation["dataroot"].endswith("/train")


def test_generated_paired_comparisons_match_emitted_pseudo_set_names() -> None:
    assert PAPER_PAIRED_COMPARISONS
    for comparison in PAPER_PAIRED_COMPARISONS:
        assert comparison["model_a"]["pseudo_set"] == "gan_DTR"
        assert comparison["model_b"]["pseudo_set"] == "real_only"


def test_prepare_folds_uses_rotating_validation_fold(tmp_path: Path) -> None:
    grades = {"all": {f"case_{i}": i % 4 for i in range(10)}}
    folds = {f"case_{i}": i % 5 for i in range(10)}
    grade_path, fold_path = tmp_path / "grades.json", tmp_path / "folds.json"
    grade_path.write_text(json.dumps(grades))
    fold_path.write_text(json.dumps(folds))
    written = prepare_fold_labels(grade_path, fold_path, tmp_path / "out")
    fold0 = json.loads(written[0].read_text())
    assert set(fold0["test"]) == {"case_0", "case_5"}
    assert set(fold0["val"]) == {"case_1", "case_6"}
    assert len(fold0["train"]) == 6
