from __future__ import annotations

import json

import nibabel as nib

from biovertebra.sample_five_fold import create_sample_five_fold_dataset


def _patient(case_id: str) -> str:
    return case_id.rsplit("_", 1)[0]


def test_sample_dataset_matches_five_fold_training_structure(tmp_path) -> None:
    root = tmp_path / "sample"
    manifest = create_sample_five_fold_dataset(root, shape=(48, 48, 4))

    assert manifest["n_patients"] == 10
    assert manifest["n_cases"] == 40
    assert manifest["folds"] == 5
    assert manifest["grade_counts"] == {"0": 10, "1": 10, "2": 10, "3": 10}

    for folder in ("CT", "label", "mask_2d"):
        assert len(list((root / "straightened" / folder).glob("*.nii"))) == 40

    for fold in range(5):
        split = json.loads((root / "folds" / f"fold_{fold}" / "labels.json").read_text())
        assert [len(split[name]) for name in ("train", "val", "test")] == [24, 8, 8]
        patient_sets = {name: {_patient(case) for case in split[name]} for name in split}
        assert patient_sets["train"].isdisjoint(patient_sets["val"])
        assert patient_sets["train"].isdisjoint(patient_sets["test"])
        assert patient_sets["val"].isdisjoint(patient_sets["test"])
        assert [sum(grade == 0 for grade in split[name].values()) for name in ("train", "val", "test")] == [6, 2, 2]

    case = "sample-p000_17.nii"
    assert nib.load(root / "straightened" / "CT" / case).shape == (48, 48, 4)
    assert nib.load(root / "straightened" / "label" / case).shape == (48, 48, 4)
