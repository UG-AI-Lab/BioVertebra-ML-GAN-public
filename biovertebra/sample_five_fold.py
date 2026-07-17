"""Create a synthetic five-fold fixture without importing the PyTorch stack."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from biovertebra.paper1.prepare_folds import prepare_fold_labels


DEFAULT_OUTPUT_ROOT = Path("experiments/data/sample_5fold_training")
LEVELS_AND_GRADES = ((17, 0), (18, 1), (19, 2), (20, 3))


def _synthetic_case(
    *,
    patient_index: int,
    level: int,
    grade: int,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width, depth = shape
    row, col = np.ogrid[:height, :width]
    center_row = height // 2 + (patient_index % 3) - 1
    center_col = width // 2 + ((patient_index + level) % 5) - 2
    radius_row = max(7, 14 - 2 * grade)
    radius_col = max(14, width // 6 - grade)
    body_2d = (
        ((row - center_row) / float(radius_row)) ** 2
        + ((col - center_col) / float(radius_col)) ** 2
        <= 1.0
    )

    ct = np.empty(shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.int16)
    mask_2d = np.zeros(shape, dtype=np.uint8)
    base = 25.0 + 45.0 * row / max(height - 1, 1) + 20.0 * col / max(width - 1, 1)
    for z_index in range(depth):
        slice_ct = np.clip(base + patient_index + 2 * z_index, 0, 255)
        slice_ct = np.asarray(slice_ct, dtype=np.uint8)
        slice_ct[body_2d] = np.uint8(min(220, 145 + 8 * grade + z_index))
        ct[:, :, z_index] = slice_ct
        if 0 < z_index < depth - 1:
            labels[:, :, z_index][body_2d] = level
            mask_2d[:, :, z_index][body_2d] = 255
    return ct, labels, mask_2d


def create_sample_five_fold_dataset(
    output_root: str | Path,
    *,
    n_patients: int = 10,
    shape: tuple[int, int, int] = (256, 256, 8),
    overwrite: bool = False,
) -> dict[str, object]:
    if n_patients < 10 or n_patients % 5:
        raise ValueError("n_patients must be a multiple of five and at least 10")
    if len(shape) != 3 or min(shape) < 4:
        raise ValueError(f"shape must contain three dimensions of at least four voxels: {shape}")
    if shape[0] < 48 or shape[1] < 48:
        raise ValueError("height and width must both be at least 48 for valid GAN masks")

    root = Path(output_root)
    if root.exists() and any(root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output root is not empty: {root}. Pass --overwrite to replace it.")
        shutil.rmtree(root)

    dataset_root = root / "straightened"
    folders = {name: dataset_root / name for name in ("CT", "label", "mask_2d")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    grades: dict[str, int] = {}
    assignments: dict[str, int] = {}
    affine = np.eye(4, dtype=np.float32)
    for patient_index in range(n_patients):
        patient_id = f"sample-p{patient_index:03d}"
        patient_fold = patient_index % 5
        for level, grade in LEVELS_AND_GRADES:
            case_id = f"{patient_id}_{level}"
            ct, labels, mask_2d = _synthetic_case(
                patient_index=patient_index,
                level=level,
                grade=grade,
                shape=shape,
            )
            nib.save(nib.Nifti1Image(ct, affine), folders["CT"] / f"{case_id}.nii")
            nib.save(nib.Nifti1Image(labels, affine), folders["label"] / f"{case_id}.nii")
            nib.save(nib.Nifti1Image(mask_2d, affine), folders["mask_2d"] / f"{case_id}.nii")
            grades[case_id] = grade
            assignments[case_id] = patient_fold

    grades_path = root / "grades.json"
    assignments_path = root / "predefined_folds.json"
    grades_path.write_text(json.dumps({"all": grades}, indent=2) + "\n", encoding="utf-8")
    assignments_path.write_text(json.dumps(assignments, indent=2) + "\n", encoding="utf-8")
    fold_paths = prepare_fold_labels(grades_path, assignments_path, root / "folds")

    manifest: dict[str, object] = {
        "dataset_root": str(dataset_root.resolve()),
        "fold_root": str((root / "folds").resolve()),
        "grades": str(grades_path.resolve()),
        "predefined_folds": str(assignments_path.resolve()),
        "n_patients": n_patients,
        "n_cases": len(grades),
        "shape": list(shape),
        "folds": len(fold_paths),
        "split_rule": "outer fold k=test; (k+1) mod 5=validation; remaining folds=train",
        "grade_counts": {str(grade): sum(value == grade for value in grades.values()) for grade in range(4)},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _shape(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part.strip()) for part in value.split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected HEIGHT,WIDTH,DEPTH")
    return parts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create a deterministic paper-structured five-fold GAN training sample."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--n-patients", type=int, default=10)
    parser.add_argument("--shape", type=_shape, default=(256, 256, 8))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = create_sample_five_fold_dataset(
        args.output_root,
        n_patients=args.n_patients,
        shape=args.shape,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
