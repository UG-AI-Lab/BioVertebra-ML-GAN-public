from __future__ import annotations

from pathlib import Path

import numpy as np


MASK_EXTENSIONS = (".nii.gz", ".nii", ".npy", ".npz")


def resolve_mask_path(mask_dir: str | Path, case_id: str) -> Path | None:
    root = Path(mask_dir)
    if not root.exists():
        return None

    candidates = []
    for suffix in MASK_EXTENSIONS:
        candidates.append(root / f"{case_id}{suffix}")
        candidates.append(root / f"{case_id}_seg{suffix}")
        candidates.append(root / f"{case_id}_label{suffix}")

    for path in candidates:
        if path.exists():
            return path

    matches = []
    for suffix in MASK_EXTENSIONS:
        matches.extend(root.rglob(f"{case_id}*{suffix}"))
    return sorted(matches)[0] if matches else None


def load_mask(path: str | Path) -> np.ndarray:
    source = Path(path)
    name = source.name.lower()
    if name.endswith(".npy"):
        return np.load(source)
    if name.endswith(".npz"):
        data = np.load(source)
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        return data[key]
    if name.endswith(".nii") or name.endswith(".nii.gz"):
        import nibabel as nib

        return np.asarray(nib.load(str(source)).get_fdata())
    raise ValueError(f"Unsupported mask format: {source}")


def as_binary_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype == bool:
        return arr
    return arr > threshold
