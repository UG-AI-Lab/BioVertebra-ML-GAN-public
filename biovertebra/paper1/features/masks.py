from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from biovertebra.measurements.masks import as_binary_mask

from biovertebra.paper1.data.variants import target_id_from_case_id


def isolate_real_target(mask: np.ndarray, case_id: str, mode: str = "target_id_from_case_id") -> tuple[np.ndarray, list[str]]:
    target_id = target_id_from_case_id(case_id)
    if mode != "target_id_from_case_id":
        raise ValueError(f"Unsupported real target mode: {mode}")
    return np.asarray(mask) == target_id, []


def _largest_component(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage

        labels, n_labels = ndimage.label(mask)
        if n_labels < 1:
            return np.zeros_like(mask, dtype=bool)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        return labels == int(counts.argmax())
    except Exception:
        return as_binary_mask(mask)


def isolate_fake_target(
    mask: np.ndarray,
    case_id: str,
    mode: str = "auto_target_id_or_255",
    *,
    allowed_modes: Iterable[str] | None = None,
    warn_on_largest_component: bool = True,
) -> tuple[np.ndarray, list[str], str]:
    arr = np.asarray(mask)
    target_id = target_id_from_case_id(case_id)
    allowed = set(allowed_modes or ["target_id_from_case_id", "value_255", "binary_nonzero", "largest_component_nonzero"])
    warnings: list[str] = []

    def ensure_allowed(selected: str) -> None:
        if selected not in allowed:
            raise ValueError(f"Fake target mode '{selected}' is not allowed by config")

    if mode == "target_id":
        mode = "target_id_from_case_id"
    if mode == "value_255":
        ensure_allowed(mode)
        return arr == 255, warnings, mode
    if mode == "target_id_from_case_id":
        ensure_allowed(mode)
        return arr == target_id, warnings, mode
    if mode == "binary_nonzero":
        ensure_allowed(mode)
        return as_binary_mask(arr), warnings, mode
    if mode == "largest_component_nonzero":
        ensure_allowed(mode)
        if warn_on_largest_component:
            warnings.append("largest_component_nonzero_fake_target_fallback")
        return _largest_component(as_binary_mask(arr)), warnings, mode
    if mode == "auto_target_id_or_255":
        if np.any(arr == target_id):
            ensure_allowed("target_id_from_case_id")
            return arr == target_id, warnings, "target_id_from_case_id"
        if np.any(arr == 255):
            ensure_allowed("value_255")
            return arr == 255, warnings, "value_255"
        ensure_allowed("largest_component_nonzero")
        if warn_on_largest_component:
            warnings.append("largest_component_nonzero_fake_target_fallback")
        return _largest_component(as_binary_mask(arr)), warnings, "largest_component_nonzero"
    raise ValueError(f"Unsupported fake target mode: {mode}")

