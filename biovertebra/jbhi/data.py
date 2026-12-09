"""Coordinate and cohort contracts for the frozen Paper 1 inputs."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from biovertebra.measurements.rhlv import RHLVConfig, _original_legacy_rhlv_with_opts, measure_real_shape

SHAPE = (256, 256, 64)
FOLDS = tuple(range(5))
SEEDS = (42, 43, 44)
REGIONS = ("anterior", "middle", "posterior")
ADDED = ["original_pre_rhlv", "original_mid_rhlv", "original_post_rhlv"]
REAL = [
    "real_volume", "real_bbox_si", "real_bbox_ap", "real_bbox_lr",
    "real_height_all", "real_height_anterior", "real_height_middle",
    "real_height_posterior", "real_height_min", "real_height_max",
    "real_height_ratio_min_max", "real_height_anterior_posterior_ratio",
    "real_height_middle_end_ratio", "vertebra_level", "region_thoracic", "region_lumbar",
]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def case_level(case):
    if not isinstance(case, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*_[0-9]{1,2}", case) is None:
        raise ValueError("Expected case identifier of the form SERIES_LEVEL")
    level = int(case.rsplit("_", 1)[1])
    if not 8 <= level <= 25:
        raise ValueError("Expected a thoracolumbar target (VerSe IDs 8–25)")
    return level


def case_id(path):
    path = Path(path)
    name = path.name
    if not name.endswith((".nii", ".nii.gz")):
        raise ValueError("Input images must be NIfTI files")
    return name.removesuffix(".gz").removesuffix(".nii")


def case_file(root, kind, case):
    paths = [Path(root) / kind / (case + ext) for ext in (".nii", ".nii.gz")]
    present = [p for p in paths if p.is_file()]
    if len(present) != 1:
        raise ValueError(f"Expected exactly one {kind} NIfTI for {case}; found {len(present)}")
    return present[0]


def load_crop(ct_path, label_path):
    from biovertebra.evaluation.sagittal_eval import _ct_to_u8

    case = case_id(label_path)
    if case_id(ct_path) != case:
        raise ValueError("CT and label filenames must identify the same target")
    level = case_level(case)
    ct_image, label_image = nib.load(ct_path), nib.load(label_path)
    for image in (ct_image, label_image):
        if (image.shape != SHAPE or not np.allclose(image.affine, np.eye(4), rtol=0, atol=1e-8)
                or not np.allclose(image.header.get_zooms(), (1, 1, 1), rtol=0, atol=1e-8)):
            raise ValueError(f"{case}: expected the 1-mm straightened SI/AP/LR grid; not native CT")
    ct, labels = (image.get_fdata(dtype=np.float32) for image in (ct_image, label_image))
    if not np.isfinite(ct).all() or ct.min() < 0 or ct.max() > 255:
        raise ValueError(f"{case}: CT must be pre-windowed to [0, 255]")
    if (not np.isfinite(labels).all() or labels.min() < 0 or labels.max() > 32767
            or not np.array_equal(labels, np.rint(labels)) or not (labels == level).any()):
        raise ValueError(f"{case}: invalid integer labels or missing filename target")
    return _ct_to_u8(ct), labels.astype(np.int32), level


def crop_digest(ct, labels):
    """Hash the arrays actually consumed by inference, independent of NIfTI compression."""
    result = hashlib.sha256(np.ascontiguousarray(ct, dtype=np.uint8).tobytes())
    result.update(np.ascontiguousarray(labels, dtype="<i2").tobytes())
    return result.hexdigest()


def observed_features(labels, level):
    values = measure_real_shape(labels == level)
    values.update(vertebra_level=level, region_thoracic=int(8 <= level <= 19),
                  region_lumbar=int(20 <= level <= 24))
    return {name: values[name] for name in REAL}


def regional_losses(observed, reference, *, apply_scaling=True):
    """Return the signed features; require qualifying columns in both masks."""
    if observed.shape != reference.shape or observed.ndim != 3:
        raise ValueError("Observed/reference mask geometry differs")
    details = _original_legacy_rhlv_with_opts(
        observed, reference, RHLVConfig(), apply_scaling=apply_scaling, prefix="original", report_support=True)
    features, regional = {}, {}
    for region, name in zip(REGIONS, ADDED):
        count_obs = details[f"observed_{region}_columns"]
        count_ref = details[f"reference_{region}_columns"]
        valid = count_obs > 0 and count_ref > 0
        features[name] = float(details[name]) if valid else np.nan
        regional[region] = dict(
            observed_mm=details[f"observed_{region}_height"] if count_obs else None,
            reference_mm=details[f"reference_{region}_height"] if count_ref else None,
            observed_columns=count_obs, reference_columns=count_ref,
            relative_loss=features[name] if valid else None)
    return features, regional


def fold_pair(outer, patient_fold):
    """The required excluded pair for one classifier-development or test target."""
    if outer not in FOLDS or patient_fold not in FOLDS:
        raise ValueError("Fold outside the five registered patient groups")
    partner = (outer + 1) % len(FOLDS) if outer == patient_fold else patient_fold
    return tuple(sorted((outer, partner)))


def canonical(series):
    return re.sub(r"_series\d+$", "", series)
