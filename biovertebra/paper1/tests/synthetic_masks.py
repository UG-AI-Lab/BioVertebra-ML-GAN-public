from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from biovertebra.core.records import load_grade_records
from biovertebra.measurements.masks import load_mask
from biovertebra.paper1.data.variants import enabled_dataset_variants, target_id_from_case_id
from biovertebra.paper1.features.masks import isolate_real_target


def _cuboid(height: int, ap: int = 16, lr: int = 16, shape: tuple[int, int, int] = (32, 24, 24), value: int = 1) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    si0 = (shape[0] - height) // 2
    ap0 = (shape[1] - ap) // 2
    lr0 = (shape[2] - lr) // 2
    mask[si0 : si0 + height, ap0 : ap0 + ap, lr0 : lr0 + lr] = value
    return mask


def ensure_synthetic_smoke_data(cfg: dict) -> dict:
    synthetic_cfg = cfg.setdefault("synthetic", {})
    root = Path(synthetic_cfg.get("root", Path(cfg["output_root"]) / "synthetic_data"))
    real_dir = root / "real_masks"
    pseudo_dir = root / "pseudo_masks" / "gan_lc_target_only"
    real_dir.mkdir(parents=True, exist_ok=True)
    pseudo_dir.mkdir(parents=True, exist_ok=True)

    grade_by_split: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    fold_rows = []
    patients = ["smokeP001", "smokeP002", "smokeP003"]
    levels = [8, 12, 20, 22]
    for fold, patient in enumerate(patients):
        split = ["train", "val", "test"][fold]
        for grade, level in enumerate(levels):
            case_id = f"{patient}_{level}"
            height = 24 - grade * 3
            np.save(real_dir / f"{case_id}.npy", _cuboid(height, value=level))
            np.save(pseudo_dir / f"{case_id}.npy", _cuboid(24, value=255))
            grade_by_split[split][case_id] = grade
            fold_rows.append({"case_id": case_id, "fold": fold})

    grade_json = root / "grades.json"
    fold_json = root / "folds.json"
    grade_json.write_text(json.dumps(grade_by_split, indent=2), encoding="utf-8")
    fold_json.write_text(json.dumps(fold_rows, indent=2), encoding="utf-8")

    cfg.setdefault("paths", {})
    cfg["paths"]["grade_json"] = str(grade_json)
    cfg["paths"]["real_mask_dir"] = str(real_dir)
    cfg["paths"]["predefined_folds"] = {"all": str(fold_json), "thoracic": str(fold_json), "lumbar": str(fold_json)}
    cfg["dataset_variants"] = [
        {
            "name": "synthetic_smoke",
            "enabled": True,
            "role": "primary",
            "ct_dir": "",
            "label_dir": str(real_dir),
            "grade_json": str(grade_json),
            "crop_shape": [32, 24, 24],
            "axes": {"si_axis": 0, "ap_axis": 1, "lr_axis": 2},
            "affine_policy": "identity_ignore",
            "spacing": {"source": "config", "values": [1.0, 1.0, 1.0], "units": "voxel"},
        }
    ]
    cfg["pseudo_mask_sets"] = [
        {
            "name": "gan_lc_target_only",
            "method_family": "gan",
            "path": str(pseudo_dir),
            "enabled": True,
        }
    ]
    return {"root": str(root), "grade_json": str(grade_json), "fold_json": str(fold_json)}


def _expand_si(mask: np.ndarray, fraction: float, si_axis: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    coords = np.argwhere(out)
    if coords.size == 0:
        return out
    lo = int(coords[:, si_axis].min())
    hi = int(coords[:, si_axis].max()) + 1
    height = max(1, hi - lo)
    pad = max(1, int(round(height * fraction)))
    slicer = [slice(None)] * out.ndim
    slicer[si_axis] = slice(max(0, lo - pad), min(out.shape[si_axis], hi + pad))
    support = np.any(out, axis=tuple(ax for ax in range(out.ndim) if ax != si_axis), keepdims=True)
    expanded = np.zeros_like(out)
    expanded[tuple(slicer)] = True
    return expanded & np.broadcast_to(support, out.shape)


def ensure_smoke_pseudo_data(cfg: dict) -> dict | None:
    smoke_cfg = cfg.get("smoke_pseudo", {}) or {}
    if not smoke_cfg.get("enabled", False):
        return None
    variants = enabled_dataset_variants(cfg)
    if not variants:
        return None
    variant = variants[0]
    out_dir = Path(smoke_cfg.get("output_dir", Path(cfg["output_root"]) / "smoke_pseudo" / smoke_cfg.get("output_name", "smoke_known_pseudo") / "label_fake"))
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_grade_records(variant["grade_json"])
    si_axis = int(variant.get("axes", {}).get("si_axis", 0))
    label_dir = Path(variant["label_dir"])
    grade_to_fraction = {0: 0.0, 1: 0.10, 2: 0.25, 3: 0.40}

    for row in records.itertuples(index=False):
        source = label_dir / f"{row.case_id}.npy"
        if not source.exists():
            source = next(iter(label_dir.glob(f"{row.case_id}.*")), None)
        if source is None:
            continue
        real = load_mask(source)
        target, _ = isolate_real_target(real, row.case_id)
        fake = _expand_si(target, grade_to_fraction.get(int(row.true_grade), 0.0), si_axis)
        np.save(out_dir / f"{row.case_id}.npy", fake.astype(np.uint8) * 255)

    existing = [dict(item) for item in cfg.get("pseudo_mask_sets", []) or []]
    name = smoke_cfg.get("output_name", "smoke_known_pseudo")
    if name not in {item.get("name") for item in existing}:
        existing.append(
            {
                "name": name,
                "method_family": "smoke_test_only",
                "not_for_paper_claims": True,
                "path": str(out_dir),
                "enabled": True,
                "fake_target_policy": "auto_target_id_or_255",
            }
        )
        cfg["pseudo_mask_sets"] = existing
    return {"output_dir": str(out_dir), "n_cases": int(len(records)), "target_id_example": target_id_from_case_id(records.iloc[0]["case_id"])}
