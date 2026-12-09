"""Build the frozen Paper 1 cohort from the subject-based VerSe releases."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from pathlib import Path
import re
import tempfile

from biovertebra.preprocessing.verse import research_builder as verse

from .data import canonical, digest, json_digest, read_json, write_json


FIELDS = ["series", "scan", "source_partition", "ct_filename", "label_filename"]
PARTITIONS = {"train": "01_training", "val": "02_validation", "test": "03_test"}


def read_registry(manifest, expected_series):
    with Path(manifest).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected native series manifest columns")
        rows = list(reader)
    series = {row["series"] for row in rows}
    scans = {row["scan"] for row in rows}
    if series != expected_series or len(rows) != len(series) or len(rows) != len(scans):
        raise ValueError("Native series registry does not uniquely cover the recorded cohort")
    for row in rows:
        subject = canonical(row["series"])
        if not re.fullmatch(r"sub-verse\d+(?:_series\d+)?", row["series"]):
            raise ValueError("Unexpected series name in the native manifest")
        if row["source_partition"] not in PARTITIONS or not re.fullmatch(r"verse\d+", row["scan"]):
            raise ValueError("Unexpected scan identifier or source partition")
        for field, suffix in (("ct_filename", "_ct.nii.gz"), ("label_filename", "_seg-vert_msk.nii.gz")):
            value = row[field]
            if (not value.startswith(subject) or not value.endswith(suffix) or "/" in value or "\\" in value):
                raise ValueError("Expected a native filename without a directory")
        if verse.label_key_from_ct_base(verse.strip_nii_gz(row["ct_filename"]), subject) != row["scan"]:
            raise ValueError("Native CT identifier disagrees with the annotation key")
    return rows


def locate_pairs(rows, native_roots):
    """Select the first release with a complete matching pair; reject ambiguity within it."""
    candidates = {}
    expected = {(canonical(row["series"]), row["ct_filename"]): row for row in rows}
    for root in native_roots:
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        found = {}
        dirs = {d for d in root.rglob("rawdata") if d.is_dir()}
        if root.name == "rawdata":
            dirs.add(root)
        for raw in sorted(dirs):
            for ct in raw.glob("sub-*/*.nii.gz"):
                row = expected.get((ct.parent.name, ct.name))
                if row is None or row["series"] in candidates:
                    continue
                mask = raw.parent / "derivatives" / ct.parent.name / row["label_filename"]
                if not mask.is_file() or not ct.is_file():
                    continue
                if row["series"] in found:
                    raise ValueError(f"Multiple matching pairs for {row['series']} in one input root")
                found[row["series"]] = (ct, mask)
        candidates.update(found)
    missing = [row["series"] for row in rows if row["series"] not in candidates]
    if missing:
        raise ValueError(f"Missing {len(missing)} recorded native CT/mask pairs: {', '.join(missing[:10])}")
    return candidates


def _make_scan(row, pair):
    subject = canonical(row["series"])
    split = row["source_partition"]
    ct, mask = pair
    return verse.Scan(
        split_folder=PARTITIONS[split], split_key=split, subject_folder=subject, subject_key=verse.subject_key(subject),
        ct_path=ct, seg_path=mask, ctd_path=None, raw_json_path=None, snapshot_path=None,
        ct_base=verse.strip_nii_gz(ct), seg_base=verse.strip_nii_gz(mask).removesuffix("_seg-vert_msk"),
        label_key=row["scan"], label_verse_id_numeric=int(row["scan"].removeprefix("verse")), is_gl=False,
        canonical_series_name=row["series"],
    )


def _classify(job):
    scan, annotation, cfg = job
    info, labels = verse.classify_scan(scan, {scan.label_key: annotation}, cfg)
    if not info["kept_scan"]:
        raise ValueError(f"Recorded scan {scan.canonical_series_name} no longer meets cohort criteria")
    return scan, {value["json_key"]: int(value["grade"]) for value in labels if value["included_in_clean_json"]}


def _copy(job):
    scan, cfg = job
    verse.copy_scan(scan, {"kept_scan": True}, cfg)


def build(native_roots, annotations, reference, output, workers, *, check_only=False):
    """Validate frozen membership, then write the filtered images and local grade JSON."""
    if workers < 1:
        raise ValueError("--workers must be positive")
    if not check_only and output is None:
        raise ValueError("--output is required when writing the native cohort")
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    reference = Path(reference)
    fixture = read_json(reference / "jbhi" / "study_inputs.json")
    folds = read_json(reference / "folds" / "verse_all_predefined_folds.json")
    if json_digest(folds) != fixture["patient_folds_sha256"]:
        raise ValueError("Patient-fold membership differs from the release")
    series = {name.rsplit("_", 1)[0] for name in folds}
    registry_file = reference / "jbhi" / "native_series.tsv"
    if digest(registry_file) != fixture["native_series_sha256"]:
        raise ValueError("Native series manifest checksum differs from the release")
    registry = read_registry(registry_file, series)
    pairs = locate_pairs(registry, native_roots)
    cfg = deepcopy(verse.DEFAULT_CONFIG)
    cfg["filtering"]["min_valid_primary_labels_to_keep_scan"] = 2
    cfg["volume_cropping"]["padding_voxels"] = 50
    labels = verse.read_labels(annotations, cfg)
    by_scan = labels.set_index("label_key").to_dict(orient="index")
    missing = sorted({row["scan"] for row in registry} - by_scan.keys())
    if missing:
        raise ValueError(f"Revised annotations lack {len(missing)} recorded scan IDs: {', '.join(missing[:10])}")
    calls = [(_make_scan(row, pairs[row["series"]]), by_scan[row["scan"]], cfg) for row in registry]
    if workers == 1:
        results = list(map(_classify, calls))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_classify, calls))
    grades = {group: {} for group in PARTITIONS}
    for scan, image_grades in results:
        grades[scan.split_key].update(image_grades)
    flattened = {case: grade for grade_map in grades.values() for case, grade in grade_map.items()}
    if flattened.keys() != folds.keys() or json_digest(flattened) != fixture["grades_sha256"]:
        raise ValueError("Native segmentations and local annotations do not reproduce the registered targets and grades")
    subjects = {canonical(name) for name in series}
    print(f"Verified {len(series)} CT series, {len(subjects)} patients, and {len(flattened)} target IDs and grades.",
          flush=True)
    if check_only:
        return
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "native"
        stage.mkdir()
        cfg["paths"].update(filtered_output_dir=str(stage / "filtered"), copy_filtered_dataset=True)
        cfg["output"].update(layout="series_dirs", copy_ctd_json=False, copy_raw_json=False)
        copy_jobs = [(scan, cfg) for scan, _ in results]
        if workers == 1:
            for job in copy_jobs:
                _copy(job)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(_copy, copy_jobs):
                    pass
        write_json(stage / "grades.json", grades)
        stage.rename(output)
