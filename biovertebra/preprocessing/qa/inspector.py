# coding: utf-8

"""
QA - JSON database inspector
----------------------------
Ported from myutils/inspect_dataset_jsons.py.
Inspects split balance, searches scans, and compares JSON/folders.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# local

import logging
logger = logging.getLogger(__name__)

SUBJECT_SERIES_PATTERN = re.compile(r"^(sub-verse\d+(?:_series\d+)?)")
VERTEBRA_KEY_PATTERN = re.compile(r"^(sub-verse\d+(?:_series\d+)?)_(\d+)$")

V_DICT_REV = {
    "1": "C1", "2": "C2", "3": "C3", "4": "C4", "5": "C5", "6": "C6", "7": "C7",
    "8": "T1", "9": "T2", "10": "T3", "11": "T4", "12": "T5", "13": "T6", "14": "T7",
    "15": "T8", "16": "T9", "17": "T10", "18": "T11", "19": "T12", "20": "L1",
    "21": "L2", "22": "L3", "23": "L4", "24": "L5", "25": "L6", "26": "Sacrum",
    "27": "Cocc", "28": "T13",
}


@dataclass(frozen=True)
class EntryOccurrence:
    split: str
    value: Any


@dataclass
class FlattenedJson:
    path: Path
    by_key: Dict[str, List[EntryOccurrence]]
    invalid_sections: List[str]


@dataclass(frozen=True)
class VertebraSample:
    split: str
    scan_id: str
    key: str
    vertebra_id: int
    vertebra_name: str
    region: str
    grade: int


@dataclass
class ScanSummary:
    split: str
    scan_id: str
    samples: List[VertebraSample]


@dataclass
class JsonInfo:
    path: Path
    samples: List[VertebraSample]
    scans: List[ScanSummary]
    invalid_sections: List[str]
    unparsable_keys: List[str]
    invalid_grade_keys: List[str]


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _stable_value_text(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return repr(value)


def _extract_subject_series(key: str) -> Optional[str]:
    match = SUBJECT_SERIES_PATTERN.match(key)
    if not match:
        return None
    return match.group(1)


def _extract_vertebra_key(key: str) -> Optional[Tuple[str, int]]:
    match = VERTEBRA_KEY_PATTERN.match(key)
    if not match:
        return None
    return match.group(1), int(match.group(2))


def _region_for_vertebra(vertebra_id: int) -> str:
    if 8 <= vertebra_id <= 19 or vertebra_id == 28:
        return "thoracic"
    if 20 <= vertebra_id <= 25:
        return "lumbar"
    if 1 <= vertebra_id <= 7:
        return "cervical"
    if vertebra_id in {26, 27}:
        return "sacral/coccygeal"
    return "unknown"


def _pct(part: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{(part / total) * 100:.1f}%"


def _ratio(left: int, right: int) -> str:
    if right == 0:
        return "inf" if left else "0.00"
    return f"{left / right:.2f}"


def _balance_score(counts: Counter) -> float:
    if len(counts) <= 1:
        return 1.0 if sum(counts.values()) else 0.0
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values() if count > 0)
    return entropy / math.log(len(counts))


def _format_counter(counter: Counter, labels: Optional[Iterable[Any]] = None) -> str:
    keys = list(labels) if labels is not None else sorted(counter.keys())
    return ", ".join(f"{key}: {counter.get(key, 0)}" for key in keys)


def _counter_with_labels(counter: Counter, labels: Iterable[Any]) -> Counter:
    return Counter({label: counter.get(label, 0) for label in labels})


def _normalize_json_file(path: Path) -> FlattenedJson:
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not decode JSON file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON must be an object/dict in {path}")

    by_key: Dict[str, List[EntryOccurrence]] = {}
    invalid_sections: List[str] = []

    for split_name, split_items in data.items():
        split = str(split_name)
        if not isinstance(split_items, dict):
            invalid_sections.append(split)
            continue

        for key, value in split_items.items():
            key_str = str(key)
            by_key.setdefault(key_str, []).append(EntryOccurrence(split=split, value=value))

    return FlattenedJson(path=path, by_key=by_key, invalid_sections=invalid_sections)


def _split_set(entries: List[EntryOccurrence]) -> Set[str]:
    return {e.split for e in entries}


def _value_set(entries: List[EntryOccurrence]) -> Set[str]:
    return {_stable_value_text(e.value) for e in entries}


def _analyze_json_vs_json(
    left: FlattenedJson,
    right: FlattenedJson,
) -> Tuple[List[str], List[str], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    left_keys = set(left.by_key.keys())
    right_keys = set(right.by_key.keys())

    only_left = sorted(left_keys - right_keys)
    only_right = sorted(right_keys - left_keys)
    common = sorted(left_keys & right_keys)

    value_differences: List[Dict[str, Any]] = []
    split_differences: List[Dict[str, Any]] = []
    duplicate_key_warnings: List[Dict[str, Any]] = []

    for key in common:
        left_entries = left.by_key[key]
        right_entries = right.by_key[key]

        left_splits = sorted(_split_set(left_entries))
        right_splits = sorted(_split_set(right_entries))
        left_values = sorted(_value_set(left_entries))
        right_values = sorted(_value_set(right_entries))

        if len(left_entries) > 1 or len(right_entries) > 1:
            duplicate_key_warnings.append(
                {
                    "key": key,
                    "left_occurrences": [{"split": e.split, "value": e.value} for e in left_entries],
                    "right_occurrences": [{"split": e.split, "value": e.value} for e in right_entries],
                }
            )

        if left_values != right_values:
            value_differences.append(
                {
                    "key": key,
                    "left_values": left_values,
                    "right_values": right_values,
                }
            )

        if left_splits != right_splits:
            split_differences.append(
                {
                    "key": key,
                    "left_splits": left_splits,
                    "right_splits": right_splits,
                }
            )

    return only_left, only_right, value_differences, split_differences, duplicate_key_warnings


def _collect_subject_series_from_json(path: Path) -> Tuple[Set[str], List[str], List[str]]:
    normalized = _normalize_json_file(path)

    subjects: Set[str] = set()
    unparsable: List[str] = []

    for key in normalized.by_key.keys():
        base = _extract_subject_series(key)
        if base is None:
            unparsable.append(key)
            continue
        subjects.add(base)

    return subjects, sorted(unparsable), normalized.invalid_sections


def _load_json_info(path: Path) -> JsonInfo:
    normalized = _normalize_json_file(path)
    samples: List[VertebraSample] = []
    unparsable_keys: List[str] = []
    invalid_grade_keys: List[str] = []
    scan_samples: Dict[Tuple[str, str], List[VertebraSample]] = defaultdict(list)

    for key, occurrences in normalized.by_key.items():
        parsed = _extract_vertebra_key(key)
        if parsed is None:
            unparsable_keys.append(key)
            continue

        scan_id, vertebra_id = parsed
        vertebra_name = V_DICT_REV.get(str(vertebra_id), f"V{vertebra_id}")
        region = _region_for_vertebra(vertebra_id)

        for occurrence in occurrences:
            try:
                grade = int(occurrence.value)
            except (TypeError, ValueError):
                invalid_grade_keys.append(key)
                continue

            sample = VertebraSample(
                split=occurrence.split,
                scan_id=scan_id,
                key=key,
                vertebra_id=vertebra_id,
                vertebra_name=vertebra_name,
                region=region,
                grade=grade,
            )
            samples.append(sample)
            scan_samples[(occurrence.split, scan_id)].append(sample)

    scans = [
        ScanSummary(split=split, scan_id=scan_id, samples=sorted(items, key=lambda item: item.vertebra_id))
        for (split, scan_id), items in sorted(scan_samples.items())
    ]

    return JsonInfo(
        path=path,
        samples=samples,
        scans=scans,
        invalid_sections=normalized.invalid_sections,
        unparsable_keys=sorted(unparsable_keys),
        invalid_grade_keys=sorted(set(invalid_grade_keys)),
    )


def _samples_by_split(info: JsonInfo) -> Dict[str, List[VertebraSample]]:
    by_split: Dict[str, List[VertebraSample]] = defaultdict(list)
    for sample in info.samples:
        by_split[sample.split].append(sample)
    return dict(sorted(by_split.items()))


def _scans_by_split(info: JsonInfo) -> Dict[str, List[ScanSummary]]:
    by_split: Dict[str, List[ScanSummary]] = defaultdict(list)
    for scan in info.scans:
        by_split[scan.split].append(scan)
    return dict(sorted(by_split.items()))


def _scan_bucket_label(count: int) -> str:
    if count < 5:
        return "<5"
    if count <= 10:
        return "5-10"
    return ">10"


def _scan_fracture_count(scan: ScanSummary, grade_min: int = 1, grade_exact: Optional[int] = None) -> int:
    if grade_exact is not None:
        return sum(1 for sample in scan.samples if sample.grade == grade_exact)
    return sum(1 for sample in scan.samples if sample.grade >= grade_min)


def _select_scans(
    info: JsonInfo,
    split: Optional[str],
    max_vertebrae: Optional[int],
    min_vertebrae: Optional[int],
    min_fractures: Optional[int],
    fracture_grade_min: int,
    fracture_grade_exact: Optional[int],
) -> List[ScanSummary]:
    matches: List[ScanSummary] = []
    for scan in info.scans:
        if split and scan.split != split:
            continue
        vertebrae_count = len(scan.samples)
        if max_vertebrae is not None and vertebrae_count > max_vertebrae:
            continue
        if min_vertebrae is not None and vertebrae_count < min_vertebrae:
            continue
        if min_fractures is not None:
            fractures = _scan_fracture_count(scan, fracture_grade_min, fracture_grade_exact)
            if fractures < min_fractures:
                continue
        matches.append(scan)

    return sorted(
        matches,
        key=lambda scan: (
            -_scan_fracture_count(scan, fracture_grade_min, fracture_grade_exact),
            len(scan.samples),
            scan.split,
            scan.scan_id,
        ),
    )


def _scan_line(scan: ScanSummary, fracture_grade_min: int = 1, fracture_grade_exact: Optional[int] = None) -> str:
    grades = Counter(sample.grade for sample in scan.samples)
    regions = Counter(sample.region for sample in scan.samples)
    threshold_text = f"G=={fracture_grade_exact}" if fracture_grade_exact is not None else f"G>={fracture_grade_min}"
    fractures = _scan_fracture_count(scan, fracture_grade_min, fracture_grade_exact)
    vertebrae = ", ".join(sample.vertebra_name for sample in scan.samples)
    return (
        f"{scan.split:>5}  {scan.scan_id:<24} "
        f"vertebrae={len(scan.samples):>2}  {threshold_text}={fractures:>2}  "
        f"grades[{_format_counter(grades)}]  "
        f"levels[T={regions.get('thoracic', 0)}, L={regions.get('lumbar', 0)}]  "
        f"{vertebrae}"
    )


def build_json_info_lines(
    info: JsonInfo,
    verbosity: int,
    search_results: Optional[List[ScanSummary]] = None,
    fracture_grade_min: int = 1,
    fracture_grade_exact: Optional[int] = None,
    limit: int = 50,
) -> List[str]:
    lines: List[str] = []
    by_split = _samples_by_split(info)
    scans_by_split = _scans_by_split(info)
    grade_counts = Counter(sample.grade for sample in info.samples)
    region_counts = Counter(sample.region for sample in info.samples)
    grade_labels = range(0, max(grade_counts.keys(), default=0) + 1)
    fracture_gte1 = sum(1 for sample in info.samples if sample.grade >= 1)
    fracture_gte2 = sum(1 for sample in info.samples if sample.grade >= 2)
    thoracic_gte1 = sum(1 for sample in info.samples if sample.region == "thoracic" and sample.grade >= 1)
    lumbar_gte1 = sum(1 for sample in info.samples if sample.region == "lumbar" and sample.grade >= 1)
    thoracic_gte2 = sum(1 for sample in info.samples if sample.region == "thoracic" and sample.grade >= 2)
    lumbar_gte2 = sum(1 for sample in info.samples if sample.region == "lumbar" and sample.grade >= 2)

    lines.append("=== Vertebra JSON Information ===")
    lines.append(f"JSON: {info.path.resolve()}")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("--- Overview ---")
    lines.append(f"Splits: {', '.join(by_split.keys()) if by_split else 'None'}")
    lines.append(f"Scans: {len(info.scans)}")
    lines.append(f"Vertebra samples: {len(info.samples)}")
    lines.append(f"Fractures G>=1: {fracture_gte1} ({_pct(fracture_gte1, len(info.samples))})")
    lines.append(f"Fractures G>=2: {fracture_gte2} ({_pct(fracture_gte2, len(info.samples))})")
    lines.append(f"Grade balance score: {_balance_score(_counter_with_labels(grade_counts, grade_labels)):.3f} (1.000 is most even)")
    lines.append(f"Level balance score: {_balance_score(_counter_with_labels(region_counts, ['thoracic', 'lumbar'])):.3f} (thoracic/lumbar)")
    lines.append("")
    lines.append("--- Split Summary ---")
    lines.append("split  scans  samples  G>=1        G>=2        fractured_scans")
    for split, samples in by_split.items():
        split_scans = scans_by_split.get(split, [])
        gte1 = sum(1 for sample in samples if sample.grade >= 1)
        gte2 = sum(1 for sample in samples if sample.grade >= 2)
        fractured_scans = sum(1 for scan in split_scans if _scan_fracture_count(scan) > 0)
        lines.append(
            f"{split:<5}  {len(split_scans):>5}  {len(samples):>7}  "
            f"{gte1:>4} {_pct(gte1, len(samples)):>7}  "
            f"{gte2:>4} {_pct(gte2, len(samples)):>7}  "
            f"{fractured_scans:>5} {_pct(fractured_scans, len(split_scans)):>7}"
        )

    if verbosity >= 1:
        lines.append("")
        lines.append("--- Grade Distribution ---")
        lines.append(f"All samples: {_format_counter(grade_counts, labels=grade_labels)}")
        for split, samples in by_split.items():
            lines.append(f"{split:<5}: {_format_counter(Counter(sample.grade for sample in samples), labels=grade_labels)}")
        lines.append("")
        lines.append("--- Thoracic vs Lumbar ---")
        lines.append(f"Samples: thoracic={region_counts.get('thoracic', 0)}, lumbar={region_counts.get('lumbar', 0)}, ratio L/T={_ratio(region_counts.get('lumbar', 0), region_counts.get('thoracic', 0))}")
        lines.append(f"G>=1:   thoracic={thoracic_gte1}, lumbar={lumbar_gte1}, ratio L/T={_ratio(lumbar_gte1, thoracic_gte1)}")
        lines.append(f"G>=2:   thoracic={thoracic_gte2}, lumbar={lumbar_gte2}, ratio L/T={_ratio(lumbar_gte2, thoracic_gte2)}")

    if verbosity >= 2:
        lines.append("")
        lines.append("--- Vertebrae Per Scan Buckets ---")
        all_buckets = Counter(_scan_bucket_label(len(scan.samples)) for scan in info.scans)
        lines.append(f"All: {_format_counter(all_buckets, labels=['<5', '5-10', '>10'])}")
        for split, split_scans in scans_by_split.items():
            buckets = Counter(_scan_bucket_label(len(scan.samples)) for scan in split_scans)
            lines.append(f"{split:<5}: {_format_counter(buckets, labels=['<5', '5-10', '>10'])}")
        lines.append("")
        lines.append("--- Per-Split Balance Scores ---")
        lines.append("split  grade_balance  level_balance")
        for split, samples in by_split.items():
            split_grade_counts = _counter_with_labels(Counter(sample.grade for sample in samples), grade_labels)
            level_counts = _counter_with_labels(Counter(sample.region for sample in samples), ["thoracic", "lumbar"])
            lines.append(
                f"{split:<5}  {_balance_score(split_grade_counts):>13.3f}  "
                f"{_balance_score(level_counts):>13.3f}"
            )

    if verbosity >= 3:
        lines.append("")
        lines.append("--- Most Fractured Scans (G>=1) ---")
        top_scans = sorted(info.scans, key=lambda scan: (-_scan_fracture_count(scan), scan.split, scan.scan_id))[:20]
        lines.extend(_scan_line(scan) for scan in top_scans if _scan_fracture_count(scan) > 0)
        if not any(_scan_fracture_count(scan) > 0 for scan in top_scans):
            lines.append("None")

    if search_results is not None:
        lines.append("")
        lines.append(f"--- Scan Search Results ({len(search_results)}) ---")
        selected = search_results[:limit]
        if selected:
            lines.extend(_scan_line(scan, fracture_grade_min, fracture_grade_exact) for scan in selected)
            if len(search_results) > limit:
                lines.append(f"... {len(search_results) - limit} more not shown; increase --limit.")
        else:
            lines.append("No matching scans.")

    if info.invalid_sections or info.unparsable_keys or info.invalid_grade_keys:
        lines.append("")
        lines.append("--- Data Quality Notes ---")
        lines.append(f"Invalid split sections: {len(info.invalid_sections)}")
        lines.append(f"Unparsable vertebra keys: {len(info.unparsable_keys)}")
        lines.append(f"Non-integer grade keys: {len(info.invalid_grade_keys)}")
        if verbosity >= 2:
            if info.invalid_sections:
                lines.append(f"Invalid sections: {', '.join(info.invalid_sections)}")
            if info.unparsable_keys:
                lines.append(f"Unparsable keys: {', '.join(info.unparsable_keys[:50])}")
            if info.invalid_grade_keys:
                lines.append(f"Non-integer grade keys: {', '.join(info.invalid_grade_keys[:50])}")

    return lines


def run_json_info(
    json_path: Path,
    verbosity: int,
    report_path: Optional[Path],
    split: Optional[str],
    max_vertebrae: Optional[int],
    min_vertebrae: Optional[int],
    min_fractures: Optional[int],
    fracture_grade_min: int,
    fracture_grade_exact: Optional[int],
    limit: int,
) -> Optional[Path]:
    info = _load_json_info(json_path)
    search_requested = any(value is not None for value in [split, max_vertebrae, min_vertebrae, min_fractures])
    search_results = (
        _select_scans(
            info,
            split=split,
            max_vertebrae=max_vertebrae,
            min_vertebrae=min_vertebrae,
            min_fractures=min_fractures,
            fracture_grade_min=fracture_grade_min,
            fracture_grade_exact=fracture_grade_exact,
        )
        if search_requested
        else None
    )
    lines = build_json_info_lines(
        info,
        verbosity=verbosity,
        search_results=search_results,
        fracture_grade_min=fracture_grade_min,
        fracture_grade_exact=fracture_grade_exact,
        limit=limit,
    )
    print("\n".join(lines))

    if report_path is None:
        return None

    _write_text(report_path, lines)
    return report_path


def _write_text(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_folder_vs_json(data_path: Path, json_path: Path, output_dir: Path) -> Tuple[Path, Path]:
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    folders_on_disk = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    folders_set = set(folders_on_disk)

    subjects_in_json, unparsable_keys, invalid_sections = _collect_subject_series_from_json(json_path)

    folders_missing_from_json = sorted(folders_set - subjects_in_json)
    json_missing_from_folders = sorted(subjects_in_json - folders_set)

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    txt_report = output_dir / f"folder_vs_json_report_{stamp}.txt"
    json_report = output_dir / f"folder_vs_json_report_{stamp}.json"

    lines: List[str] = []
    lines.append("=== Folder vs JSON Mismatch Report ===")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Data path: {data_path.resolve()}")
    lines.append(f"JSON path: {json_path.resolve()}")
    lines.append("")
    lines.append("--- Summary ---")
    lines.append(f"Folders on disk: {len(folders_set)}")
    lines.append(f"Subjects/series parsed from JSON: {len(subjects_in_json)}")
    lines.append(f"Folders on disk not in JSON: {len(folders_missing_from_json)}")
    lines.append(f"Subjects in JSON not on disk: {len(json_missing_from_folders)}")
    lines.append(f"Unparsable JSON keys: {len(unparsable_keys)}")
    lines.append(f"Invalid JSON sections: {len(invalid_sections)}")

    lines.append("")
    lines.append(f"=== Section 1: Folders on disk but NOT in JSON ({len(folders_missing_from_json)}) ===")
    lines.extend(folders_missing_from_json if folders_missing_from_json else ["None"])

    lines.append("")
    lines.append(f"=== Section 2: Subjects/series in JSON but NOT on disk ({len(json_missing_from_folders)}) ===")
    lines.extend(json_missing_from_folders if json_missing_from_folders else ["None"])

    lines.append("")
    lines.append(f"=== Section 3: Keys in JSON that could not be parsed to subject/series ({len(unparsable_keys)}) ===")
    lines.extend(unparsable_keys if unparsable_keys else ["None"])

    if invalid_sections:
        lines.append("")
        lines.append(f"=== Section 4: Invalid split sections (non-dict) ({len(invalid_sections)}) ===")
        lines.extend(invalid_sections)

    _write_text(txt_report, lines)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "folder-vs-json",
        "data_path": str(data_path.resolve()),
        "json_path": str(json_path.resolve()),
        "summary": {
            "folders_on_disk": len(folders_set),
            "subjects_series_in_json": len(subjects_in_json),
            "folders_missing_from_json": len(folders_missing_from_json),
            "json_missing_from_folders": len(json_missing_from_folders),
            "unparsable_json_keys": len(unparsable_keys),
            "invalid_sections": len(invalid_sections),
        },
        "folders_missing_from_json": folders_missing_from_json,
        "json_missing_from_folders": json_missing_from_folders,
        "unparsable_json_keys": unparsable_keys,
        "invalid_sections": invalid_sections,
    }
    json_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return txt_report, json_report


def run_json_vs_json(left_json: Path, right_json: Path, output_dir: Path) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    left = _normalize_json_file(left_json)
    right = _normalize_json_file(right_json)

    only_left, only_right, value_differences, split_differences, duplicate_key_warnings = _analyze_json_vs_json(
        left, right
    )

    stamp = _timestamp()
    txt_report = output_dir / f"json_vs_json_report_{stamp}.txt"
    json_report = output_dir / f"json_vs_json_report_{stamp}.json"

    lines: List[str] = []
    lines.append("=== JSON vs JSON Comparison Report ===")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Left JSON:  {left.path.resolve()}")
    lines.append(f"Right JSON: {right.path.resolve()}")
    lines.append("")

    lines.append("--- Summary ---")
    lines.append(f"Total keys (left):  {len(left.by_key)}")
    lines.append(f"Total keys (right): {len(right.by_key)}")
    lines.append(f"Keys only in left:  {len(only_left)}")
    lines.append(f"Keys only in right: {len(only_right)}")
    lines.append(f"Value differences on common keys: {len(value_differences)}")
    lines.append(f"Split differences on common keys: {len(split_differences)}")
    lines.append(f"Duplicate-key warnings: {len(duplicate_key_warnings)}")

    if left.invalid_sections or right.invalid_sections:
        lines.append("")
        lines.append("--- Invalid Sections (non-dict split content) ---")
        lines.append(f"Left:  {left.invalid_sections if left.invalid_sections else 'None'}")
        lines.append(f"Right: {right.invalid_sections if right.invalid_sections else 'None'}")

    lines.append("")
    lines.append(f"=== Section 1: Key present in left but missing in right ({len(only_left)}) ===")
    lines.extend(only_left if only_left else ["None"])

    lines.append("")
    lines.append(f"=== Section 1b: Key present in right but missing in left ({len(only_right)}) ===")
    lines.extend(only_right if only_right else ["None"])

    lines.append("")
    lines.append(f"=== Section 2: Common keys with different values ({len(value_differences)}) ===")
    if value_differences:
        for item in value_differences:
            lines.append(f"{item['key']}")
            lines.append(f"  left_values:  {item['left_values']}")
            lines.append(f"  right_values: {item['right_values']}")
    else:
        lines.append("None")

    lines.append("")
    lines.append(f"=== Section 3: Common keys assigned to different split(s) ({len(split_differences)}) ===")
    if split_differences:
        for item in split_differences:
            lines.append(f"{item['key']}")
            lines.append(f"  left_splits:  {item['left_splits']}")
            lines.append(f"  right_splits: {item['right_splits']}")
    else:
        lines.append("None")

    if duplicate_key_warnings:
        lines.append("")
        lines.append(f"=== Extra: Duplicate-key warnings inside JSON(s) ({len(duplicate_key_warnings)}) ===")
        for item in duplicate_key_warnings:
            lines.append(f"{item['key']}")
            lines.append(f"  left_occurrences:  {item['left_occurrences']}")
            lines.append(f"  right_occurrences: {item['right_occurrences']}")

    _write_text(txt_report, lines)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "json-vs-json",
        "left_json": str(left.path.resolve()),
        "right_json": str(right.path.resolve()),
        "summary": {
            "total_keys_left": len(left.by_key),
            "total_keys_right": len(right.by_key),
            "keys_only_in_left": len(only_left),
            "keys_only_in_right": len(only_right),
            "value_differences": len(value_differences),
            "split_differences": len(split_differences),
            "duplicate_key_warnings": len(duplicate_key_warnings),
        },
        "invalid_sections": {
            "left": left.invalid_sections,
            "right": right.invalid_sections,
        },
        "keys_only_in_left": only_left,
        "keys_only_in_right": only_right,
        "value_differences": value_differences,
        "split_differences": split_differences,
        "duplicate_key_warnings": duplicate_key_warnings,
    }
    json_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return txt_report, json_report


def _resolve_mode(args: argparse.Namespace) -> str:
    mode = args.mode
    if mode != "auto":
        return mode

    if args.json_left and args.json_right:
        return "json-vs-json"
    if args.data_path and args.json_path:
        return "folder-vs-json"
    if args.json_path:
        return "json-info"

    raise ValueError(
        "Could not infer mode. Provide either (--json_left and --json_right) for json-vs-json, "
        "(--data_path and --json_path) for folder-vs-json, or --json_path for json-info."
    )


def main() -> int:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(
        description="Vertebra JSON utility: inspect split balance, search scans, and compare JSON/folders."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "folder-vs-json", "json-vs-json", "json-info"],
        default="auto",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        dest="output_dir",
        type=Path,
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        "--data_path",
        dest="data_path",
        type=Path,
    )
    parser.add_argument(
        "--json-path",
        "--json_path",
        dest="json_path",
        type=Path,
    )
    parser.add_argument("--json_left", type=Path)
    parser.add_argument("--json_right", type=Path)
    parser.add_argument("--split")
    parser.add_argument("--max-vertebrae", type=int)
    parser.add_argument("--min-vertebrae", type=int)
    parser.add_argument("--min-fractures", type=int)
    parser.add_argument(
        "--fracture-grade-min",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--fracture-grade-exact",
        type=int,
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", "--report-only-mode", action="store_true")

    args = parser.parse_args()

    try:
        mode = _resolve_mode(args)

        if args.report_only:
            # We enforce console reporting only and ignore output paths
            args.report = None
            args.output_dir = None

        if args.dry_run:
            print("\n============================================================")
            print("                 INSPECTOR DRY RUN")
            print("============================================================")
            print(f"Mode: {mode}")
            print(f"Would inspect/compare files using config: {vars(args)}")
            print("============================================================\n")
            return 0

        if mode == "folder-vs-json":
            if not args.data_path or not args.json_path:
                raise ValueError("folder-vs-json requires --data_path and --json_path")

            if args.report_only:
                folders_on_disk = sorted([d.name for d in args.data_path.iterdir() if d.is_dir()])
                subjects_in_json, _, _ = _collect_subject_series_from_json(args.json_path)
                print("\n============================================================")
                print("            FOLDER VS JSON MISMATCH REPORT")
                print("============================================================")
                print(f"Disk Folders    : {len(folders_on_disk)}")
                print(f"JSON Subjects   : {len(subjects_in_json)}")
                print(f"Missing in JSON : {len(set(folders_on_disk) - subjects_in_json)}")
                print(f"Missing on Disk : {len(subjects_in_json - set(folders_on_disk))}")
                print("============================================================\n")
                return 0

            if not args.output_dir:
                raise ValueError("folder-vs-json requires --output_dir")
            txt_report, json_report = run_folder_vs_json(args.data_path, args.json_path, args.output_dir)
            logger.info("Comparison complete.")
            logger.info(f"Mode:         {mode}")
            logger.info(f"Text report:  {txt_report.resolve()}")
            logger.info(f"JSON report:  {json_report.resolve()}")
        elif mode == "json-vs-json":
            if not args.json_left or not args.json_right:
                raise ValueError("json-vs-json requires --json_left and --json_right")

            if args.report_only:
                left = _normalize_json_file(args.json_left)
                right = _normalize_json_file(args.json_right)
                only_left, only_right, value_diffs, split_diffs, _ = _analyze_json_vs_json(left, right)
                print("\n============================================================")
                print("               JSON VS JSON COMPARISON REPORT")
                print("============================================================")
                print(f"Left Keys       : {len(left.by_key)}")
                print(f"Right Keys      : {len(right.by_key)}")
                print(f"Only Left Keys  : {len(only_left)}")
                print(f"Only Right Keys : {len(only_right)}")
                print(f"Value Diff Keys : {len(value_diffs)}")
                print(f"Split Diff Keys : {len(split_diffs)}")
                print("============================================================\n")
                return 0

            if not args.output_dir:
                raise ValueError("json-vs-json requires --output_dir")
            txt_report, json_report = run_json_vs_json(args.json_left, args.json_right, args.output_dir)
            logger.info("Comparison complete.")
            logger.info(f"Mode:         {mode}")
            logger.info(f"Text report:  {txt_report.resolve()}")
            logger.info(f"JSON report:  {json_report.resolve()}")
        else:
            if not args.json_path:
                raise ValueError("json-info requires --json_path")
            report_path = run_json_info(
                json_path=args.json_path,
                verbosity=args.verbose,
                report_path=args.report,
                split=args.split,
                max_vertebrae=args.max_vertebrae,
                min_vertebrae=args.min_vertebrae,
                min_fractures=args.min_fractures,
                fracture_grade_min=args.fracture_grade_min,
                fracture_grade_exact=args.fracture_grade_exact,
                limit=args.limit,
            )
            if report_path:
                logger.info(f"Report written: {report_path.resolve()}")

    except (FileNotFoundError, ValueError) as exc:
        logger.error(f"Error: {exc}")
        sys.exit(1)
    except OSError as exc:
        logger.error(f"Error writing report files: {exc}")
        sys.exit(1)

    return 0


if __name__ == "__main__":
    main()
