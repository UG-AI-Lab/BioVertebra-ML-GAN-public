# coding: utf-8

"""
Metadata - Clinical Database Integrations
-----------------------------------------
Ported and merged from myutils/compare_excel_vs_clean_json.py and myutils/update_rhlv_grades_from_json.py.
Compares fracture grades from Excel/CSV against cleaned JSON records and updates clinical Excel sheets.
Supports dry-run and report-only options.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

# local

import logging
logger = logging.getLogger(__name__)

# Project vertebra-label mapping
# T1..T12 => 8..19, L1..L6 => 20..25, T13 => 28
VERTEBRA_TO_LABEL = {
    **{f"T{i}": i + 7 for i in range(1, 13)},
    **{f"L{i}": i + 19 for i in range(1, 7)},
    "T13": 28,
}
VALID_VERTEBRA_COLUMNS = list(VERTEBRA_TO_LABEL.keys())


@dataclass
class ParsedCell:
    vertebra_id: str
    raw_value: Optional[str]
    kind: str
    grade: Optional[int]


# =====================================================================
# Helper / Coercion utilities
# =====================================================================

def normalize_subject_id(raw_id: object) -> Optional[str]:
    if pd.isna(raw_id):
        return None

    text = str(raw_id).strip()
    if not text:
        return None

    m = re.search(r"sub-verse(\d+)(?:_series(\d+))?", text, flags=re.IGNORECASE)
    if m:
        sid = int(m.group(1))
        series = m.group(2)
        prefix = f"sub-verse{sid:03d}"
        if series is not None:
            prefix += f"_series{int(series)}"
        return prefix

    m = re.search(r"(\d+)(?:_series(\d+))?", text, flags=re.IGNORECASE)
    if m:
        sid = int(m.group(1))
        series = m.group(2)
        prefix = f"sub-verse{sid:03d}"
        if series is not None:
            prefix += f"_series{int(series)}"
        return prefix

    return None


def normalize_id(value) -> str:
    return str(value).strip()


def coerce_grade(value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid grade value: {value!r}")
    return int(value)


def flatten_grade_json(data) -> Dict[str, int]:
    grade_map: Dict[str, int] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            key_str = normalize_id(key)
            if isinstance(value, dict):
                grade_map.update(flatten_grade_json(value))
            else:
                try:
                    grade_map[key_str] = coerce_grade(value)
                except Exception as exc:
                    raise ValueError(f"Could not parse grade for id {key_str!r}: {value!r}") from exc
    return grade_map


def load_grade_map(json_path: str) -> Dict[str, int]:
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    grade_map = flatten_grade_json(data)
    if not grade_map:
        raise ValueError(f"No grades found in JSON file: {json_path}")
    return grade_map


def normalize_col(col_name: str) -> str:
    return re.sub(r"\s+", "", str(col_name).strip()).upper()


def parse_ct_image_series(value: object) -> Tuple[int, int]:
    text = str(value).strip()
    m = re.fullmatch(r"(\d+)\s+of\s+(\d+)", text)
    if not m:
        raise ValueError(f"Invalid CT_image_series value: {value}")
    idx_1based = int(m.group(1))
    total = int(m.group(2))
    return idx_1based - 1, total


def make_series_name(subject_id: int, ct_image_series: object) -> str:
    series_index, total = parse_ct_image_series(ct_image_series)
    if total == 1:
        return f"sub-verse{int(subject_id):03d}"
    return f"sub-verse{int(subject_id):03d}_series{series_index}"


def guess_id_column(columns: Iterable[str]) -> Optional[str]:
    candidates = ["ID", "Id", "id", "Vertebra", "vertebra", "PatientID", "patient_id", "CaseID", "case_id"]
    column_lookup = {str(column): column for column in columns}
    for candidate in candidates:
        if candidate in column_lookup:
            return column_lookup[candidate]
    return None


def detect_id_column(df: pd.DataFrame, id_column_hint: Optional[str]) -> str:
    if id_column_hint and id_column_hint in df.columns:
        return id_column_hint

    normalized = {normalize_col(c): c for c in df.columns}
    for candidate in ["ID", "VERSE_ID", "VERSEID", "SUBJECT", "SUBJECTID"]:
        if candidate in normalized:
            return normalized[candidate]

    raise ValueError(
        "Could not find an ID column. Provide --id-column explicitly. "
        f"Columns seen: {list(df.columns)}"
    )


def detect_vertebra_columns(df: pd.DataFrame) -> Dict[str, str]:
    normalized = {normalize_col(c): c for c in df.columns}
    found: Dict[str, str] = {}
    for vcol in VALID_VERTEBRA_COLUMNS:
        candidates = [
            normalize_col(vcol),
            normalize_col(f"{vcol}_fx-g"),
            normalize_col(f"{vcol}_fxg"),
        ]
        for n in candidates:
            if n in normalized:
                found[vcol] = normalized[n]
                break
    if not found:
        raise ValueError(
            "No vertebra columns found (expected some of: "
            f"{VALID_VERTEBRA_COLUMNS})."
        )
    return found


def parse_grade_cell(value: object) -> Tuple[str, Optional[int], Optional[str]]:
    if pd.isna(value):
        return "empty", None, None

    text = str(value).strip()
    if text == "":
        return "empty", None, ""

    if text.lower() == "x":
        return "x", None, text

    try:
        num = float(text)
        if num.is_integer():
            return "graded", int(num), text
        return "non_numeric", None, text
    except ValueError:
        return "non_numeric", None, text


def load_excel_like_table(path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else 0)
    raise ValueError(f"Unsupported spreadsheet format: {ext}")


def load_metadata_bridge(bridge_path: Path) -> Dict[int, str]:
    df = pd.read_excel(bridge_path)
    normalized = {normalize_col(c): c for c in df.columns}
    sub_col = normalized.get("SUBJECT", normalized.get("VERSEID", normalized.get("VERSE_ID")))
    series_col = normalized.get("CT_IMAGE_SERIES", normalized.get("CTIMAGESERIES"))

    if not sub_col or not series_col:
        raise ValueError("Bridge sheet must contain Subject and CT_image_series columns.")

    mapping = {}
    for _, row in df.iterrows():
        sid = row[sub_col]
        img_series = row[series_col]
        if pd.isna(sid) or pd.isna(img_series):
            continue
        try:
            name = make_series_name(int(sid), img_series)
            mapping[int(sid)] = name
        except Exception:
            pass
    return mapping


def auto_detect_metadata_bridge(source_path: Path) -> Optional[Path]:
    p = source_path.parent / "verse19_verse20_dataset_info.xlsx"
    if p.exists():
        return p
    return None


# =====================================================================
# Main Audit Function
# =====================================================================

def load_excel_entries(
    excel_path: Path,
    id_column: Optional[str] = None,
    sheet_name: Optional[str] = None,
    bridge_path: Optional[Path] = None,
) -> Tuple[Dict[str, int], Dict[str, List[ParsedCell]], List[str]]:
    df = load_excel_like_table(excel_path, sheet_name)
    id_col = detect_id_column(df, id_column)
    vcols_map = detect_vertebra_columns(df)

    bridge = None
    if bridge_path:
        bridge = load_metadata_bridge(bridge_path)
    else:
        auto_p = auto_detect_metadata_bridge(excel_path)
        if auto_p:
            bridge = load_metadata_bridge(auto_p)

    graded: Dict[str, int] = {}
    not_graded: Dict[str, List[ParsedCell]] = {}
    unresolved_ids = []

    for _, row in df.iterrows():
        raw_id = row[id_col]
        if pd.isna(raw_id):
            continue

        subj_key = normalize_subject_id(raw_id)
        if not subj_key and bridge:
            try:
                numeric_id = int(float(str(raw_id).strip()))
                subj_key = bridge.get(numeric_id)
            except ValueError:
                pass

        if not subj_key:
            unresolved_ids.append(str(raw_id))
            continue

        for vcol, real_col in vcols_map.items():
            cell_val = row[real_col]
            kind, grade, raw_text = parse_grade_cell(cell_val)
            label_id = VERTEBRA_TO_LABEL[vcol]
            vertebra_key = f"{subj_key}_{label_id}"

            if kind == "graded":
                graded[vertebra_key] = grade
            else:
                cell = ParsedCell(
                    vertebra_id=vertebra_key,
                    raw_value=raw_text,
                    kind=kind,
                    grade=None,
                )
                not_graded.setdefault(subj_key, []).append(cell)

    return graded, not_graded, unresolved_ids


def load_json_entries(json_path: Path) -> Dict[str, int]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    flat = {}
    if "train" in data or "val" in data or "test" in data:
        for split in ["train", "val", "test"]:
            for k, v in data.get(split, {}).items():
                flat[k] = int(v)
    else:
        for k, v in data.items():
            flat[k] = int(v)
    return flat


def load_json_with_splits(json_path: Path) -> Dict[str, Dict[str, int]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "train" in data or "val" in data or "test" in data:
        return data
    return {"train": data, "val": {}, "test": {}}


def build_report(
    excel_graded: Dict[str, int],
    json_graded: Dict[str, int],
    excel_not_graded: Dict[str, List[ParsedCell]],
) -> Dict[str, object]:
    excel_keys = set(excel_graded.keys())
    json_keys = set(json_graded.keys())

    mismatches = []
    for k in excel_keys & json_keys:
        eg = excel_graded[k]
        jg = json_graded[k]
        if eg != jg:
            mismatches.append({"key": k, "excel_grade": eg, "json_grade": jg})

    extra_in_excel = sorted(excel_keys - json_keys)
    extra_in_json = sorted(json_keys - excel_keys)

    empty_added_to_json_0 = []
    x_in_json = []
    non_numeric_in_json = []

    for k in extra_in_json:
        subj = k.rsplit("_", 1)[0]
        if subj not in excel_not_graded:
            continue
        for cell in excel_not_graded[subj]:
            if cell.vertebra_id == k:
                jg = json_graded[k]
                record = {"key": k, "raw_excel_val": cell.raw_value, "json_grade": jg}
                if cell.kind == "empty":
                    empty_added_to_json_0.append(record)
                elif cell.kind == "x":
                    x_in_json.append(record)
                else:
                    non_numeric_in_json.append(record)

    return {
        "mismatches": mismatches,
        "extra_in_excel": extra_in_excel,
        "extra_in_json": extra_in_json,
        "empty_added_to_json_0": empty_added_to_json_0,
        "x_in_json": x_in_json,
        "non_numeric_in_json": non_numeric_in_json,
    }


def write_markdown_report(report: Dict[str, object], output_path: Path) -> None:
    lines = []
    lines.append("# Grade Comparison Diff Report")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    lines.append("## Summary Statistics")
    lines.append(f"- Grade Mismatches (Common Keys): {len(report['mismatches'])}")
    lines.append(f"- Extra in Excel (missing in JSON): {len(report['extra_in_excel'])}")
    lines.append(f"- Extra in JSON (missing in Excel): {len(report['extra_in_json'])}")
    lines.append(f"  - Empty cells in Excel initialized in JSON: {len(report['empty_added_to_json_0'])}")
    lines.append(f"  - 'x' cells in Excel initialized in JSON: {len(report['x_in_json'])}")
    lines.append(f"  - Non-numeric cells in Excel initialized in JSON: {len(report['non_numeric_in_json'])}")
    lines.append("")

    lines.append("## Grade Mismatches")
    if not report["mismatches"]:
        lines.append("No mismatches found.")
    else:
        lines.append("| Vertebra Key | Excel Grade | JSON Grade |")
        lines.append("|---|---|---|")
        for m in report["mismatches"]:
            lines.append(f"| {m['key']} | {m['excel_grade']} | {m['json_grade']} |")
    lines.append("")

    lines.append("## 'x' Entries Preserved in JSON")
    if not report["x_in_json"]:
        lines.append("No 'x' entries found in JSON.")
    else:
        lines.append("| Vertebra Key | Excel Value | JSON Grade |")
        lines.append("|---|---|---|")
        for x in report["x_in_json"]:
            lines.append(f"| {x['key']} | {x['raw_excel_val']} | {x['json_grade']} |")
    lines.append("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_not_graded_json(
    excel_not_graded: Dict[str, List[ParsedCell]],
    output_path: Path,
) -> None:
    serializable = {}
    for subj, cells in excel_not_graded.items():
        serializable[subj] = [
            {
                "vertebra_id": c.vertebra_id,
                "raw_value": c.raw_value,
                "kind": c.kind,
            }
            for c in cells
        ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, sort_keys=True)


def write_pure_csv_graded_json(excel_graded: Dict[str, int], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(excel_graded, f, indent=2, sort_keys=True)


def write_merged_split_json(
    excel_graded: Dict[str, int],
    json_splits: Dict[str, Dict[str, int]],
    output_path: Path,
) -> None:
    merged = {"train": {}, "val": {}, "test": {}}

    for split in ["train", "val", "test"]:
        for k in json_splits.get(split, {}).keys():
            if k in excel_graded:
                merged[split][k] = excel_graded[k]
            else:
                logger.warning(f"Key {k} in JSON split {split} was not found graded in Excel.")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, sort_keys=True)


# =====================================================================
# Excel Update Functions
# =====================================================================

def update_rhlv_dataframe(
    df: pd.DataFrame,
    grade_map: Dict[str, int],
    mismatch_policy: str,
    id_column: Optional[str] = None,
    label_column: str = "Label",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if id_column is None:
        id_column = guess_id_column(df.columns)
    if id_column is None:
        raise ValueError(
            "Could not find an ID column in the XLSX. Pass --id_column explicitly."
        )
    if label_column not in df.columns:
        raise ValueError(
            f"Could not find label column {label_column!r} in the XLSX. Available columns: {list(df.columns)}"
        )

    working_df = df.copy()
    working_df[id_column] = working_df[id_column].map(normalize_id)

    matched_ids: List[str] = []
    missing_in_json: List[str] = []

    for row_index, case_id in working_df[id_column].items():
        if case_id in grade_map:
            working_df.at[row_index, label_column] = grade_map[case_id]
            matched_ids.append(case_id)
        else:
            missing_in_json.append(case_id)

    extra_in_json = sorted(set(grade_map.keys()) - set(matched_ids))

    if mismatch_policy == "drop":
        drop_mask = working_df[id_column].isin(missing_in_json)
        working_df = working_df.loc[~drop_mask].copy()
    elif mismatch_policy not in {"keep", "report"}:
        raise ValueError("mismatch_policy must be one of: keep, drop, report")

    report_rows: List[dict] = []
    for case_id in sorted(set(missing_in_json)):
        report_rows.append({"type": "missing_in_json", "id": case_id})
    for case_id in extra_in_json:
        report_rows.append({"type": "extra_in_json", "id": case_id})

    report_df = pd.DataFrame(report_rows)
    return working_df, report_df


# =====================================================================
# Main execution router
# =====================================================================

def main() -> None:
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    parser = argparse.ArgumentParser(
        description="Clinical sheet integration helper subcommands.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="Print actions and exit.")
    parser.add_argument("--report-only", "--report", action="store_true", help="Log report summary and exit.")

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # audit subcommand
    audit_parser = subparsers.add_parser("audit", help="Compare Excel/CSV grades against JSON indices.")
    audit_parser.add_argument("--excel", required=True, type=Path, help="Input Excel/CSV file")
    audit_parser.add_argument("--json", required=True, type=Path, help=" vertebra_data.json split/grade index file")
    audit_parser.add_argument("--bridge", type=Path, help="VERSE bridge sheet")
    audit_parser.add_argument("--id-column", help="Excel ID column name")
    audit_parser.add_argument("--sheet-name", help="Excel sheet name")
    audit_parser.add_argument("--out-diff", type=Path, help="Output diff report .md path")
    audit_parser.add_argument("--out-not-graded", type=Path, help="Output not-graded .json path")
    audit_parser.add_argument("--out-pure-graded", type=Path, help="Output pure Excel grades .json path")
    audit_parser.add_argument("--out-merged-split", type=Path, help="Output merged split index .json path")

    # update subcommand
    update_parser = subparsers.add_parser("update", help="Update Excel columns from JSON grades.")
    update_parser.add_argument("--xlsx", required=True, help="Input RHLV Excel file")
    update_parser.add_argument("--config", required=True, help="Grade JSON configuration file")
    update_parser.add_argument("--output", default=None, help="Output updated Excel file path")
    update_parser.add_argument(
        "--mismatch_policy",
        default="keep",
        choices=["keep", "drop", "report"],
        help="How to handle mismatch IDs",
    )
    update_parser.add_argument("--id_column", default=None, help="ID column name override")
    update_parser.add_argument("--label_column", default="Label", help="Label column to update")
    update_parser.add_argument("--sheet_name", default=0, help="Excel sheet name/index")

    args = parser.parse_args()

    if args.cmd == "audit":
        excel_graded, excel_not_graded, unresolved = load_excel_entries(
            args.excel,
            id_column=args.id_column,
            sheet_name=args.sheet_name,
            bridge_path=args.bridge,
        )
        json_graded = load_json_entries(args.json)
        report = build_report(excel_graded, json_graded, excel_not_graded)

        if args.report_only:
            print("\n============================================================")
            print("                 CLINICAL AUDIT REPORT")
            print("============================================================")
            print(f"Excel Sheet     : {args.excel}")
            print(f"JSON File       : {args.json}")
            print(f"Mismatches      : {len(report['mismatches'])}")
            print(f"Extra in Excel  : {len(report['extra_in_excel'])}")
            print(f"Extra in JSON   : {len(report['extra_in_json'])}")
            print(f"Unresolved IDs  : {len(unresolved)}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                 CLINICAL AUDIT DRY RUN")
            print("============================================================")
            print(f"Would audit {args.excel} vs {args.json}")
            if args.out_diff:
                print(f"  - Would write diff report to {args.out_diff}")
            if args.out_not_graded:
                print(f"  - Would write not graded cases to {args.out_not_graded}")
            if args.out_merged_split:
                print(f"  - Would write merged splits to {args.out_merged_split}")
            print("============================================================\n")
            return

        if args.out_diff:
            write_markdown_report(report, args.out_diff)
            logger.info(f"Wrote diff report to {args.out_diff}")

        if args.out_not_graded:
            write_not_graded_json(excel_not_graded, args.out_not_graded)
            logger.info(f"Wrote not-graded to {args.out_not_graded}")

        if args.out_pure_graded:
            write_pure_csv_graded_json(excel_graded, args.out_pure_graded)
            logger.info(f"Wrote pure grades to {args.out_pure_graded}")

        if args.out_merged_split:
            json_splits = load_json_with_splits(args.json)
            write_merged_split_json(excel_graded, json_splits, args.out_merged_split)
            logger.info(f"Wrote merged splits to {args.out_merged_split}")

    elif args.cmd == "update":
        grade_map = load_grade_map(args.config)
        df = load_excel_like_table(Path(args.xlsx), args.sheet_name)
        id_col = args.id_column if args.id_column else guess_id_column(df.columns)

        if id_col is None:
            logger.error("Could not find an ID column in the Excel file.")
            return

        matched_count = sum(1 for cid in df[id_col].map(normalize_id) if cid in grade_map)

        if args.report_only:
            print("\n============================================================")
            print("                 CLINICAL UPDATE REPORT")
            print("============================================================")
            print(f"Excel File       : {args.xlsx}")
            print(f"JSON Config      : {args.config}")
            print(f"Total Rows       : {len(df)}")
            print(f"Matched & Updated: {matched_count}")
            print(f"Missing in JSON  : {len(df) - matched_count}")
            print("============================================================\n")
            return

        out_path = resolve_output_path(args.xlsx, args.output)

        if args.dry_run:
            print("\n============================================================")
            print("                 CLINICAL UPDATE DRY RUN")
            print("============================================================")
            print(f"Would update {matched_count} rows in {args.xlsx}")
            print(f"Output would be saved to: {out_path}")
            print("============================================================\n")
            return

        updated_df, report_df = update_rhlv_dataframe(
            df,
            grade_map,
            args.mismatch_policy,
            id_column=id_col,
            label_column=args.label_column,
        )
        write_output_xlsx(updated_df, report_df, out_path)
        logger.info(f"Updated clinical sheet written to {out_path}")


def resolve_output_path(xlsx_path: str, output_path: Optional[str]) -> str:
    if output_path:
        return output_path
    base_dir = os.path.dirname(os.path.abspath(xlsx_path))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(base_dir, f"RHLV_updated_grade_{timestamp}.xlsx")


def write_output_xlsx(updated_df: pd.DataFrame, report_df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        updated_df.to_excel(writer, index=False, sheet_name="RHLV_updated")
        report_df.to_excel(writer, index=False, sheet_name="mismatch_report")


if __name__ == "__main__":
    main()
