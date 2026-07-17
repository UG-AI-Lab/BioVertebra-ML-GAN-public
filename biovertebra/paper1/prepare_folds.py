from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data.folds import load_predefined_folds


def prepare_fold_labels(grades_path: str | Path, folds_path: str | Path, output_root: str | Path) -> list[Path]:
    """Create the recorded rotating train/validation/test manifests.

    Outer fold ``k`` is test, ``(k + 1) % 5`` is validation, and the other
    folds are training. The public fold file contains no fracture grades.
    """
    payload = json.loads(Path(grades_path).read_text(encoding="utf-8"))
    grades: dict[str, int] = {}
    for mapping in payload.values():
        if not isinstance(mapping, dict):
            continue
        for case_id, grade in mapping.items():
            case_id, grade = str(case_id), int(grade)
            if case_id in grades and grades[case_id] != grade:
                raise ValueError(f"Conflicting grades for {case_id}")
            grades[case_id] = grade

    fold_table = load_predefined_folds(folds_path)
    assignments = {str(row.case_id): int(row.fold) for row in fold_table.itertuples(index=False)}
    if set(grades) != set(assignments):
        raise ValueError(
            "Grade/fold case mismatch: "
            f"grades_without_fold={len(set(grades) - set(assignments))}, "
            f"folds_without_grade={len(set(assignments) - set(grades))}"
        )
    fold_ids = sorted(set(assignments.values()))
    if fold_ids != list(range(len(fold_ids))):
        raise ValueError(f"Fold identifiers must be contiguous from zero: {fold_ids}")

    root = Path(output_root)
    written = []
    for test_fold in fold_ids:
        val_fold = (test_fold + 1) % len(fold_ids)
        split = {"train": {}, "val": {}, "test": {}}
        for case_id in sorted(grades):
            assigned = assignments[case_id]
            key = "test" if assigned == test_fold else "val" if assigned == val_fold else "train"
            split[key][case_id] = grades[case_id]
        path = root / f"fold_{test_fold}" / "labels.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the paper's five patient-level split manifests.")
    parser.add_argument("--grades", required=True, help="Local grade JSON produced during cohort preparation.")
    parser.add_argument("--folds", required=True, help="Public grade-free case-to-fold JSON.")
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    paths = prepare_fold_labels(args.grades, args.folds, args.output_root)
    print(f"Wrote {len(paths)} fold manifests under {Path(args.output_root).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
