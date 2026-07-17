# coding: utf-8

"""
Metadata - Split and Index Management
-------------------------------------
Ported from myutils/make_vertebra_data_json.py.
Traverses folders to build, filter, or merge patient-leakage-free train/val/test split JSON files.
Supports dry-run and report-only options.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# local

import logging
logger = logging.getLogger(__name__)


def strip_nii(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def default_patient_id(sample_id: str) -> str:
    if "_" in sample_id:
        return sample_id.rsplit("_", 1)[0]
    return sample_id


def list_ids(ct_dir: str, label_dir: str) -> List[str]:
    if not os.path.exists(ct_dir) or not os.path.exists(label_dir):
        logger.error(f"Directories do not exist: CT={ct_dir}, Label={label_dir}")
        return []
    ct_ids = {strip_nii(f) for f in os.listdir(ct_dir) if f.endswith((".nii.gz", ".nii"))}
    lb_ids = {strip_nii(f) for f in os.listdir(label_dir) if f.endswith((".nii.gz", ".nii"))}
    ids = sorted(ct_ids & lb_ids)
    return ids


def split_by_patient(
        ids: List[str],
        seed: int,
        train_ratio: float,
        val_ratio: float,
        patient_id_fn=default_patient_id,
) -> Tuple[List[str], List[str], List[str]]:
    by_pid: Dict[str, List[str]] = {}
    for vid in ids:
        by_pid.setdefault(patient_id_fn(vid), []).append(vid)

    pids = list(by_pid.keys())
    random.seed(seed)
    random.shuffle(pids)

    n = len(pids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_p = set(pids[:n_train])
    val_p = set(pids[n_train:n_train + n_val])
    test_p = set(pids[n_train + n_val:])

    def gather(split_pids: set) -> List[str]:
        out = []
        for pid in split_pids:
            out.extend(by_pid[pid])
        return sorted(out)

    return gather(train_p), gather(val_p), gather(test_p)


def make_from_folders(
        ct_dir: str,
        label_dir: str,
        seed: int,
        train_ratio: float,
        val_ratio: float,
        default_grade: int,
) -> Dict[str, Dict[str, int]]:
    ids = list_ids(ct_dir, label_dir)
    tr, va, te = split_by_patient(ids, seed, train_ratio, val_ratio)

    def mk(split_ids: List[str]) -> Dict[str, int]:
        return {sid: int(default_grade) for sid in split_ids}

    return {"train": mk(tr), "val": mk(va), "test": mk(te)}


def load_existing(
        json_path: str,
        max_grade: Optional[int],
        keep_only_splits: Optional[List[str]] = None,
) -> Dict[str, Dict[str, int]]:
    with open(json_path, "r") as f:
        data = json.load(f)

    out = {"train": {}, "val": {}, "test": {}}
    splits = keep_only_splits if keep_only_splits else ["train", "val", "test"]

    for sp in splits:
        if sp not in data:
            continue
        for k, v in data[sp].items():
            g = int(v)
            if max_grade is not None and g > max_grade:
                continue
            out[sp][k] = g

    return out


def merge_jsons(
        inputs: List[Tuple[str, str]],
        take_val_test_from: Optional[str],
        prefix_keys: bool,
        on_collision: str,
) -> Dict[str, Dict[str, int]]:
    loaded = {}
    for tag, path in inputs:
        with open(path, "r") as f:
            loaded[tag] = json.load(f)

    out = {"train": {}, "val": {}, "test": {}}

    def add_split(tag: str, split: str):
        src = loaded[tag].get(split, {})
        for k, v in src.items():
            kk = f"{tag}__{k}" if prefix_keys else k
            if kk in out[split]:
                if on_collision == "error":
                    raise RuntimeError(f"Key collision in split={split}: {kk}")
                elif on_collision == "skip":
                    continue
                elif on_collision == "overwrite":
                    out[split][kk] = int(v)
                else:
                    raise RuntimeError("Unknown on_collision: " + on_collision)
            else:
                out[split][kk] = int(v)

    # train takes everything
    for tag in loaded.keys():
        add_split(tag, "train")

    # val/test either from one dataset only or from all
    if take_val_test_from:
        if take_val_test_from not in loaded:
            raise RuntimeError("take_val_test_from tag not found: " + take_val_test_from)
        add_split(take_val_test_from, "val")
        add_split(take_val_test_from, "test")
    else:
        for tag in loaded.keys():
            add_split(tag, "val")
            add_split(tag, "test")

    return out


def main():
    from biovertebra.core.utils_log import setup_logging
    setup_logging(entry_file=__file__)
    ap = argparse.ArgumentParser(description="make vertebra_data.json split files")
    ap.add_argument("--dry-run", action="store_true", help="Print plans and exit without writing files.")
    ap.add_argument("--report-only", "--report", action="store_true", help="Audit splits and print report only.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("from-folders", help="scan CT/label folders and create split json")
    p1.add_argument("--ct_dir", required=True)
    p1.add_argument("--label_dir", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--train_ratio", type=float, default=0.8)
    p1.add_argument("--val_ratio", type=float, default=0.1)
    p1.add_argument("--default_grade", type=int, default=0)

    p2 = sub.add_parser("from-existing", help="filter an existing split json")
    p2.add_argument("--in_json", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--max_grade", type=int, default=None, help="keep items with grade <= max_grade")
    p2.add_argument("--splits", default="train,val,test", help="comma list of splits to keep")

    p3 = sub.add_parser("merge", help="merge multiple split jsons")
    p3.add_argument("--input", action="append", required=True, help="repeatable TAG=path/to/json")
    p3.add_argument("--out", required=True)
    p3.add_argument("--take_val_test_from", default=None, help="TAG to source val/test from")
    p3.add_argument("--prefix_keys", action="store_true", help="prefix keys as TAG__<id>")
    p3.add_argument("--on_collision", choices=["error", "skip", "overwrite"], default="error")

    args = ap.parse_args()

    if args.cmd == "from-folders":
        data = make_from_folders(
            ct_dir=args.ct_dir,
            label_dir=args.label_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            default_grade=args.default_grade,
        )
        if args.report_only:
            print("\n============================================================")
            print("                 INDEXER GENERATION REPORT")
            print("============================================================")
            print(f"CT Directory     : {args.ct_dir}")
            print(f"Label Directory  : {args.label_dir}")
            print(f"Seed             : {args.seed}")
            print(f"Train Count      : {len(data['train'])}")
            print(f"Val Count        : {len(data['val'])}")
            print(f"Test Count       : {len(data['test'])}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                 INDEXER GENERATION DRY RUN")
            print("============================================================")
            print(f"Would write {len(data['train']) + len(data['val']) + len(data['test'])} indices to {args.out}")
            print(f"Train / Val / Test sizes: {len(data['train'])} / {len(data['val'])} / {len(data['test'])}")
            print("============================================================\n")
            return

        with open(args.out, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        logger.info(f"Wrote to {args.out}")

    elif args.cmd == "from-existing":
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        data = load_existing(args.in_json, args.max_grade, keep_only_splits=splits)
        if args.report_only:
            print("\n============================================================")
            print("                 INDEXER FILTER REPORT")
            print("============================================================")
            print(f"Source JSON      : {args.in_json}")
            print(f"Max Grade Limit  : {args.max_grade}")
            print(f"Filtered Count   : {sum(len(data[sp]) for sp in data)}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                 INDEXER FILTER DRY RUN")
            print("============================================================")
            print(f"Would write filtered existing splits to {args.out}")
            print("============================================================\n")
            return

        with open(args.out, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        logger.info(f"Wrote to {args.out}")

    elif args.cmd == "merge":
        inputs = []
        for it in args.input:
            if "=" not in it:
                raise RuntimeError("Bad --input, expected TAG=PATH: " + it)
            tag, path = it.split("=", 1)
            inputs.append((tag.strip(), path.strip()))

        data = merge_jsons(
            inputs=inputs,
            take_val_test_from=args.take_val_test_from,
            prefix_keys=args.prefix_keys,
            on_collision=args.on_collision,
        )

        if args.report_only:
            print("\n============================================================")
            print("                   INDEXER MERGE REPORT")
            print("============================================================")
            print(f"Merged Inputs    : {len(inputs)}")
            for tag, path in inputs:
                print(f"  - Tag: {tag} | Path: {path}")
            print(f"Merged train size: {len(data['train'])}")
            print(f"Merged val size  : {len(data['val'])}")
            print(f"Merged test size : {len(data['test'])}")
            print("============================================================\n")
            return

        if args.dry_run:
            print("\n============================================================")
            print("                   INDEXER MERGE DRY RUN")
            print("============================================================")
            print(f"Would write merged JSON database to {args.out}")
            print("============================================================\n")
            return

        with open(args.out, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        logger.info(f"Wrote merged output to {args.out}")


if __name__ == "__main__":
    main()
