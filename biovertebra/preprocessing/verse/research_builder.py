#!/usr/bin/env python3
"""
Subject-based VerSe19+20 revised Genant dataset builder.

Use this for the OSF subject layout:
  split/rawdata/sub-xxx/*_ct.nii.gz
  split/derivatives/sub-xxx/*_seg-vert_msk.nii.gz

It pairs raw CT with derivative masks, maps labels by image-series ID,
removes cervical labels from masks, excludes cervical-dominant scans, and
writes clean CSV/JSON plus complete QC reports.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    import nibabel as nib
except ImportError:
    nib = None
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):
        return x


V_DICT = {
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
    6: "C6",
    7: "C7",
    8: "T1",
    9: "T2",
    10: "T3",
    11: "T4",
    12: "T5",
    13: "T6",
    14: "T7",
    15: "T8",
    16: "T9",
    17: "T10",
    18: "T11",
    19: "T12",
    20: "L1",
    21: "L2",
    22: "L3",
    23: "L4",
    24: "L5",
    25: "L6",
    26: "Sacrum",
    27: "Cocc",
    28: "T13",
}
LABEL_TO_ID = {v: k for k, v in V_DICT.items()}
VALID = {0, 1, 2, 3}
CERVICAL = set(range(1, 8))

DEFAULT_CONFIG = {
    "paths": {
        "input_dir": "verse_all",
        "genant_labels_file": "Genant_Fractures_thoracolumbar_reference.csv",
        "output_dir": "verse_subject_research_ready_report_v4",
        "filtered_output_dir": "verse_subject_research_ready_clean_v4",
        "copy_filtered_dataset": True,
    },
    "layout": {
        "split_folder_names": ["01_training", "02_validation", "03_test"],
        "rawdata_dirname": "rawdata",
        "derivatives_dirname": "derivatives",
    },
    "label_file": {
        "id_column_candidates": ["ID", "Id", "id", "verse_ID", "verse_id"],
        "sheet_name": 0,
        "csv_sep": "auto",
    },
    "filtering": {
        "primary_model_vertebra_ids": list(range(8, 25)),
        "mask_vertebra_ids_to_zero": [1, 2, 3, 4, 5, 6, 7, 25, 28],
        "exclude_cervical_dominant_series": True,
        "cervical_dominant_allowed_non_cervical_ids": [8, 9, 10],
        "cervical_dominant_required_absent_ids": list(range(11, 25)),
        "min_valid_primary_labels_to_keep_scan": 1,
        "drop_scan_if_no_primary_vertebrae_in_mask": True,
        "include_non_genant_codes_in_clean_json": False,
    },
    "volume_cropping": {"enabled": True, "padding_voxels": 30, "axes": [0, 1, 2]},
    "output": {
        "layout": "split_series_dirs",
        "copy_ctd_json": True,
        "copy_raw_json": True,
        "copy_snapshot_png": False,
        "ct_suffix": ".nii.gz",
        "seg_suffix": "_seg.nii.gz",
        "ctd_suffix": "_ctd.json",
        "json_key_style": "series_index",
    },
    "json_output": {
        "enabled": True,
        "filename": "vertebra_data_local_clean_revised_v4.json",
        "split_name_map": {
            "01_training": "train",
            "02_validation": "val",
            "03_test": "test",
        },
    },
    "validation": {
        "strict": True,
        "fail_on_label_rows_without_discovered_scan": True,
        "fail_on_unpaired_raw_ct": True,
        "fail_on_duplicate_label_keys": True,
        "fail_on_duplicate_discovered_label_keys": True,
        "fail_on_non_gl_discovered_scans_without_label_row": False,
    },
    "figures": {
        "enabled": True,
        "formats": ["png", "pdf"],
        "dpi": 300,
        "colors": {
            "g0": "#C7D7E8",
            "g1": "#8FBBD3",
            "g2": "#4F93C0",
            "g3": "#1F5F9B",
            "accent": "#2F4858",
            "excluded": "#B8B8B8",
        },
    },
    "performance": {
        "num_workers": 1,
    },
}


@dataclass
class Scan:
    split_folder: str
    split_key: str
    subject_folder: str
    subject_key: str
    ct_path: Path
    seg_path: Path
    ctd_path: Optional[Path]
    raw_json_path: Optional[Path]
    snapshot_path: Optional[Path]
    ct_base: str
    seg_base: str
    label_key: str
    label_verse_id_numeric: Optional[int]
    is_gl: bool
    series_index: int = 0
    series_total: int = 1
    canonical_series_name: str = ""


def need_nib():
    if nib is None:
        raise SystemExit("Install nibabel: pip install nibabel")


def deep_update(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v
    return a


def jd(x):
    return json.dumps(x, ensure_ascii=False)


def strip_nii_gz(p):
    n = Path(p).name
    return n[:-7] if n.endswith(".nii.gz") else Path(n).stem


def norm_key(x):
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    s = str(x).strip()
    if not s:
        return None
    m = re.fullmatch(r"GL0*(\d+)", s, re.I)
    if m:
        return f"GL{int(m.group(1)):03d}"
    m = re.fullmatch(r"(?:sub-)?verse0*(\d+)", s, re.I)
    if m:
        return f"verse{int(m.group(1)):03d}"
    if re.fullmatch(r"\d+(\.0)?", s):
        return f"verse{int(float(s)):03d}"
    return s


def key_num(k):
    m = re.fullmatch(r"verse(\d+)", str(k), re.I) if k else None
    return int(m.group(1)) if m else None


def subject_key(folder):
    for pat, prefix in [
        (r"sub-verse0*(\d+)", "verse"),
        (r"verse0*(\d+)", "verse"),
        (r"sub-gl0*(\d+)", "GL"),
        (r"gl0*(\d+)", "GL"),
    ]:
        m = re.fullmatch(pat, folder, re.I)
        if m:
            return f"{prefix}{int(m.group(1)):03d}"
    return folder


def label_key_from_ct_base(base, folder):
    m = re.search(r"split-verse0*(\d+)", base, re.I)
    if m:
        return f"verse{int(m.group(1)):03d}"
    toks = re.findall(r"verse0*(\d+)", base, re.I)
    if toks:
        return f"verse{int(toks[-1]):03d}"
    toks = re.findall(r"gl0*(\d+)", base, re.I)
    if toks:
        return f"GL{int(toks[-1]):03d}"
    return subject_key(folder)


def split_key(split, cfg):
    return cfg["json_output"]["split_name_map"].get(split, split)


def vlabel(i):
    return V_DICT.get(int(i), f"Unknown_{int(i)}")


def region(i):
    i = int(i)
    if 1 <= i <= 7:
        return "cervical"
    if 8 <= i <= 19 or i == 28:
        return "thoracic"
    if 20 <= i <= 26:
        return "lumbar_sacral"
    return "unknown"


def read_labels(path, cfg):
    path = Path(path)
    suf = path.suffix.lower()
    sheet = cfg["label_file"].get("sheet_name", 0)
    if suf == ".xlsb":
        df = pd.read_excel(path, sheet_name=sheet, engine="pyxlsb")
    elif suf in [".xlsx", ".xls"]:
        df = pd.read_excel(path, sheet_name=sheet)
    elif suf in [".csv", ".txt"]:
        sep = cfg["label_file"].get("csv_sep", "auto")
        df = pd.read_csv(
            path,
            sep=None if sep == "auto" else sep,
            engine="python" if sep == "auto" else None,
        )
    else:
        raise ValueError(f"Unsupported label file: {path}")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    idc = next(
        (c for c in cfg["label_file"]["id_column_candidates"] if c in df.columns), None
    )
    if idc is None:
        raise ValueError(f"No ID column found. Columns: {list(df.columns)}")
    df["label_key"] = df[idc].apply(norm_key)
    df = df[df["label_key"].notna()].copy()
    df["label_verse_id_numeric"] = df["label_key"].apply(key_num)
    levels = [x for x in LABEL_TO_ID if x in df.columns]
    if not levels:
        raise ValueError("No vertebra columns found. Expected T1, T2, ..., L5/L6/T13.")
    df = df[["label_key", "label_verse_id_numeric"] + levels].copy()
    if (
        cfg["validation"].get("fail_on_duplicate_label_keys", True)
        and df["label_key"].duplicated().any()
    ):
        raise ValueError(
            "Duplicate label keys in label file. See INPUT_label_rows_normalized.csv after --no_strict."
        )
    return df


def parse_grade(x):
    if x is None:
        return None, "unavailable"
    try:
        if pd.isna(x):
            return None, "unavailable"
    except Exception:
        pass
    s = str(x).strip()
    if not s:
        return None, "unavailable"
    try:
        g = int(float(s))
    except Exception:
        return None, "non_numeric"
    return (g, "valid_genant") if g in VALID else (g, "non_genant_numeric")


def is_ct(p):
    n = p.name.lower()
    return n.endswith(".nii.gz") and not any(x in n for x in ["seg", "msk", "mask"])


def expected_derivatives(raw_ct, input_root, cfg):
    rel = raw_ct.relative_to(input_root)
    split = rel.parts[0]
    subj = rel.parts[2]
    ddir = input_root / split / cfg["layout"]["derivatives_dirname"] / subj
    base = strip_nii_gz(raw_ct.name)
    prefix = base[:-3] if base.endswith("_ct") else base
    seg = ddir / f"{prefix}_seg-vert_msk.nii.gz"
    ctd = ddir / f"{prefix}_seg-subreg_ctd.json"
    snp = ddir / f"{prefix}_seg-vert_snp.png"
    rawj = raw_ct.parent / f"{base}.json"
    return seg, ctd, snp, rawj if rawj.exists() else None, prefix, ddir


def find_deriv(raw_ct, input_root, cfg):
    seg, ctd, snp, rawj, prefix, ddir = expected_derivatives(raw_ct, input_root, cfg)
    if seg.exists():
        return (
            seg,
            ctd if ctd.exists() else None,
            snp if snp.exists() else None,
            rawj,
            "exact",
        )
    if not ddir.exists():
        return None, None, None, rawj, "derivative_subject_dir_missing"
    cand = sorted(ddir.glob(f"{prefix}*seg-vert_msk.nii.gz"))
    if len(cand) == 1:
        seg = cand[0]
        stem = strip_nii_gz(seg.name).replace("_seg-vert_msk", "")
        ctd = ddir / f"{stem}_seg-subreg_ctd.json"
        snp = ddir / f"{stem}_seg-vert_snp.png"
        return (
            seg,
            ctd if ctd.exists() else None,
            snp if snp.exists() else None,
            rawj,
            "fallback_single_candidate",
        )
    if len(cand) > 1:
        return None, None, None, rawj, "multiple_segmentation_candidates"
    return None, None, None, rawj, "segmentation_not_found"


def discover(input_root, cfg):
    input_root = Path(input_root)
    scans = []
    unpaired = []
    for split in cfg["layout"]["split_folder_names"]:
        rawdir = input_root / split / cfg["layout"]["rawdata_dirname"]
        if not rawdir.exists():
            unpaired.append(
                {
                    "split_folder": split,
                    "issue": "rawdata_dir_missing",
                    "path": str(rawdir),
                }
            )
            continue
        for ct in sorted(rawdir.rglob("*.nii.gz")):
            if not is_ct(ct):
                continue
            rel = ct.relative_to(input_root)
            if len(rel.parts) < 4:
                unpaired.append(
                    {
                        "split_folder": split,
                        "issue": "unexpected_depth",
                        "ct_path": str(ct),
                    }
                )
                continue
            subj = rel.parts[2]
            sk = subject_key(subj)
            base = strip_nii_gz(ct.name)
            lk = label_key_from_ct_base(base, subj)
            seg, ctd, snp, rawj, status = find_deriv(ct, input_root, cfg)
            if seg is None:
                unpaired.append(
                    {
                        "split_folder": split,
                        "subject_folder": subj,
                        "subject_key": sk,
                        "ct_path": str(ct),
                        "ct_base": base,
                        "label_key": lk,
                        "issue": status,
                    }
                )
                continue
            segbase = strip_nii_gz(seg.name).replace("_seg-vert_msk", "")
            scans.append(
                Scan(
                    split,
                    split_key(split, cfg),
                    subj,
                    sk,
                    ct,
                    seg,
                    ctd,
                    rawj,
                    snp,
                    base,
                    segbase,
                    lk,
                    key_num(lk),
                    lk.upper().startswith("GL"),
                )
            )
    groups = {}
    for s in scans:
        groups.setdefault((s.split_folder, s.subject_folder), []).append(s)
    for group in groups.values():
        group = sorted(
            group,
            key=lambda s: (
                (
                    999999
                    if s.label_verse_id_numeric is None
                    else s.label_verse_id_numeric
                ),
                s.label_key,
                s.ct_base,
            ),
        )
        for i, s in enumerate(group):
            s.series_index = i
            s.series_total = len(group)
            if cfg["output"].get("json_key_style") == "split_label":
                s.canonical_series_name = s.seg_base
            else:
                s.canonical_series_name = (
                    s.subject_folder
                    if len(group) == 1
                    else f"{s.subject_folder}_series{i}"
                )
    rows = [s.__dict__.copy() for s in scans]
    for r in rows:
        for k in ["ct_path", "seg_path", "ctd_path", "raw_json_path", "snapshot_path"]:
            r[k] = str(r[k]) if r[k] else ""
    return scans, pd.DataFrame(rows), pd.DataFrame(unpaired)


def mask_ids(seg):
    need_nib()
    img = nib.load(str(seg))
    data = np.asanyarray(img.dataobj)
    return sorted({int(x) for x in np.unique(data) if int(x) > 0})


def classify_scan(s, label_lookup, cfg):
    ids = mask_ids(s.seg_path)
    zero = set(map(int, cfg["filtering"]["mask_vertebra_ids_to_zero"]))
    primary = set(map(int, cfg["filtering"]["primary_model_vertebra_ids"]))
    cleaned = sorted([i for i in ids if i not in zero])
    primary_in_mask = sorted([i for i in cleaned if i in primary])
    nonc = sorted([i for i in ids if i not in CERVICAL])
    allowed = set(cfg["filtering"]["cervical_dominant_allowed_non_cervical_ids"])
    req = set(cfg["filtering"]["cervical_dominant_required_absent_ids"])
    cervical_like = bool(
        cfg["filtering"].get("exclude_cervical_dominant_series", True)
        and len(nonc) > 0
        and set(nonc).issubset(allowed)
        and len(set(nonc) & req) == 0
    )
    row = label_lookup.get(s.label_key)
    labs = []
    nvalid = 0
    for i in ids:
        if row is None:
            grade, status = None, "label_row_missing"
        elif vlabel(i) not in row:
            grade, status = None, "label_column_missing"
        else:
            grade, status = parse_grade(row[vlabel(i)])
        reasons = []
        if i in CERVICAL:
            reasons.append("cervical")
        if i in zero:
            reasons.append("zeroed_in_output_mask")
        if i not in primary:
            reasons.append("outside_primary_T1_L5")
        if status != "valid_genant":
            reasons.append(status)
        inc0 = bool(i in primary and status == "valid_genant")
        if inc0:
            nvalid += 1
        labs.append(
            {
                "split_folder": s.split_folder,
                "split_key": s.split_key,
                "subject_folder": s.subject_folder,
                "subject_key": s.subject_key,
                "canonical_series_name": s.canonical_series_name,
                "series_index": s.series_index,
                "series_total": s.series_total,
                "label_key": s.label_key,
                "label_verse_id_numeric": s.label_verse_id_numeric,
                "is_gl": s.is_gl,
                "ct_path": str(s.ct_path),
                "seg_path": str(s.seg_path),
                "vertebra_id": i,
                "vertebra_label": vlabel(i),
                "anatomy_region": region(i),
                "grade": grade,
                "grade_status": status,
                "is_primary_T1_L5": i in primary,
                "is_zeroed_in_output_mask": i in zero,
                "included_before_scan_filter": inc0,
                "exclusion_reasons_before_scan_filter": jd(reasons),
                "json_key": f"{s.canonical_series_name}_{i}",
            }
        )
    scan_reasons = []
    if row is None:
        scan_reasons.append("label_row_missing")
    if (
        cfg["filtering"].get("drop_scan_if_no_primary_vertebrae_in_mask", True)
        and len(primary_in_mask) == 0
    ):
        scan_reasons.append("no_primary_T1_L5_vertebrae_in_cleaned_mask")
    if cervical_like:
        scan_reasons.append("cervical_dominant_upper_thoracic_remnant")
    if nvalid < int(cfg["filtering"]["min_valid_primary_labels_to_keep_scan"]):
        scan_reasons.append("too_few_valid_primary_Genant_labels")
    kept = len(scan_reasons) == 0
    for r in labs:
        r["kept_scan"] = kept
        r["scan_exclusion_reasons"] = jd(scan_reasons)
        r["included_in_clean_json"] = bool(kept and r["included_before_scan_filter"])
    grades = [
        int(r["grade"])
        for r in labs
        if r["included_in_clean_json"] and r["grade"] in VALID
    ]
    scan = {
        "split_folder": s.split_folder,
        "split_key": s.split_key,
        "subject_folder": s.subject_folder,
        "subject_key": s.subject_key,
        "canonical_series_name": s.canonical_series_name,
        "series_index": s.series_index,
        "series_total": s.series_total,
        "label_key": s.label_key,
        "label_verse_id_numeric": s.label_verse_id_numeric,
        "is_gl": s.is_gl,
        "ct_path": str(s.ct_path),
        "seg_path": str(s.seg_path),
        "ctd_path": str(s.ctd_path) if s.ctd_path else "",
        "raw_json_path": str(s.raw_json_path) if s.raw_json_path else "",
        "snapshot_path": str(s.snapshot_path) if s.snapshot_path else "",
        "has_label_row": row is not None,
        "raw_mask_ids": jd(ids),
        "cleaned_mask_ids": jd(cleaned),
        "primary_T1_L5_ids_in_cleaned_mask": jd(primary_in_mask),
        "is_cervical_dominant": cervical_like,
        "kept_scan": kept,
        "scan_exclusion_reasons": jd(scan_reasons),
        "n_raw_mask_ids": len(ids),
        "n_cleaned_mask_ids": len(cleaned),
        "n_primary_T1_L5_ids_in_cleaned_mask": len(primary_in_mask),
        "n_valid_primary_Genant_labels": nvalid,
        "n_included_clean_json": len(grades),
        "grade_0": sum(g == 0 for g in grades),
        "grade_1": sum(g == 1 for g in grades),
        "grade_2": sum(g == 2 for g in grades),
        "grade_3": sum(g == 3 for g in grades),
        "any_fracture": any(g in [1, 2, 3] for g in grades),
        "modsev_fracture": any(g in [2, 3] for g in grades),
        "max_grade": max(grades) if grades else None,
    }
    return scan, labs


def crop_slices(data, pad, axes):
    nz = np.argwhere(data > 0)
    if nz.size == 0:
        return (slice(None), slice(None), slice(None))
    lo = nz.min(0)
    hi = nz.max(0)
    out = []
    for ax in range(3):
        out.append(
            slice(max(0, int(lo[ax]) - pad), min(data.shape[ax], int(hi[ax]) + pad + 1))
            if ax in axes
            else slice(None)
        )
    return tuple(out)


def crop_img(img, sl):
    data = np.asanyarray(img.dataobj)[sl].copy()
    off = np.array([s.start or 0 for s in sl], float)
    aff = img.affine.copy()
    aff[:3, 3] = aff[:3, :3] @ off + aff[:3, 3]
    out = img.__class__(data, aff, img.header)
    try:
        out.set_sform(aff, code=int(img.get_sform(coded=True)[1]))
        out.set_qform(aff, code=int(img.get_qform(coded=True)[1]))
    except Exception:
        pass
    return out


def copy_scan(s, scan_row, cfg):
    if not scan_row["kept_scan"] or not cfg["paths"].get("copy_filtered_dataset", True):
        return
    need_nib()
    outroot = Path(cfg["paths"]["filtered_output_dir"])
    outdir = (
        (outroot / s.split_key / s.canonical_series_name)
        if cfg["output"].get("layout") == "split_series_dirs"
        else (outroot / s.canonical_series_name)
    )
    outdir.mkdir(parents=True, exist_ok=True)
    seg_img = nib.load(str(s.seg_path))
    seg_data = np.asanyarray(seg_img.dataobj).copy()
    for v in map(int, cfg["filtering"]["mask_vertebra_ids_to_zero"]):
        seg_data[seg_data == v] = 0
    if cfg["volume_cropping"].get("enabled", True):
        sl = crop_slices(
            seg_data,
            int(cfg["volume_cropping"]["padding_voxels"]),
            [int(a) for a in cfg["volume_cropping"]["axes"]],
        )
    else:
        sl = (slice(None), slice(None), slice(None))
    clean_seg = seg_img.__class__(seg_data, seg_img.affine, seg_img.header)
    if cfg["volume_cropping"].get("enabled", True):
        clean_seg = crop_img(clean_seg, sl)
    nib.save(
        clean_seg,
        str(outdir / f"{s.canonical_series_name}{cfg['output']['seg_suffix']}"),
    )
    ct_img = nib.load(str(s.ct_path))
    nib.save(
        crop_img(ct_img, sl) if cfg["volume_cropping"].get("enabled", True) else ct_img,
        str(outdir / f"{s.canonical_series_name}{cfg['output']['ct_suffix']}"),
    )
    if cfg["output"].get("copy_ctd_json", True) and s.ctd_path and s.ctd_path.exists():
        shutil.copy2(
            s.ctd_path,
            outdir / f"{s.canonical_series_name}{cfg['output']['ctd_suffix']}",
        )
    if (
        cfg["output"].get("copy_raw_json", True)
        and s.raw_json_path
        and s.raw_json_path.exists()
    ):
        shutil.copy2(s.raw_json_path, outdir / f"{s.canonical_series_name}_raw_ct.json")
    if (
        cfg["output"].get("copy_snapshot_png", False)
        and s.snapshot_path
        and s.snapshot_path.exists()
    ):
        shutil.copy2(s.snapshot_path, outdir / s.snapshot_path.name)


def write(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def label_long(label_df):
    rows = []
    for _, r in label_df.iterrows():
        for lvl, vid in LABEL_TO_ID.items():
            if lvl in r.index:
                g, st = parse_grade(r[lvl])
                rows.append(
                    {
                        "label_key": r["label_key"],
                        "label_verse_id_numeric": r["label_verse_id_numeric"],
                        "vertebra_id": vid,
                        "vertebra_label": lvl,
                        "grade": g,
                        "grade_status": st,
                    }
                )
    return pd.DataFrame(rows)


def qc_tables(label_df, disc_df, unpaired, labels_all, label_long_df):
    lk = set(label_df["label_key"])
    dk = set(disc_df["label_key"]) if not disc_df.empty else set()
    miss = pd.DataFrame({"label_key": sorted(lk - dk)})
    if not miss.empty:
        miss["label_verse_id_numeric"] = miss["label_key"].apply(key_num)
    no_label = (
        disc_df[~disc_df["label_key"].isin(lk)].copy()
        if not disc_df.empty
        else pd.DataFrame()
    )
    dup = (
        disc_df.groupby("label_key").size().reset_index(name="n_discovered_scans")
        if not disc_df.empty
        else pd.DataFrame()
    )
    dup = dup[dup["n_discovered_scans"] > 1].copy() if not dup.empty else dup
    if labels_all.empty or label_long_df.empty:
        not_in_mask = pd.DataFrame()
    else:
        pairs = set(zip(labels_all["label_key"], labels_all["vertebra_id"]))
        nonempty = label_long_df[label_long_df["grade_status"] != "unavailable"].copy()
        not_in_mask = nonempty[
            [
                (r["label_key"], r["vertebra_id"]) not in pairs
                for _, r in nonempty.iterrows()
            ]
        ].copy()
    return {
        "label_rows_without_discovered_scan": miss,
        "discovered_scans_without_label_row": no_label,
        "duplicate_discovered_label_keys": dup,
        "unpaired_raw_ct_files": unpaired,
        "label_cells_not_in_discovered_masks": not_in_mask,
    }


def validate(qc, cfg):
    if not cfg["validation"].get("strict", True):
        return
    if (
        cfg["validation"].get("fail_on_unpaired_raw_ct", True)
        and not qc["unpaired_raw_ct_files"].empty
    ):
        raise ValueError(
            "Unpaired raw CT files found. See QC_unpaired_raw_ct_files.csv"
        )
    if (
        cfg["validation"].get("fail_on_label_rows_without_discovered_scan", True)
        and not qc["label_rows_without_discovered_scan"].empty
    ):
        raise ValueError(
            "Label rows without discovered CT scans found. See QC_label_rows_without_discovered_scan.csv"
        )
    if (
        cfg["validation"].get("fail_on_duplicate_discovered_label_keys", True)
        and not qc["duplicate_discovered_label_keys"].empty
    ):
        raise ValueError(
            "Duplicate discovered label keys found. See QC_duplicate_discovered_label_keys.csv"
        )
    if (
        cfg["validation"].get("fail_on_non_gl_discovered_scans_without_label_row", True)
        and not qc["discovered_scans_without_label_row"].empty
    ):
        df = qc["discovered_scans_without_label_row"]
        non_gl = df[df["is_gl"] == False] if "is_gl" in df else df
        if not non_gl.empty:
            raise ValueError(
                "Non-GL scans without label rows found. See QC_discovered_scans_without_label_row.csv"
            )


def patient_summary(clean):
    if clean.empty:
        return pd.DataFrame()
    rows = []
    for sid, p in clean.groupby("subject_key"):
        grades = p["grade"].astype(int).tolist()
        rows.append(
            {
                "subject_key": sid,
                "subject_folder": p["subject_folder"].iloc[0],
                "split_key": p["split_key"].iloc[0],
                "n_series": p["canonical_series_name"].nunique(),
                "series_names": jd(sorted(p["canonical_series_name"].unique())),
                "label_keys": jd(sorted(p["label_key"].unique())),
                "n_vertebrae": len(p),
                "grade_0": sum(g == 0 for g in grades),
                "grade_1": sum(g == 1 for g in grades),
                "grade_2": sum(g == 2 for g in grades),
                "grade_3": sum(g == 3 for g in grades),
                "any_fracture": any(g in [1, 2, 3] for g in grades),
                "modsev_fracture": any(g in [2, 3] for g in grades),
                "max_grade": max(grades) if grades else 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["split_key", "subject_key"])


def summary(label_df, disc, scan, clean):
    rows = []
    groups = [("Overall", clean)] + (
        [] if clean.empty else list(clean.groupby("split_key"))
    )
    for name, p in groups:
        sp = scan if name == "Overall" else scan[scan["split_key"] == name]
        dp = disc if name == "Overall" else disc[disc["split_key"] == name]
        grades = p["grade"].astype(int).tolist() if not p.empty else []
        rows.append(
            {
                "scope": name,
                "label_rows_total": len(label_df) if name == "Overall" else "",
                "discovered_paired_scans": len(dp),
                "kept_scans": int(sp["kept_scan"].sum()) if not sp.empty else 0,
                "excluded_scans": (
                    int((sp["kept_scan"] == False).sum()) if not sp.empty else 0
                ),
                "unique_subjects_kept": (
                    p["subject_key"].nunique() if not p.empty else 0
                ),
                "included_vertebrae_T1_L5_valid_Genant": len(p),
                "grade_0": sum(g == 0 for g in grades),
                "grade_1": sum(g == 1 for g in grades),
                "grade_2": sum(g == 2 for g in grades),
                "grade_3": sum(g == 3 for g in grades),
                "any_fracture_G1_G3": sum(g in [1, 2, 3] for g in grades),
                "moderate_severe_G2_G3": sum(g in [2, 3] for g in grades),
            }
        )
    return pd.DataFrame(rows)


def clean_json(clean, cfg, outdir):
    if not cfg["json_output"].get("enabled", True):
        return None
    out = {}
    for split, p in clean.groupby("split_key"):
        out[str(split)] = {
            str(r["json_key"]): int(r["grade"])
            for _, r in p.sort_values(
                ["canonical_series_name", "vertebra_id"]
            ).iterrows()
        }
    path = Path(outdir) / cfg["json_output"]["filename"]
    path.write_text(json.dumps(out, indent=2))
    return path


def plots(clean, scan, patient, outdir, cfg):
    if not cfg["figures"].get("enabled", True) or plt is None:
        return []
    figdir = Path(outdir) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    colors = cfg["figures"]["colors"]
    files = []

    def save(fig, name):
        for fmt in cfg["figures"].get("formats", ["png"]):
            p = figdir / f"{name}.{fmt}"
            fig.savefig(p, dpi=int(cfg["figures"]["dpi"]), bbox_inches="tight")
            files.append(str(p))
        plt.close(fig)

    if not scan.empty:
        vals = [
            len(scan),
            int(scan["kept_scan"].sum()),
            int((scan["is_cervical_dominant"] == True).sum()),
            int((scan["has_label_row"] == False).sum()),
        ]
        labs = [
            "Discovered\npaired scans",
            "Kept\nscans",
            "Cervical-like\nexcluded",
            "No label row\nexcluded",
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(
            labs,
            vals,
            color=[
                colors["accent"],
                colors["g2"],
                colors["excluded"],
                colors["excluded"],
            ],
            edgecolor="white",
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(vals) * 0.02,
                str(v),
                ha="center",
                fontweight="bold",
            )
        ax.set_title("Subject-based VerSe19+20 preparation flow")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
        save(fig, "figure_01_data_preparation_flow")
    if not clean.empty:
        gcols = {0: colors["g0"], 1: colors["g1"], 2: colors["g2"], 3: colors["g3"]}
        order = [V_DICT[i] for i in cfg["filtering"]["primary_model_vertebra_ids"]]
        cnt = (
            clean.groupby(["vertebra_label", "grade"])
            .size()
            .unstack(fill_value=0)
            .reindex([x for x in order if x in set(clean["vertebra_label"])])
            .fillna(0)
        )
        for g in [0, 1, 2, 3]:
            if g not in cnt:
                cnt[g] = 0
        fig, ax = plt.subplots(figsize=(10, 4.5))
        bot = np.zeros(len(cnt))
        for g in [0, 1, 2, 3]:
            ax.bar(
                cnt.index,
                cnt[g].values,
                bottom=bot,
                label=f"G{g}",
                color=gcols[g],
                edgecolor="white",
            )
            bot += cnt[g].values
        ax.set_title("Final Genant grade distribution by vertebral level")
        ax.set_xlabel("Vertebral level")
        ax.set_ylabel("Count")
        ax.legend(frameon=False, ncol=4)
        ax.grid(axis="y", alpha=0.25)
        save(fig, "figure_02_grade_distribution_by_level")
        sc = clean.groupby(["split_key", "grade"]).size().unstack(fill_value=0)
        for g in [0, 1, 2, 3]:
            if g not in sc:
                sc[g] = 0
        sc = sc[[0, 1, 2, 3]]
        order2 = [x for x in ["train", "val", "test"] if x in sc.index] + [
            x for x in sc.index if x not in ["train", "val", "test"]
        ]
        sc = sc.loc[order2]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bot = np.zeros(len(sc))
        for g in [0, 1, 2, 3]:
            ax.bar(
                sc.index,
                sc[g].values,
                bottom=bot,
                label=f"G{g}",
                color=gcols[g],
                edgecolor="white",
            )
            bot += sc[g].values
        ax.set_title("Final Genant grade distribution by split")
        ax.set_xlabel("Split")
        ax.set_ylabel("Count")
        ax.legend(frameon=False, ncol=4)
        ax.grid(axis="y", alpha=0.25)
        save(fig, "figure_03_grade_distribution_by_split")
    return files


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--write_default_config")
    ap.add_argument(
        "--data-dir",
        "--data_dir",
        "--input-dir",
        "--input_dir",
        "--input-root",
        dest="input_dir",
    )
    ap.add_argument("--genant_labels_file")
    ap.add_argument(
        "--output-dir",
        "--output_dir",
        "--output-root",
        dest="output_dir",
    )
    ap.add_argument(
        "--filtered-output-dir",
        "--filtered_output_dir",
        dest="filtered_output_dir",
    )
    ap.add_argument("--no_copy", action="store_true")
    ap.add_argument("--no_strict", action="store_true")
    ap.add_argument("--num-workers", type=int, help="Number of worker processes for parallel execution")
    ap.add_argument("--dry-run", action="store_true", help="Print dataset building plan without execution.")
    ap.add_argument("--report-only", "--report", action="store_true", help="Perform checks and print a quick report.")
    args = ap.parse_args(argv)
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.write_default_config:
        Path(args.write_default_config).write_text(json.dumps(cfg, indent=2))
        print("wrote", args.write_default_config)
        return

    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
            print(f"Config file not found. Generated default config example at: {config_path}")
        deep_update(cfg, json.loads(config_path.read_text()))
    else:
        # Check for research_config.json in current directory or package directory
        cwd_config = Path("research_config.json")
        pkg_config = Path(__file__).parent / "research_config.json"
        if cwd_config.exists():
            deep_update(cfg, json.loads(cwd_config.read_text()))
        elif pkg_config.exists():
            deep_update(cfg, json.loads(pkg_config.read_text()))
        else:
            cwd_config.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
            print(f"No config specified and research_config.json not found. Generated example config at: {cwd_config}")
            deep_update(cfg, json.loads(cwd_config.read_text()))

    if args.input_dir:
        cfg["paths"]["input_dir"] = args.input_dir
    if args.genant_labels_file:
        cfg["paths"]["genant_labels_file"] = args.genant_labels_file
    if args.output_dir:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.filtered_output_dir:
        cfg["paths"]["filtered_output_dir"] = args.filtered_output_dir
    if args.no_copy:
        cfg["paths"]["copy_filtered_dataset"] = False
    if args.no_strict:
        cfg["validation"]["strict"] = False
    if args.num_workers is not None:
        cfg["performance"]["num_workers"] = args.num_workers

    outdir = Path(cfg["paths"]["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    labels = read_labels(Path(cfg["paths"]["genant_labels_file"]), cfg)
    lookup = {r["label_key"]: r.to_dict() for _, r in labels.iterrows()}
    llong = label_long(labels)
    scans, disc, unpaired = discover(Path(cfg["paths"]["input_dir"]), cfg)

    if args.report_only:
        print("\n============================================================")
        print("            VERSE BUILDER REPORT (CONSOLE ONLY)")
        print("============================================================")
        print(f"Input Directory : {cfg['paths']['input_dir']}")
        print(f"Labels File     : {cfg['paths']['genant_labels_file']}")
        print(f"Scans Discovered: {len(scans)}")
        print(f"Unpaired Scans  : {len(unpaired)}")
        print(f"Clinical Labels : {len(labels)}")
        print(f"Output Directory: {outdir}")
        print("============================================================\n")
        return

    if args.dry_run:
        print("\n============================================================")
        print("                   VERSE BUILDER DRY RUN")
        print("============================================================")
        print(f"Would process {len(scans)} scans → {outdir}")
        for idx, s in enumerate(scans[:10]):
            print(f"  [Plan] Scan: {s.subject_key} | CT: {s.ct_path.name} | Seg: {s.seg_path.name}")
        if len(scans) > 10:
            print(f"  ... and {len(scans) - 10} more scans.")
        print("============================================================\n")
        return

    srows = []
    lrows = []

    num_workers = cfg.get("performance", {}).get("num_workers", 1)
    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(classify_scan, s, lookup, cfg): s
                for s in scans
            }
            for fut in tqdm(
                as_completed(futures),
                total=len(scans),
                desc="Reading masks and labels (parallel)",
                unit="scan"
            ):
                sr, lr = fut.result()
                srows.append(sr)
                lrows.extend(lr)
    else:
        for s in tqdm(scans, desc="Reading masks and labels", unit="scan"):
            sr, lr = classify_scan(s, lookup, cfg)
            srows.append(sr)
            lrows.extend(lr)

    scan = pd.DataFrame(srows)
    labs = pd.DataFrame(lrows)
    if not scan.empty:
        scan = scan.sort_values(
            ["split_key", "subject_folder", "series_index", "label_key"]
        ).reset_index(drop=True)
    if not labs.empty:
        labs = labs.sort_values(
            ["split_key", "subject_folder", "series_index", "vertebra_id"]
        ).reset_index(drop=True)
    q = qc_tables(labels, disc, unpaired, labs, llong)
    write(labels, outdir / "INPUT_label_rows_normalized.csv")
    write(llong, outdir / "INPUT_label_file_long_all_levels.csv")
    write(disc, outdir / "DISCOVERED_rawdata_derivatives_pairs.csv")
    write(unpaired, outdir / "QC_unpaired_raw_ct_files.csv")
    write(scan, outdir / "SCAN_level_mapping_and_filter_report.csv")
    write(labs, outdir / "AUDIT_all_mask_vertebrae_with_label_status.csv")
    for name, df in q.items():
        write(df, outdir / f"QC_{name}.csv")
    validate(q, cfg)
    clean = labs[labs["included_in_clean_json"] == True].copy().reset_index(drop=True)
    if not clean.empty:
        clean["grade"] = clean["grade"].astype(int)
        clean["target_grade_4class"] = clean["grade"]
        clean["target_any_fx_1_3_vs_0"] = (clean["grade"] >= 1).astype(int)
        clean["target_modsev_2_3_vs_0_1"] = (clean["grade"] >= 2).astype(int)
    excluded = (
        labs[labs["included_in_clean_json"] == False].copy().reset_index(drop=True)
    )
    non_gen = (
        labs[labs["grade_status"].isin(["non_genant_numeric", "non_numeric"])]
        .copy()
        .reset_index(drop=True)
    )
    missing = (
        labs[
            labs["grade_status"].isin(
                ["unavailable", "label_row_missing", "label_column_missing"]
            )
        ]
        .copy()
        .reset_index(drop=True)
    )
    cerv = (
        scan[scan["is_cervical_dominant"] == True].copy().reset_index(drop=True)
        if not scan.empty
        else pd.DataFrame()
    )
    pat = patient_summary(clean)
    summ = summary(labels, disc, scan, clean)
    write(clean, outdir / "DATASET_research_ready_T1_L5_valid_Genant_long.csv")
    if not clean.empty:
        level_order = [
            V_DICT[i] for i in cfg["filtering"]["primary_model_vertebra_ids"]
        ]
        wide = clean.pivot_table(
            index=[
                "split_key",
                "subject_folder",
                "subject_key",
                "canonical_series_name",
                "label_key",
                "label_verse_id_numeric",
            ],
            columns="vertebra_label",
            values="grade",
            aggfunc="first",
        ).reset_index()
        cols = [x for x in level_order if x in wide.columns]
        write(
            wide[
                [
                    "split_key",
                    "subject_folder",
                    "subject_key",
                    "canonical_series_name",
                    "label_key",
                    "label_verse_id_numeric",
                ]
                + cols
            ],
            outdir / "DATASET_research_ready_T1_L5_valid_Genant_wide.csv",
        )
    write(excluded, outdir / "EXCLUDED_vertebrae_not_in_clean_json.csv")
    write(non_gen, outdir / "EXCLUDED_non_Genant_codes.csv")
    write(missing, outdir / "AUDIT_missing_or_unavailable_label_cells.csv")
    write(cerv, outdir / "EXCLUDED_cervical_dominant_series.csv")
    write(pat, outdir / "PATIENT_group_level_summary.csv")
    write(summ, outdir / "REPORT_research_ready_summary.csv")
    js = clean_json(clean, cfg, outdir)
    if cfg["paths"].get("copy_filtered_dataset", True):
        by = {r["canonical_series_name"]: r.to_dict() for _, r in scan.iterrows()}
        if num_workers > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(copy_scan, s, by[s.canonical_series_name], cfg): s
                    for s in scans
                }
                for fut in tqdm(
                    as_completed(futures),
                    total=len(scans),
                    desc="Copying kept scans (parallel)",
                    unit="scan"
                ):
                    fut.result()
        else:
            for s in tqdm(scans, desc="Copying kept scans", unit="scan"):
                copy_scan(s, by[s.canonical_series_name], cfg)
    fig_files = plots(clean, scan, pat, outdir, cfg)
    run = {
        "label_rows": len(labels),
        "discovered_raw_ct_derivative_pairs": len(disc),
        "unpaired_raw_ct_files": len(unpaired),
        "label_rows_without_discovered_scan": len(
            q["label_rows_without_discovered_scan"]
        ),
        "discovered_scans_without_label_row": len(
            q["discovered_scans_without_label_row"]
        ),
        "discovered_GL_scans_without_label_row": (
            int(q["discovered_scans_without_label_row"]["is_gl"].sum())
            if not q["discovered_scans_without_label_row"].empty
            and "is_gl" in q["discovered_scans_without_label_row"].columns
            else 0
        ),
        "kept_scans": int(scan["kept_scan"].sum()) if not scan.empty else 0,
        "excluded_scans": (
            int((scan["kept_scan"] == False).sum()) if not scan.empty else 0
        ),
        "excluded_cervical_dominant_series": len(cerv),
        "included_T1_L5_valid_Genant_vertebrae": len(clean),
        "grade_counts": (
            {str(g): int((clean["grade"] == g).sum()) for g in [0, 1, 2, 3]}
            if not clean.empty
            else {}
        ),
        "any_fracture_G1_G3": (
            int((clean["grade"] >= 1).sum()) if not clean.empty else 0
        ),
        "moderate_severe_G2_G3": (
            int((clean["grade"] >= 2).sum()) if not clean.empty else 0
        ),
        "clean_json": str(js) if js else None,
        "figure_files": fig_files,
    }
    (outdir / "run_summary.json").write_text(json.dumps(run, indent=2))
    (outdir / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    print("\nRESEARCH-READY SUMMARY")
    print(summ.to_string(index=False))
    print("\nRun summary:")
    print(json.dumps(run, indent=2))
    print("\nReports written to:", outdir)


if __name__ == "__main__":
    main()
