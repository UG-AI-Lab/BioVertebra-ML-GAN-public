"""Reproduce the revision's observed heights and deterministic reference controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import itertools
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from biovertebra.measurements.rhlv import measure_real_shape
from .data import (ADDED, FOLDS, REGIONS, SHAPE, case_file, case_level, crop_digest, digest, fold_pair,
                   load_crop, regional_losses, write_json)

HEIGHTS = [f"matched_{region}_mm" for region in REGIONS]
NEIGHBOR = [f"neighbor_loss_{region}" for region in REGIONS]
TEMPLATE = [f"template_loss_{region}" for region in REGIONS]
UNSCALED = [f"template_unscaled_loss_{region}" for region in REGIONS]
LEVEL = [f"level_relative_{region}" for region in REGIONS]
PAIR_HEIGHTS = [f"pair_observed_{region}_mm" for region in REGIONS]
OPERATOR_STEPS = (
    ("slice_span", False, False, False),
    ("slice_occupancy", True, False, False),
    ("central_occupancy", True, True, False),
    ("matched19", True, True, True),
)


def operator_features(mask, occupancy, central, filtered):
    """Pool single-mask heights with the paper's specified support and column filters."""
    foreground = np.where(mask)[2]
    if not foreground.size:
        raise ValueError("Cannot measure an empty observed target")
    start, stop = 0, mask.shape[2]
    if central:
        center = int(foreground.mean())
        half = max(1, (int(foreground.max()) - int(foreground.min())) // 5)
        start, stop = max(0, center - half), min(stop, center + half)
    regions = [[], [], []]
    for z in range(start, stop):
        section = mask[:, :, z]
        ap = np.where(section)[1]
        if not ap.size:
            continue
        first, last = int(ap.min()), int(ap.max())
        width = last - first
        edges = (first, int(first + width / 3), int(first + 2 * width / 3), last + 1)
        counts = section.sum(axis=0)
        if occupancy:
            heights = counts.astype(np.float32)
        else:
            bottom = section.argmax(axis=0)
            top = len(section) - section[::-1].argmax(axis=0)
            heights = np.where(counts > 0, top - bottom, 0).astype(np.float32)
        cutoff = .70 * heights[int(ap.mean())] if filtered else 0.
        for values, lo, hi in zip(regions, edges[:-1], edges[1:]):
            region = heights[lo:hi]
            values.extend(region[region > cutoff])
    return [float(np.mean(values)) if values else np.nan for values in regions]


@dataclass(frozen=True)
class Patch:
    lo: tuple[int, int, int]
    bits: np.ndarray

    @property
    def center(self):
        return np.asarray(self.lo) + (np.asarray(self.bits.shape) - 1) // 2


def tight(mask):
    bounds = [np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
              for axis in range(3)]
    if not len(bounds[0]):
        return None
    lo = tuple(int(v[0]) for v in bounds)
    slices = tuple(slice(s, int(v[-1]) + 1) for s, v in zip(lo, bounds))
    return Patch(lo, np.ascontiguousarray(mask[slices], dtype=bool))


def place(bits, lo, shape=SHAPE):
    """Place a mask without resizing, interpolation, or wrap at crop boundaries."""
    out, lo = np.zeros(shape, bool), np.asarray(lo)
    start, stop = np.maximum(0, lo), np.minimum(shape, lo + bits.shape)
    if np.all(start < stop):
        dst = tuple(slice(int(s), int(t)) for s, t in zip(start, stop))
        src = tuple(slice(int(s), int(t)) for s, t in zip(start - lo, stop - lo))
        out[dst] = bits[src]
    return out


def neighbor_ratios(target, neighbors):
    heights = [f"real_height_{region}" for region in REGIONS]

    def spans(patch):
        if patch is None:
            return np.full(3, np.nan)
        values = measure_real_shape(patch.bits)
        return np.asarray([values[key] for key in heights], float)

    obs, ctx = spans(target), np.vstack([spans(neighbor) for neighbor in neighbors])
    valid = np.isfinite(ctx) & (ctx > 0)
    counts = valid.sum(axis=0)
    mean = np.divide(np.where(valid, ctx, 0).sum(axis=0), counts, out=np.full(3, np.nan), where=counts > 0)
    return np.divide(mean - obs, mean, out=np.full(3, np.nan),
                     where=(counts > 0) & np.isfinite(obs) & (obs > 0))


def fit_templates(observed, patches, shape=SHAPE):
    """Fit one majority-occupancy mask per level and unordered excluded pair."""
    origin = (np.asarray(shape) - 1) // 2
    results = {}
    for level, part in observed.groupby("vertebra_level", sort=True):
        votes, counts = {k: np.zeros(shape, np.uint16) for k in FOLDS}, dict.fromkeys(FOLDS, 0)
        for row in part.loc[part.true_grade.eq(0)].itertuples(index=False):
            patch = patches[row.case_id]
            lo = origin + np.asarray(patch.lo) - patch.center
            stop = lo + patch.bits.shape
            counts[row.patient_fold] += 1
            if (lo < 0).any() or (stop > shape).any() or counts[row.patient_fold] > np.iinfo(np.uint16).max:
                raise ValueError("Invalid centered mask or fitting count")
            votes[row.patient_fold][tuple(slice(int(s), int(t)) for s, t in zip(lo, stop))] += patch.bits
        for pair in itertools.combinations(FOLDS, 2):
            groups = sorted(set(FOLDS) - set(pair))
            count = sum(counts[k] for k in groups)
            if not 0 < count <= np.iinfo(np.uint16).max:
                raise ValueError(f"Invalid template membership for pair {pair} and level {level}")
            total = np.zeros(shape, np.uint16)
            for group in groups:
                total += votes[group]
            patch = tight(total > count // 2)
            if patch is None:
                raise ValueError(f"Empty template for pair {pair} and level {level}")
            results[(*pair, int(level))] = (patch.bits, np.asarray(patch.lo) - origin)
    return results


def fit_level_medians(observed, heights):
    """Medians use the same observed operator on Grade-0 fitting targets only."""
    if not heights.index.is_unique or set(heights.index) != set(observed.case_id):
        raise ValueError("One single-mask height row is required per cohort target")
    medians = {}
    for level, part in observed.groupby("vertebra_level", sort=True):
        for pair in itertools.combinations(FOLDS, 2):
            fitting = part.loc[part.true_grade.eq(0) & ~part.patient_fold.isin(pair), "case_id"]
            if fitting.empty:
                raise ValueError(f"No healthy targets for pair {pair} and level {level}")
            values = heights.loc[fitting, HEIGHTS].median(skipna=True).to_numpy(float)
            if not (values[np.isfinite(values)] > 0).all():
                raise ValueError(f"Nonpositive fitting median for pair {pair} and level {level}")
            medians[(*pair, int(level))] = values
    return medians


def _measure_observed(job):
    crops, case, expected = job
    ct, labels, level = load_crop(case_file(crops, "CT", case), case_file(crops, "label", case))
    if crop_digest(ct, labels) != expected:
        raise ValueError(f"Prepared crop changed: {case}")
    observed = labels == level
    patch = tight(observed)
    ratios = neighbor_ratios(patch, [tight(labels == i) for i in (level - 1, level + 1)])
    row = dict(case_id=case, **dict(zip(NEIGHBOR, ratios)))
    for arm, *settings in OPERATOR_STEPS:
        columns = HEIGHTS if arm == "matched19" else [f"{arm}_{r}_mm" for r in REGIONS]
        row.update(zip(columns, operator_features(patch.bits, *settings)))
    return row, patch


def _init_template_jobs(templates):
    global _TEMPLATES
    _TEMPLATES = templates


def _measure_templates(job):
    case, fold, patch = job
    observed = place(patch.bits, patch.lo)
    own = case_level(case)
    rows = []
    for a, b in sorted({fold_pair(outer, fold) for outer in FOLDS}):
        bits, offset = _TEMPLATES[a, b, own]
        ref = place(bits, patch.center + offset)
        active = tight(ref)
        if active is None:
            scaled = unscaled = dict.fromkeys(ADDED, np.nan)
        else:
            # Trim only shared SI/AP zero padding; keep the full LR lattice.
            lo = np.minimum(patch.lo, active.lo)
            stop = np.maximum(np.asarray(patch.lo) + patch.bits.shape, np.asarray(active.lo) + active.bits.shape)
            clip = (slice(lo[0], stop[0]), slice(lo[1], stop[1]), slice(None))
            o, r = np.ascontiguousarray(observed[clip]), np.ascontiguousarray(ref[clip])
            scaled, _ = regional_losses(o, r)
            unscaled, _ = regional_losses(o, r, apply_scaling=False)
        rows.append(dict(case_id=case, exclude_a=a, exclude_b=b,
                         **dict(zip(TEMPLATE, scaled.values())), **dict(zip(UNSCALED, unscaled.values()))))
    return rows


def prepare_controls(crops, prepared, output, workers=4):
    """Measure deterministic controls using the same checked crop and cohort inputs."""
    from .reproduce import _prepared, validate_cohort

    out = Path(output)
    if workers < 1 or out.exists():
        raise ValueError("Choose positive workers and a new control output directory")
    data, order, cohort = _prepared(prepared)
    validate_cohort(data, order)
    checks = ((Path(crops), row.case_id, row.crop_sha256) for row in data.itertuples(index=False))
    with threadpool_limits(limits=1):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            measured = dict()
            patches = dict()
            for i, (row, patch) in enumerate(pool.map(_measure_observed, checks, chunksize=4), 1):
                measured[row["case_id"]] = row
                patches[row["case_id"]] = patch
                if i % 500 == 0 or i == len(data):
                    print(f"Observed measurements: {i:,}/{len(data):,}", flush=True)
        templates = fit_templates(data, patches)
        jobs = ((row.case_id, row.patient_fold, patches[row.case_id]) for row in data.itertuples(index=False))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_template_jobs, initargs=(templates,)) as pool:
            rows = []
            for i, result in enumerate(pool.map(_measure_templates, jobs, chunksize=4), 1):
                rows.extend(result)
                if i % 500 == 0 or i == len(data):
                    print(f"Template measurements: {i:,}/{len(data):,}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".controls-") as temp:
        stage = Path(temp) / "controls"
        stage.mkdir()
        pd.DataFrame(measured.values()).to_csv(stage / "observed.csv", index=False)
        pd.DataFrame(rows).to_csv(stage / "template.csv", index=False)
        write_json(stage / "completed.json", dict(
            cohort_sha256=cohort["observed_sha256"],
            observed_sha256=digest(stage / "observed.csv"), template_sha256=digest(stage / "template.csv")))
        stage.rename(out)
