"""Patient-clustered grading metrics and paired intervals for Paper 1."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

PRIMARY_ENDPOINTS = ("qwk", "sensitivity", "pooled_average_precision")
METADATA = ["case_id", "patient_id", "canonical_patient_id", "true_grade", "fold"]
CONTRASTS = (("gan", "observed16"), ("sdf", "observed16"), ("gan", "sdf"))

def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def weighted_confusions(y: np.ndarray, pred: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    indicators = np.eye(n * n, dtype=float)[n * y + pred]
    return (weights @ indicators).reshape(-1, n, n)


def weighted_ap(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Tie-aware noninterpolated AP equivalent to sklearn sample_weight AP."""
    order = np.argsort(-score, kind="stable")
    ordered_scores = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_scores) != 0) + 1]
    mass = np.add.reduceat(weights[:, order], starts, axis=1)
    positives = np.add.reduceat(weights[:, order] * y[order][None, :], starts, axis=1)
    precision = divide(np.cumsum(positives, axis=1), np.cumsum(mass, axis=1))
    return divide((precision * positives).sum(axis=1), positives.sum(axis=1))

def _safe_divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan, float), where=denominator != 0)


def weighted_auroc(y, scores, weights):
    """Tie-aware weighted rank AUC for many patient-bootstrap draws.

    An undefined one-class draw is retained as NA, not silently redrawn.
    """
    y = np.asarray(y, int)
    order = np.argsort(np.asarray(scores), kind="stable")
    ordered = np.asarray(scores)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered) != 0) + 1]
    positive = np.add.reduceat(weights[:, order] * y[order][None, :], starts, axis=1)
    negative = np.add.reduceat(weights[:, order] * (1-y[order])[None, :], starts, axis=1)
    wins = (positive * (np.cumsum(negative, axis=1)-negative/2)).sum(axis=1)
    return _safe_divide(wins, positive.sum(axis=1)*negative.sum(axis=1))


def _metric_arrays(group, weights):
    grades = group.true_grade.to_numpy(int)
    cm = weighted_confusions(grades, group.pred_grade.to_numpy(int), weights, 4)
    actual, predicted = cm.sum(axis=2), cm.sum(axis=1)
    cost = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2 / 9.
    observed_cost = (cm * cost).sum(axis=(1, 2))
    expected_cost = _safe_divide((actual[:, :, None] * predicted[:, None, :] * cost).sum(axis=(1, 2)), cm.sum(axis=(1, 2)))
    diagonal = np.diagonal(cm, axis1=1, axis2=2)
    per_grade_f1 = np.divide(2*diagonal, actual+predicted, out=np.zeros_like(diagonal), where=actual+predicted != 0)
    binary_y = (grades >= 2).astype(int)
    binary = weighted_confusions(binary_y, group.pred_g2.to_numpy(int), weights, 2)
    tn, fp, fn, tp = binary[:, 0, 0], binary[:, 0, 1], binary[:, 1, 0], binary[:, 1, 1]
    positives = (weights * binary_y[None, :]).sum(axis=1)
    ap = weighted_ap(binary_y, group.margin.to_numpy(float), weights)
    ap[positives == 0] = np.nan
    fold_ap, fold_auc, fold_pairs = np.zeros(len(weights)), np.zeros(len(weights)), np.zeros(len(weights))
    for fold in sorted(group.fold.unique()):
        mask = group.fold.eq(fold).to_numpy()
        positive = (weights[:, mask] * binary_y[mask][None, :]).sum(axis=1)
        fold_ap += positive * weighted_ap(binary_y[mask], group.margin.to_numpy(float)[mask], weights[:, mask])
        negative = weights[:, mask].sum(axis=1)-positive
        pairs = positive*negative
        auc = weighted_auroc(binary_y[mask], group.margin.to_numpy(float)[mask], weights[:, mask])
        fold_auc += np.nan_to_num(auc, nan=0.)*pairs
        fold_pairs += pairs
    distance = np.abs(np.arange(4)[:, None]-np.arange(4)[None, :])
    total = cm.sum(axis=(1, 2))
    return {"qwk": 1-_safe_divide(observed_cost, expected_cost), "macro_f1": per_grade_f1.mean(axis=1),
            "ordinal_mae": _safe_divide((cm*distance).sum(axis=(1, 2)), total),
            "within_one_grade_accuracy": _safe_divide((cm*(distance <= 1)).sum(axis=(1, 2)), total),
            "sensitivity": _safe_divide(tp, tp+fn), "specificity": _safe_divide(tn, tn+fp),
            "precision": _safe_divide(tp, tp+fp), "binary_f1": _safe_divide(2*tp, 2*tp+fp+fn),
            "binary_accuracy": _safe_divide(tp+tn, tp+tn+fp+fn),
            "binary_balanced_accuracy": (_safe_divide(tp,tp+fn)+_safe_divide(tn,tn+fp))/2,
            "pooled_average_precision": ap, "fold_positive_weighted_average_precision": _safe_divide(fold_ap, positives),
            "pooled_auroc": weighted_auroc(binary_y, group.margin.to_numpy(float), weights),
            "fold_pair_weighted_auroc": _safe_divide(fold_auc, fold_pairs)}


def _interval(values, family_size=0):
    valid = np.isfinite(values)
    if not valid.any():
        return dict(ci95_low=np.nan, ci95_high=np.nan, family_low=np.nan, family_high=np.nan,
                    valid_draws=0, undefined_draws=len(values), undefined_draw_indices=json.dumps(list(range(len(values)))))
    lo, hi = np.quantile(values[valid], [.025, .975])
    adjusted = np.quantile(values[valid], [.05/(2*family_size), 1-.05/(2*family_size)]) if family_size else [np.nan, np.nan]
    return dict(ci95_low=float(lo), ci95_high=float(hi), family_low=float(adjusted[0]), family_high=float(adjusted[1]),
                valid_draws=int(valid.sum()), undefined_draws=int((~valid).sum()),
                undefined_draw_indices=json.dumps(np.flatnonzero(~valid).tolist()))


def summarize(predictions, seeds, *, n_bootstrap=10000, bootstrap_seed=42):
    """Use shared patient resamples across arms, seeds, and paired contrasts."""
    groups = {(int(seed), arm): group.sort_values("case_id").reset_index(drop=True)
              for (seed, arm), group in predictions.groupby(["seed", "arm"])}
    arms = ("observed16", "gan", "sdf")
    if set(groups) != {(seed, arm) for seed in seeds for arm in arms} or n_bootstrap < 100:
        raise ValueError("The complete paired prediction bank and at least 100 draws are required")
    first = groups[seeds[0], "observed16"]
    if first.case_id.duplicated().any() or first.groupby("canonical_patient_id").fold.nunique().gt(1).any():
        raise ValueError("Targets must be unique and patients cannot cross folds")
    for (seed, arm), group in groups.items():
        if not group[METADATA].equals(first[METADATA]):
            raise ValueError("The same held-out targets are required for every arm and seed")
        if arm != "gan" and not group.equals(groups[seeds[0], arm].assign(seed=seed)):
            raise ValueError("A fixed comparator differs across GAN seeds")
    patients, inverse = np.unique(first.canonical_patient_id.to_numpy(str), return_inverse=True)
    draws = np.random.default_rng(bootstrap_seed).integers(0, len(patients), (n_bootstrap, len(patients)))
    counts = np.stack([np.bincount(draw, minlength=len(patients)) for draw in draws])
    point_weights = np.ones((1, len(first)))
    all_counts = np.vstack([np.ones((1, len(patients)), dtype=np.int64), counts])
    y = first.true_grade.ge(2).to_numpy()
    positives = all_counts @ np.bincount(inverse[y], minlength=len(patients))
    values, tp = {}, {}
    absolute, mean, paired, confusion, folds = [], [], [], [], []
    scenario = "seeded_outer_test"
    for (seed, arm), group in groups.items():
        if arm != "gan" and seed != seeds[0]:
            values[seed, arm] = values[seeds[0], arm]
            tp[seed, arm] = tp[seeds[0], arm]
        else:
            parts = {m: [v] for m, v in _metric_arrays(group, point_weights).items()}
            for start in range(0, n_bootstrap, 64):
                weights = counts[start:start + 64, inverse].astype(float)
                for metric, score in _metric_arrays(group, weights).items():
                    parts[metric].append(score)
            values[seed, arm] = {m: np.concatenate(v) for m, v in parts.items()}
            tp[seed, arm] = all_counts @ np.bincount(
                inverse[y & group.pred_g2.eq(1).to_numpy()], minlength=len(patients))
        for metric, result in values[seed, arm].items():
            absolute.append(dict(scenario=scenario, seed=seed, arm=arm, metric=metric,
                                 point=result[0], n_cases=len(group), n_patients=len(patients), **_interval(result[1:])))
        for fold, part in group.groupby("fold"):
            for metric, value in _metric_arrays(part, np.ones((1, len(part)))).items():
                folds.append(dict(scenario=scenario, seed=seed, arm=arm, fold=fold, metric=metric,
                                  point=value[0], n_cases=len(part), n_patients=part.canonical_patient_id.nunique()))
        for task, truth, pred, size in (("four_class_genant", group.true_grade.to_numpy(int), group.pred_grade.to_numpy(int), 4),
                                        ("direct_g2plus", y.astype(int), group.pred_g2.to_numpy(int), 2)):
            cm = weighted_confusions(truth, pred, point_weights, size)[0].astype(int)
            for actual, predicted in np.ndindex(size, size):
                confusion.append(dict(scenario=scenario, seed=seed, arm=arm, task=task,
                                      true_label=actual, predicted_label=predicted, count=cm[actual, predicted]))
    mean_label = "mean_of_seed_estimators"
    for arm in arms:
        for metric in values[seeds[0], arm]:
            result = np.mean([values[seed, arm][metric] for seed in seeds], axis=0)
            mean.append(dict(scenario=scenario, seed=mean_label, arm=arm, metric=metric,
                             point=result[0], **_interval(result[1:])))
    family = len(CONTRASTS) * len(PRIMARY_ENDPOINTS) * (len(seeds) + 1)
    for left, right in CONTRASTS:
        for metric in values[seeds[0], left]:
            if metric == "sensitivity":
                count_diff = np.stack([tp[seed, left] - tp[seed, right] for seed in seeds])
                deltas = [_safe_divide(row, positives) for row in count_diff]
                average = _safe_divide(count_diff.sum(axis=0), len(seeds) * positives)
            else:
                deltas = [values[seed, left][metric] - values[seed, right][metric] for seed in seeds]
                average = np.mean(deltas, axis=0)
            size = family if metric in PRIMARY_ENDPOINTS else 0
            for seed, diff in zip([*seeds, mean_label], [*deltas, average]):
                paired.append(dict(scenario=scenario, seed=seed, left=left, right=right, metric=metric,
                                   difference=diff[0], family_size=size, **_interval(diff[1:], size)))
    tables = dict(absolute_metrics=absolute, seed_mean_metrics=mean, paired_contrasts=paired,
                  confusion_counts=confusion, per_fold_metrics=folds)
    bootstrap = dict(draws=n_bootstrap, seed=bootstrap_seed, patients=len(patients), case_count=len(first),
                     unit="canonical_patient_id", family_size=family, conditional_on_fitted_models=True,
                     draw_indices_sha256=hashlib.sha256(draws.astype("<i8", copy=False).tobytes()).hexdigest())
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}, bootstrap
