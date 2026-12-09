"""Measurement-matched grading and classifier sensitivities for the J-BHI revision."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from . import metrics
from .control_measurements import HEIGHTS, LEVEL, NEIGHBOR, OPERATOR_STEPS, PAIR_HEIGHTS, TEMPLATE, UNSCALED, fit_level_medians
from .data import ADDED, FOLDS, REAL, REGIONS, SEEDS, digest, fold_pair, read_json, write_json
from .reproduce import _predict, _prepared, read_jobs, validate_cohort

L, Q, RBF = "linear", "quadratic", "rbf"
MATCHED = ("matched19", "matched_gan22", "matched_shape22", "matched_template22", "matched_joint25")
RBF_GRID = tuple(itertools.product((0.5, 2., 8.), ("scale", 0.02)))
ENDPOINTS = ("qwk", "pooled_average_precision", "sensitivity")
INCREMENTS = tuple((arm, "matched19") for arm in MATCHED[1:]) + (
    ("matched_joint25", "matched_template22"), ("matched_joint25", "matched_gan22"),
    ("matched_joint25", "observed_joint22"),
)
MEASUREMENT = (
    ((L, "matched19"), (L, "observed16")), ((L, "level19"), (L, "matched19")),
    ((L, "observed_gan19"), (L, "matched19")), ((L, "observed_gan19"), (L, "level19")),
    ((L, "observed_shape19"), (L, "level19")),
    ((Q, "observed16"), (L, "observed16")), ((Q, "matched19"), (L, "matched19")),
    ((Q, "level19"), (Q, "matched19")), ((Q, "observed_gan19"), (Q, "matched19")),
    ((Q, "observed_gan19"), (Q, "level19")), ((Q, "observed_shape19"), (Q, "level19")),
    ((L, "observed_gan19"), (L, "gan_support19")), ((L, "observed_shape19"), (L, "shape_support19")),
)
CONTEXT = (
    ("neighbor", "observed16"), ("neighbor_gan", "neighbor"), ("neighbor_sdf", "neighbor"),
    ("observed_template19", "observed16"), ("observed_gan19", "observed_template19"),
    ("observed_shape19", "observed_template19"), ("neighbor_template", "neighbor"),
    ("neighbor_gan", "neighbor_template"), ("neighbor_sdf", "neighbor_template"),
)


def arm_spec():
    """Each entry gives the reference bank, exact feature order, and seed variation."""
    core = {arm: ("base", cols, False) for arm, cols in (
        ("observed16", REAL), ("matched19", REAL + HEIGHTS), ("level19", REAL + LEVEL),
    )}
    for label, base in (("observed", REAL), ("matched", REAL + HEIGHTS)):
        for suffix, kind, addition in (
            ("gan", "gan", ADDED), ("shape", "sdf", ADDED),
            ("template", "base", TEMPLATE), ("joint", "gan", TEMPLATE + ADDED),
        ):
            cols = base + addition
            core[f"{label}_{suffix}{len(cols)}"] = kind, cols, kind == "gan"
    extra = {
        "gan_support19": ("gan", REAL + PAIR_HEIGHTS, True),
        "shape_support19": ("sdf", REAL + PAIR_HEIGHTS, False),
        "neighbor": ("base", REAL + NEIGHBOR, False),
        "neighbor_gan": ("gan", REAL + NEIGHBOR + ADDED, True),
        "neighbor_sdf": ("sdf", REAL + NEIGHBOR + ADDED, False),
        "neighbor_template": ("base", REAL + NEIGHBOR + TEMPLATE, False),
        "template_off": ("base", REAL + HEIGHTS + UNSCALED, False),
    }
    for arm, *_ in OPERATOR_STEPS[:-1]:
        extra[arm] = ("base", REAL + [f"{arm}_{r}_mm" for r in REGIONS], False)
    return core, extra


def _reference_block(ranked, jobs, model, placement):
    parts = [jobs[f"{model}_exclude_{a}_{b}"].loc[cases] for (a, b), cases in placement.values()]
    return pd.concat([ranked, pd.concat(parts).loc[ranked.index]], axis=1)


def _rbf_predict(dev, test, columns):
    x, xt = dev[columns].to_numpy(), test[columns].to_numpy()
    y = dev.true_grade.to_numpy(int)
    folds = dev.patient_fold.to_numpy()
    splits = [(folds != group, folds == group) for group in sorted(set(folds))]
    output = test[["case_id", "patient_id", "canonical_patient_id", "true_grade"]].copy()
    selections = {}

    def pipeline(c, gamma):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVC(C=c, gamma=gamma, class_weight="balanced", cache_size=128))

    for binary in (False, True):
        response = y >= 2 if binary else y
        scores = []
        for c, gamma in RBF_GRID:
            values, weights = [], []
            for train, valid in splits:
                fit = pipeline(c, gamma).fit(x[train], response[train])
                if binary:
                    values.append(average_precision_score(response[valid], fit.decision_function(x[valid])))
                    weights.append(int(response[valid].sum()))
                else:
                    values.append(cohen_kappa_score(response[valid], fit.predict(x[valid]),
                                                   labels=range(4), weights="quadratic"))
                    weights.append(int(valid.sum()))
            scores.append(np.average(values, weights=weights))
        c, gamma = RBF_GRID[int(np.argmax(scores))]
        model = pipeline(c, gamma).fit(x, response)
        task = "G2+" if binary else "four_class"
        selections[task] = dict(C=c, gamma=gamma)
        if binary:
            margin = model.decision_function(xt)
            output["margin"], output["pred_g2"] = margin, (margin > 0).astype(int)
        else:
            output["pred_grade"] = model.predict(xt).astype(int)
    return output, selections


def _start_fit(tasks, frames):
    global _TASKS, _FRAMES
    _TASKS, _FRAMES = tasks, frames


def _fit(i):
    algorithm, arm, seed, fold, kind, columns = _TASKS[i]
    frame = _FRAMES[fold, kind, seed if kind == "gan" else SEEDS[0]]
    keep = frame.patient_fold.eq(fold)
    dev, test = frame.loc[~keep], frame.loc[keep]
    if (set(dev.canonical_patient_id) & set(test.canonical_patient_id)
            or dev[columns].isna().all().any() or np.isinf(frame[columns].to_numpy()).any()):
        raise ValueError(f"Invalid features or patient separation for {algorithm}/{arm}/{fold}")
    with threadpool_limits(limits=1):
        if algorithm == RBF:
            prediction, selection = _rbf_predict(dev, test, columns)
        else:
            prediction = _predict(dev, test, columns, quadratic=algorithm == Q)
            selection = None
    out = prediction.assign(classifier=algorithm, arm=arm, seed=seed, fold=fold)
    return out, dict(classifier=algorithm, arm=arm, seed=seed, fold=fold, selection=selection)


def fit_comparisons(observed, order, control, template, jobs, *, workers=4, rbf=True):
    """Fit the original and revised feature sets on the same outer patient groups."""
    validate_cohort(observed, order)
    if not control.index.is_unique or set(control.index) != set(observed.case_id) or not template.index.is_unique:
        raise ValueError("Control measurement inputs have duplicated or missing targets")
    medians = fit_level_medians(observed, control)
    frames = {}
    observed = observed.set_index("case_id", drop=False)
    for fold in FOLDS:
        ordered = observed.loc[order[str(fold)]]
        placement = {k: (fold_pair(fold, k), ordered.index[ordered.patient_fold.eq(k)]) for k in FOLDS}
        exclusions = [fold_pair(fold, group) for group in ordered.patient_fold]
        keys = pd.MultiIndex.from_tuples([(case, *pair) for case, pair in zip(ordered.index, exclusions)],
                                         names=template.index.names)
        losses = template.loc[keys, TEMPLATE + UNSCALED].set_axis(ordered.index)
        h = control.loc[ordered.index]
        donor = np.vstack([medians[(*pair, level)] for pair, level in zip(exclusions, ordered.vertebra_level)])
        level_h = pd.DataFrame((donor - h[HEIGHTS].to_numpy()) / (donor + 1e-6), index=h.index, columns=LEVEL)
        base = pd.concat([ordered, h, losses, level_h], axis=1)
        frames[fold, "base", SEEDS[0]] = base
        frames[fold, "sdf", SEEDS[0]] = _reference_block(base, jobs, "sdf", placement)
        for seed in SEEDS:
            frames[fold, "gan", seed] = _reference_block(base, jobs, f"seed_{seed}", placement)
    core, extra = arm_spec()
    arm_sets = {L: core | extra, Q: core}
    if rbf:
        arm_sets[RBF] = {name: core[name] for name in MATCHED}
    tasks = [(clf, arm, seed, fold, kind, cols) for clf, arms in arm_sets.items()
             for arm, (kind, cols, seeded) in arms.items()
             for seed in (SEEDS if seeded else SEEDS[:1]) for fold in FOLDS]
    prediction, selections = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_start_fit, initargs=(tasks, frames)) as pool:
        for i, (part, fit) in enumerate(pool.map(_fit, range(len(tasks))), 1):
            prediction.append(part)
            selections.append(fit)
            if i % 25 == 0 or i == len(tasks):
                print(f"Completed {i}/{len(tasks)} outer fold/arm fits (two outcomes each)", flush=True)
    return pd.concat(prediction, ignore_index=True), selections


def _metric_values(frame, counts, index):
    y, guess = frame.true_grade.to_numpy(int), frame.pred_grade.to_numpy(int)
    c = np.zeros((counts.shape[1], 16), dtype=int)
    np.add.at(c, (index, 4 * y + guess), 1)
    cm = (counts @ c).reshape(-1, 4, 4)
    a, p = cm.sum(axis=2), cm.sum(axis=1)
    cost = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2 / 9.
    qwk = 1 - metrics._safe_divide((cm * cost).sum(axis=(1, 2)),
                                  (a[:, :, None] * p[:, None, :] * cost).sum(axis=(1, 2)) / cm.sum(axis=(1, 2)))
    f1 = metrics.divide(2 * np.diagonal(cm, axis1=1, axis2=2), a + p).mean(axis=1)
    pos, called = y >= 2, frame.pred_g2.to_numpy(bool)
    score = frame.margin.to_numpy(float)

    def mass(mask):
        return counts @ np.bincount(index[mask], minlength=counts.shape[1])

    tp, tn, fp, fn = [mass(z) for z in (pos & called, ~pos & ~called, ~pos & called, pos & ~called)]
    ap = np.concatenate([metrics.weighted_ap(pos, score, c[:, index].astype(float))
                         for k in range(0, len(counts), 128) if (c := counts[k:k+128]).size])
    ap[tp+fn == 0] = np.nan
    weighted_within = 0.
    for fold in sorted(frame.fold.unique()):
        mask = frame.fold.eq(fold).to_numpy()
        n = int(pos[mask].sum())
        if n:
            weighted_within += n * average_precision_score(pos[mask], score[mask])
    return (dict(qwk=qwk, macro_f1=f1, pooled_average_precision=ap, sensitivity=metrics._safe_divide(tp, tp+fn),
                 specificity=metrics._safe_divide(tn, tn+fp), false_positives=fp, false_negatives=fn,
                 precision=metrics._safe_divide(tp, tp+fp)), weighted_within / pos.sum())


def analyze_comparisons(bank, draws=10000):
    """Use common patient resamples and keep the manuscript's families separate."""
    groups = {k: v.sort_values("case_id").reset_index(drop=True)
              for k, v in bank.groupby(["classifier", "arm", "seed"])}
    first = groups[L, "observed16", SEEDS[0]]
    if first.case_id.duplicated().any() or first.groupby("canonical_patient_id").fold.nunique().gt(1).any():
        raise ValueError("Held-out targets must be unique and patient folds indivisible")
    patients, index = np.unique(first.canonical_patient_id.to_numpy(str), return_inverse=True)
    samples = np.random.default_rng(42).integers(0, len(patients), (draws, len(patients)))
    counts = np.vstack([np.ones(len(patients), int),
                        np.stack([np.bincount(sample, minlength=len(patients)) for sample in samples])])
    points, values, within, confusion = {}, {}, {}, []
    for key, frame in groups.items():
        if (not frame[metrics.METADATA].equals(first[metrics.METADATA])
                or not frame.pred_g2.eq(frame.margin.gt(0)).all()):
            raise ValueError(f"Unpaired cases, grades, or binary threshold for {key}")
        values[key], within[key] = _metric_values(frame, counts, index)
        for task, truth, called, width in (("ordinal", frame.true_grade, frame.pred_grade, 4),
                                          ("direct_g2plus", frame.true_grade.ge(2), frame.pred_g2, 2)):
            cells = metrics.weighted_confusions(truth.to_numpy(int), called.to_numpy(int),
                                                np.ones((1, len(frame))), width)[0].astype(int)
            confusion.extend(dict(classifier=key[0], arm=key[1], seed=int(key[2]), task=task,
                                  truth=a, predicted=b, count=int(cells[a,b])) for a,b in np.ndindex(width,width))
    absolute = []
    for clf, arm in sorted({k[:2] for k in groups}):
        keys = [(clf, arm, seed) for seed in SEEDS if (clf, arm, seed) in groups]
        points[clf, arm] = {metric: np.mean([values[key][metric] for key in keys], axis=0)
                            for metric in values[keys[0]]}
        for metric, series in points[clf, arm].items():
            absolute.append(dict(classifier=clf, arm=arm, metric=metric, seeds=len(keys), point=series[0],
                                 **metrics._interval(series[1:])))
        absolute.append(dict(classifier=clf, arm=arm, metric="fold_positive_weighted_average_precision",
                             seeds=len(keys), point=np.mean([within[key] for key in keys])))
    core, _ = arm_spec()
    path = ["observed16", *[name for name, *_ in OPERATOR_STEPS]]
    paired_arms = [((c,left),(c,right)) for c in (L,Q) for left,right in INCREMENTS]
    contrasts = {
        "measurement": (MEASUREMENT, ENDPOINTS, False),
        "nested_reference_increment": (paired_arms, ENDPOINTS, False),
        "classifier_sensitivity": ([((Q,a),(L,a)) for a in core], ENDPOINTS, False),
        "increment_macro_f1_specificity": (paired_arms, ("macro_f1","specificity"), False),
        "context_and_template": ([((L,left),(L,right)) for left,right in CONTEXT], ENDPOINTS, True),
        "combined_template_gan": ([((L,"observed_joint22"),(L,right)) for right in ("observed_template19","observed_gan19")],
                                  ENDPOINTS, True),
        "observed_steps": ([((L, b),(L, a)) for a,b in zip(path[:-1], path[1:])], ENDPOINTS, False),
        "template_scaling": ([((L,"matched_template22"),(L,"template_off")),((L,"template_off"),(L,"matched19"))],
                             ENDPOINTS, False),
    }
    if (RBF,"matched19") in points:
        contrasts["rbf_reference_additions"] = ([((RBF,a),(RBF,"matched19")) for a in MATCHED[1:]], ENDPOINTS, False)
        contrasts["rbf_matched_vs_linear"] = ([((RBF,"matched19"),(L,"matched19"))], ENDPOINTS, False)
    rows = []
    for family, (pairs, endpoints, by_seed) in contrasts.items():
        n = len(pairs) * len(endpoints) * (len(SEEDS) + 1 if by_seed else 1)
        for left, right in pairs:
            for endpoint in endpoints:
                delta = points[left][endpoint] - points[right][endpoint]
                cuts = [("mean_of_seed_estimators", delta)]
                if by_seed:
                    for seed in SEEDS:
                        values_left = values.get((*left, seed), values[(*left, SEEDS[0])])
                        values_right = values.get((*right, seed), values[(*right, SEEDS[0])])
                        cuts.append((str(seed), values_left[endpoint] - values_right[endpoint]))
                for label, v in cuts:
                    rows.append(dict(family=family, family_size=n, seed=label, left_classifier=left[0], left_arm=left[1],
                                     right_classifier=right[0], right_arm=right[1], metric=endpoint,
                                     difference=v[0], **metrics._interval(v[1:], n)))
    return ({"comparison_metrics": pd.DataFrame(absolute), "comparison_contrasts": pd.DataFrame(rows),
             "comparison_confusions": pd.DataFrame(confusion)},
            dict(cases=len(first), patients=len(patients), draws=draws, seed=42,
                 unit="canonical_patient_id", conditional_on_classifier_fits=True,
                 draw_indices_sha256=hashlib.sha256(samples.astype("<i8", copy=False).tobytes()).hexdigest()))


def evaluate_comparisons(prepared, controls, jobs, manifest, output, workers, draws, include_predictions=False):
    prepared, controls, out = Path(prepared), Path(controls), Path(output)
    if workers < 1 or draws < 100 or out.exists():
        raise ValueError("Choose positive workers, at least 100 draws, and a new output directory")
    observed, order, info = _prepared(prepared)
    if read_json(controls / "completed.json") != dict(
        cohort_sha256=info["observed_sha256"], observed_sha256=digest(controls / "observed.csv"),
        template_sha256=digest(controls / "template.csv"),
    ):
        raise ValueError("Control measurement receipt does not match this cohort or its outputs")
    control = pd.read_csv(controls / "observed.csv", float_precision="round_trip").set_index("case_id")
    template = pd.read_csv(controls / "template.csv", float_precision="round_trip").set_index(
        ["case_id", "exclude_a", "exclude_b"])
    jobs = read_jobs(jobs, manifest, observed, info, require_pair_heights=True)
    prediction, selections = fit_comparisons(observed, order, control, template, jobs, workers=workers)
    with threadpool_limits(limits=1):
        tables, boot = analyze_comparisons(prediction, draws=draws)
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    write_json(out / "bootstrap.json", boot)
    write_json(out / "classifier_settings.json", selections)
    if include_predictions:
        fd = os.open(out / "held_out_predictions.csv", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            prediction.to_csv(stream, index=False)
