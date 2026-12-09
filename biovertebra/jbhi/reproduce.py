"""Reproduce the primary comparison from prepared VerSe crops and frozen fits."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from . import metrics
from .data import (ADDED, FOLDS, REAL, SEEDS, canonical, case_file, crop_digest, digest, fold_pair,
                   json_digest, load_crop, observed_features, read_json, regional_losses, write_json)
from .weights import records, verify_model


def _prepare_target(task):
    crops, case, grade, fold = task
    ct, labels, level = load_crop(case_file(crops, "CT", case), case_file(crops, "label", case))
    series = case.rsplit("_", 1)[0]
    return dict(case_id=case, patient_id=series, canonical_patient_id=canonical(series),
                true_grade=grade, patient_fold=fold, crop_sha256=crop_digest(ct, labels),
                **observed_features(labels, level))


def prepare(crops, grades_file, reference, output, workers):
    """Require the recorded cohort, local annotations, and decoded model input arrays."""
    from biovertebra.core.records import load_grade_records, records_to_grade_map

    if workers < 1:
        raise ValueError("workers must be positive")
    reference, output = Path(reference), Path(output)
    folds = read_json(reference / "folds" / "verse_all_predefined_folds.json")
    fixture = read_json(reference / "jbhi" / "study_inputs.json")
    if json_digest(folds) != fixture["patient_folds_sha256"]:
        raise ValueError("Patient-fold membership differs from the release")
    source = load_grade_records(grades_file)
    if source.case_id.duplicated().any():
        raise ValueError("Annotations contain duplicate target identifiers")
    available = records_to_grade_map(source)
    if not folds.keys() <= available.keys():
        raise ValueError("The revised grades must cover every registered study target")
    grades = {case: available[case] for case in folds}
    if json_digest(grades) != fixture["grades_sha256"]:
        raise ValueError("Local fracture grades are not the revised reference annotations for this cohort")
    order = reference / "jbhi" / "feature_order.json"
    if digest(order) != fixture["feature_order_sha256"]:
        raise ValueError("Classifier order differs from the release")
    if output.exists():
        raise FileExistsError(output)
    tasks = [(Path(crops), case, grades[case], folds[case]) for case in sorted(folds)]
    if workers == 1:
        entries = list(map(_prepare_target, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(_prepare_target, tasks, chunksize=8))
    data = pd.DataFrame(entries)
    decoded_hash = json_digest(dict(zip(data.case_id, data.crop_sha256)))
    if decoded_hash != fixture["decoded_crops_sha256"]:
        raise ValueError("Decoded crops do not match the registered study bank; do not interpret this as a paper replay")
    validate_cohort(data, read_json(order))
    output.mkdir(parents=True, exist_ok=False)
    data.to_csv(output / "observed.csv", index=False)
    write_json(output / "feature_order.json", read_json(order))
    write_json(output / "cohort.json", dict(
        observed_sha256=digest(output / "observed.csv"), order_sha256=digest(output / "feature_order.json"),
        decoded_crops_sha256=decoded_hash, targets=len(data), patients=data.canonical_patient_id.nunique()))


def validate_cohort(observed, order):
    if (observed.case_id.duplicated().any() or set(observed.patient_fold) != set(FOLDS)
            or set(observed.true_grade) != {0, 1, 2, 3}
            or observed.groupby("canonical_patient_id").patient_fold.nunique().gt(1).any()):
        raise ValueError("Cohort must contain unique targets and patient-disjoint folds")
    if set(order) != set(map(str, FOLDS)):
        raise ValueError("Missing recorded fold orders")
    for ranking in order.values():
        if len(ranking) != len(observed) or set(ranking) != set(observed.case_id):
            raise ValueError("Recorded classifier order must enumerate each target once")


def _prepared(root):
    root = Path(root)
    info = read_json(root / "cohort.json")
    if (digest(root / "observed.csv") != info["observed_sha256"]
            or digest(root / "feature_order.json") != info["order_sha256"]):
        raise ValueError("Prepared cohort changed")
    # The observed baseline was imported from the five-fold measurement CSVs
    # with Pandas' default converter. Match that baseline before adding any
    # reference features; the reference bank is loaded with round-trip precision.
    return pd.read_csv(root / "observed.csv"), read_json(root / "feature_order.json"), info


def _job_paths(output, name):
    return Path(output) / name / "regional.csv", Path(output) / name / "completed.json"


def fit_shape(crops, prepared, weights, manifest, name):
    """Build one conditional shape control from the verified fitting partition."""
    from .shape import (FIXED, PATTERNS, SdfCodec, center_y, context_vectors, fit_sdf_model,
                        save_models, shift_rows, stratified_target_slices)

    available = records(manifest)
    if name not in available or available[name]["kind"] != "statistical_shape":
        raise ValueError("Expected a registered sdf_exclude_A_B.npz control")
    record = available[name]
    output = Path(weights) / name
    if output.exists():
        verify_model(output, record)
        print(f"{name}: verified existing fit")
        return

    observed, order, _ = _prepared(prepared)
    validate_cohort(observed, order)
    excluded = observed.patient_fold.isin(record["excluded_folds"])
    healthy = observed.loc[~excluded & observed.true_grade.eq(0)].sort_values("case_id")
    if healthy.empty or set(healthy.canonical_patient_id) & set(observed.loc[excluded, "canonical_patient_id"]):
        raise ValueError("Shape fitting requires healthy targets disjoint from excluded patients")

    print(f"{name}: preparing {len(healthy):,} healthy fitting targets", flush=True)
    codec = SdfCodec()
    upper, lower, target, metadata = [], [], [], []
    with threadpool_limits(limits=1):
        for row in healthy.itertuples(index=False):
            case = row.case_id
            ct, labels, level = load_crop(case_file(crops, "CT", case), case_file(crops, "label", case))
            if crop_digest(ct, labels) != row.crop_sha256:
                raise ValueError(f"Prepared crop changed: {case}")
            for z in stratified_target_slices(labels, level, FIXED["slices_per_target"]):
                lb2d = labels[:, :, z]
                up, lo, pattern = context_vectors(lb2d, level, codec)
                if pattern is None:
                    continue
                mask = lb2d == level
                centered = shift_rows(mask, codec.height // 2 - center_y(mask))
                upper.append(up)
                lower.append(lo)
                target.append(codec.encode(centered))
                metadata.append([level, int(z), labels.shape[2], *PATTERNS[pattern]])
        models, _ = fit_sdf_model(upper, lower, target, metadata, k_in=FIXED["k_in"], k_out=FIXED["k_out"],
                                  alpha=FIXED["ridge_alpha"], seed=FIXED["seed"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".shape-") as work:
        candidate = Path(work) / name
        save_models(models, candidate)
        try:
            verify_model(candidate, record)
        except ValueError as exc:
            raise ValueError(f"{name} differs from the study fit; check the documented numerical environment") from exc
        # An existing result must not be overwritten by a second invocation.
        os.link(candidate, output)
    print(f"{name}: verified fit on {len(healthy):,} targets ({len(metadata):,} slices)")


def run_job(crops, prepared, weights, manifest, jobs_root, name, device, cpu_threads):
    from .control_measurements import PAIR_HEIGHTS
    from .dtr import infer_target, load_generator
    from .shape import SdfCodec, load_models, restore_target

    # At most one reference model per process (one CUDA device, or CPU).
    # Each job has a separate immutable output directory.
    available = records(manifest)
    if name not in available:
        raise ValueError("Unknown reference model")
    model_file = verify_model(Path(weights) / name, available[name])
    suffix = model_file.stem
    pair = tuple(map(int, suffix.split("_")[-2:]))
    observed, _, cohort = _prepared(prepared)
    targets = observed[observed.patient_fold.isin(pair)]
    csv_path, done = _job_paths(jobs_root, suffix)
    identity = dict(model=available[name]["sha256"], observed=cohort["observed_sha256"], targets=len(targets))
    if done.exists():
        if read_json(done) != identity | {"regional_sha256": digest(csv_path)}:
            raise ValueError(f"Completed regional measurements changed: {suffix}")
        print(f"{suffix}: verified completed")
        return
    if cpu_threads < 1:
        raise ValueError("cpu-threads must be positive")
    is_shape = model_file.suffix == ".npz"
    with threadpool_limits(limits=cpu_threads):
        if is_shape:
            model, codec = load_models(model_file), SdfCodec()
        else:
            import torch

            if device.startswith("cuda") and not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable; use --device cpu or install a supported CUDA build")
            torch.set_num_threads(cpu_threads)
            torch.backends.cudnn.benchmark = False
            # Match CPU/CUDA convolution defaults in the recorded code. Other hardware
            # and library versions can change probabilities near the mask threshold.
            model = load_generator(model_file, device)
        rows = []
        for current, target in enumerate(targets.itertuples(index=False), start=1):
            case = target.case_id
            ct, labels, level = load_crop(case_file(crops, "CT", case), case_file(crops, "label", case))
            if crop_digest(ct, labels) != target.crop_sha256:
                raise ValueError(f"Prepared crop changed: {case}")
            if is_shape:
                prediction, _, _ = restore_target(labels, level, model, codec)
            else:
                prediction, _, _, _, _ = infer_target(model, ct, labels, level, device)
            loss, heights = regional_losses(labels == level, prediction)
            observed_on_support = {col: values["observed_mm"] if values["relative_loss"] is not None else np.nan
                                   for col, values in zip(PAIR_HEIGHTS, heights.values())}
            rows.append(dict(case_id=case, **loss, **observed_on_support))
            if current % 100 == 0 or current == len(targets):
                print(f"{suffix}: {current}/{len(targets)}", flush=True)
    root = csv_path.parent.parent
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{suffix}-") as work:
        staged = Path(work) / suffix
        staged.mkdir()
        table = staged / csv_path.name
        pd.DataFrame(rows).to_csv(table, index=False)
        write_json(staged / done.name, identity | {"regional_sha256": digest(table)})
        staged.rename(csv_path.parent)


def read_jobs(jobs, manifest, observed, info, *, require_pair_heights=False):
    from .control_measurements import PAIR_HEIGHTS

    tables = {}
    for name, model in records(manifest).items():
        key = Path(name).stem
        pair = tuple(map(int, key.split("_")[-2:]))
        targets = set(observed.loc[observed.patient_fold.isin(pair), "case_id"])
        path, done = _job_paths(jobs, key)
        expected = dict(model=model["sha256"], observed=info["observed_sha256"], targets=len(targets),
                        regional_sha256=digest(path))
        if read_json(done) != expected:
            raise ValueError(f"Invalid completion receipt for {key}")
        table = pd.read_csv(path, float_precision="round_trip").set_index("case_id")
        expected_columns = ADDED + PAIR_HEIGHTS
        if (not table.index.is_unique or set(table.index) != targets
                or list(table.columns) not in (ADDED, expected_columns)
                or np.isinf(table.to_numpy(float)).any()):
            raise ValueError(f"Invalid target coverage or measurements for {key}")
        if require_pair_heights and list(table.columns) != expected_columns:
            raise ValueError(f"Missing observed heights on reference-defined support for {key}; use a new jobs directory")
        if require_pair_heights and not np.array_equal(table[ADDED].isna().to_numpy(),
                                                        table[PAIR_HEIGHTS].isna().to_numpy()):
            raise ValueError(f"Observed-height and relative-loss support differ for {key}")
        tables[key] = table if require_pair_heights else table[ADDED]
    return tables


def _predict(development, test, columns, *, quadratic=False):
    """Fit each outcome separately, using development-only imputation and scaling."""
    if development[columns].isna().all().any():
        raise ValueError("A feature is unavailable for the entire development split")
    output = test[["case_id", "patient_id", "canonical_patient_id", "true_grade"]].copy()
    for binary in (False, True):
        y = development.true_grade.ge(2).astype(int) if binary else development.true_grade.astype(int)
        if set(y) != ({0, 1} if binary else {0, 1, 2, 3}):
            raise ValueError("A training split lacks required grades")
        steps = [SimpleImputer(strategy="median"), StandardScaler()]
        if quadratic:
            from sklearn.preprocessing import PolynomialFeatures
            steps.extend([PolynomialFeatures(degree=2, include_bias=False), StandardScaler()])
        model = make_pipeline(*steps, LinearSVC(C=1., class_weight="balanced", random_state=42, dual="auto",
                                                max_iter=100000 if quadratic else 10000))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(development[columns], y)
        decision = model.decision_function(test[columns])
        if not np.isfinite(decision).all():
            raise ValueError("Nonfinite decision scores")
        prediction = model.predict(test[columns]).astype(int)
        if binary:
            if not np.array_equal(prediction, (decision > 0).astype(int)):
                raise ValueError("Unexpected binary decision boundary")
            output["margin"], output["pred_g2"] = decision, prediction
        else:
            output["pred_grade"] = prediction
            exp = np.exp(decision - np.max(decision, axis=1, keepdims=True))
            scores = exp / exp.sum(axis=1, keepdims=True)
            for grade in range(4):
                output[f"score_grade_{grade}"] = scores[:, grade]
    return output


def fit_primary(observed, order, tables):
    validate_cohort(observed, order)
    base = observed.drop(columns="crop_sha256", errors="ignore").set_index("case_id", drop=False)
    results = []
    with threadpool_limits(limits=1):
        for outer in FOLDS:
            ranked = base.loc[order[str(outer)]].copy()
            test = ranked.patient_fold.eq(outer)
            groups = {
                patient_fold: (fold_pair(outer, patient_fold), ranked.index[ranked.patient_fold.eq(patient_fold)])
                for patient_fold in FOLDS
            }

            def features(prefix):
                parts = [tables[f"{prefix}_exclude_{a}_{b}"].loc[targets]
                         for (a, b), targets in groups.values()]
                return pd.concat([ranked, pd.concat(parts).reindex(ranked.index)], axis=1)

            fixed = {}
            for arm, frame, cols in (("observed16", ranked, REAL), ("sdf", features("sdf"), REAL + ADDED)):
                fixed[arm] = _predict(frame.loc[~test], frame.loc[test], cols)
            for seed in SEEDS:
                gan = features(f"seed_{seed}")
                current = fixed | {"gan": _predict(gan.loc[~test], gan.loc[test], REAL + ADDED)}
                for arm, result in current.items():
                    results.append(result.assign(fold=outer, seed=seed, scenario="seeded_outer_test", arm=arm))
    return pd.concat(results, ignore_index=True)


def evaluate(prepared, jobs, manifest, output, draws, include_predictions=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    observed, order, info = _prepared(prepared)
    tables = read_jobs(jobs, manifest, observed, info)
    predictions = fit_primary(observed, order, tables)
    with threadpool_limits(limits=1):
        summaries, bootstrap = metrics.summarize(predictions, SEEDS, n_bootstrap=draws)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in summaries.items():
        rows.to_csv(output / (name + ".csv"), index=False)
    if include_predictions:
        # Individual outcomes stay local by default.
        path = output / "held_out_predictions.csv"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            predictions.to_csv(stream, index=False)
    write_json(output / "bootstrap.json", bootstrap)
