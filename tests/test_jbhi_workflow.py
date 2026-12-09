import gzip
import hashlib
import io
import itertools
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
import pytest

from biovertebra.jbhi.data import ADDED, FOLDS, REAL, SEEDS, canonical, digest, fold_pair, read_json, regional_losses, write_json
from biovertebra.jbhi.metrics import summarize
from biovertebra.jbhi.reproduce import fit_primary
from biovertebra.jbhi.weights import install, model_names, read_demo_model, records, verify_model

ROOT = Path(__file__).resolve().parents[1]


def test_support_distinguishes_missing_from_equal_heights():
    observed = np.zeros((64, 64, 16), bool)
    observed[22:42, 10:55, 1:15] = True
    equal, details = regional_losses(observed, observed)
    assert list(equal.values()) == [0., 0., 0.]
    assert all(row["observed_columns"] > 0 for row in details.values())
    reference = np.zeros_like(observed)
    missing, details = regional_losses(observed, reference)
    assert all(np.isnan(value) for value in missing.values())
    assert all(v["relative_loss"] is None for v in details.values())

    shifted = np.zeros_like(observed)
    shifted[22:42, 44:64, 1:15] = True
    incomplete, details = regional_losses(observed, shifted)
    assert details["posterior"]["reference_columns"] > 0
    assert details["posterior"]["observed_columns"] == 0
    assert np.isnan(incomplete["original_post_rhlv"])


def test_reference_model_bank_and_demo_are_consistent(tmp_path):
    path = ROOT / "reproduction_reference/jbhi/models.json"
    manifest = read_json(path)
    models = records(path)
    assert len(tuple(model_names())) == len(models) == 40
    assert len(manifest["models"]) == len({m["sha256"] for m in manifest["models"]}) == 30
    assert not list(ROOT.glob("reproduction_reference/**/*.pth"))
    for name, entry in models.items():
        excluded = tuple(map(int, Path(name).stem.split("_")[-2:]))
        assert list(excluded) == entry["excluded_folds"]
        assert set(FOLDS) - set(excluded) == set(entry["fitting_folds"])
    demo = models[manifest["demo_checkpoint"]]
    assert demo["file"] == read_json(ROOT / "examples/verse/sample.json")["model"] + ".pth"
    read_demo_model(ROOT / "examples/verse/demo_generator.pth.gz", demo)
    invalid = tmp_path / "demo_generator.pth"
    invalid.touch()
    with pytest.raises(ValueError, match="checksum"):
        verify_model(invalid, demo)


def test_install_uses_demo_checkpoint_without_shipping_other_models(tmp_path):
    manifest = read_json(ROOT / "reproduction_reference/jbhi/models.json")
    demo = tmp_path / "bundled.pth.gz"
    archive = tmp_path / "models.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for entry in manifest["models"]:
            data = entry["file"].encode()
            entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            if entry["file"] == manifest["demo_checkpoint"]:
                demo.write_bytes(gzip.compress(data))
            else:
                member = tarfile.TarInfo(entry["file"])
                member.size = len(data)
                stream.addfile(member, io.BytesIO(data))
    manifest["archive"].update(bytes=archive.stat().st_size, sha256=digest(archive))
    manifest_path = tmp_path / "manifest.json"
    write_json(manifest_path, manifest)
    output = tmp_path / "models"
    install(archive, manifest_path, output, demo)
    assert {p.name for p in output.iterdir()} == {e["file"] for e in manifest["models"]}
    assert (output / manifest["demo_checkpoint"]).read_bytes() == gzip.decompress(demo.read_bytes())

    with tarfile.open(archive, "w:gz") as stream:
        member = tarfile.TarInfo("sdf_exclude_1_2.npz")
        stream.addfile(member)
    manifest["archive"].update(bytes=archive.stat().st_size, sha256=digest(archive))
    other = tmp_path / "unexpected.json"
    write_json(other, manifest)
    with pytest.raises(ValueError, match="Unexpected archive member"):
        install(archive, other, tmp_path / "invalid_models", demo)
    assert not (tmp_path / "invalid_models").exists()


def test_shape_fitter_uses_only_healthy_fitting_targets(tmp_path, monkeypatch):
    from biovertebra.jbhi import reproduce, shape

    observed = pd.DataFrame([
        dict(case_id=f"demo{fold}_{18 + grade}", patient_id=f"demo{fold}", canonical_patient_id=f"demo{fold}",
             patient_fold=fold, true_grade=grade, crop_sha256="checked")
        for fold, grade in itertools.product(FOLDS, range(4))
    ])
    order = {str(fold): observed.case_id.to_list() for fold in FOLDS}
    manifest = read_json(ROOT / "reproduction_reference/jbhi/models.json")
    model_name = "sdf_exclude_1_2.npz"
    shape_entry = next(entry for entry in manifest["statistical_shape"] if entry["file"] == model_name)
    shape_entry.update(bytes=3, sha256=hashlib.sha256(b"fit").hexdigest())
    manifest_path = tmp_path / "models.json"
    write_json(manifest_path, manifest)
    monkeypatch.setattr(reproduce, "_prepared", lambda _: (observed, order, {}))
    monkeypatch.setattr(reproduce, "case_file", lambda root, kind, case: case)
    monkeypatch.setattr(reproduce, "crop_digest", lambda *args: "checked")
    read_cases = []
    labels = np.zeros((16, 16, 4), np.int32)
    labels[4:7, 3:11, :] = 17
    labels[8:12, 3:11, :] = 18

    def load(ct, mask):
        assert ct == mask
        read_cases.append(mask)
        return None, labels, 18

    codec = shape.SdfCodec(16, 16, grid=4)
    monkeypatch.setattr(reproduce, "load_crop", load)
    monkeypatch.setattr(shape, "SdfCodec", lambda: codec)
    monkeypatch.setattr(shape, "fit_sdf_model", lambda *args, **kwargs: ({}, {}))
    monkeypatch.setattr(shape, "save_models", lambda model, path: path.write_bytes(b"fit"))
    reproduce.fit_shape(tmp_path, tmp_path, tmp_path / "fitted", manifest_path, model_name)
    assert read_cases == ["demo0_18", "demo3_18", "demo4_18"]
    assert (tmp_path / "fitted" / model_name).read_bytes() == b"fit"


def test_same_patient_cannot_cross_folds():
    assert canonical("subject_series1") == canonical("subject_series2") == "subject"
    for outer, patient in itertools.product(FOLDS, repeat=2):
        a, b = fold_pair(outer, patient)
        assert a < b and outer in (a, b) and patient in (a, b)
        if patient == outer:
            assert (outer + 1) % 5 in (a, b)


def test_native_registry_and_release_precedence(tmp_path):
    from biovertebra.jbhi.native import locate_pairs, read_registry

    reference = ROOT / "reproduction_reference"
    folds = read_json(reference / "folds/verse_all_predefined_folds.json")
    study = read_json(reference / "jbhi/study_inputs.json")
    registry = reference / "jbhi/native_series.tsv"
    assert digest(registry) == study["native_series_sha256"]
    rows = read_registry(registry, {target.rsplit("_", 1)[0] for target in folds})
    assert len(rows) == 309
    assert len({canonical(row["series"]) for row in rows}) == 307
    record = next(row for row in rows if row["series"] == "sub-verse007")
    old, new = tmp_path / "old", tmp_path / "new"

    def add_pair(root, split):
        subject = canonical(record["series"])
        ct = root / split / "rawdata" / subject / record["ct_filename"]
        mask = root / split / "derivatives" / subject / record["label_filename"]
        for path in (ct, mask):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return ct, mask

    first = add_pair(old, "training")
    other = add_pair(new, "training")
    assert locate_pairs([record], [old, new]) == {record["series"]: first}
    assert locate_pairs([record], [new, old]) == {record["series"]: other}
    first[1].unlink()
    assert locate_pairs([record], [old, new]) == {record["series"]: other}
    with pytest.raises(ValueError, match="Missing 1 recorded"):
        locate_pairs([record], [old])
    add_pair(new, "validation")
    with pytest.raises(ValueError, match="Multiple matching pairs"):
        locate_pairs([record], [new])


def test_end_to_end_primary_classifier_contract():
    rng = np.random.default_rng(43)
    observed = pd.DataFrame([
        dict(case_id=f"demo_{fold}_{grade}", patient_id=f"demo_{fold}_{grade}",
             canonical_patient_id=f"demo_{fold}_{grade}", patient_fold=fold, true_grade=grade,
             **dict(zip(REAL, grade + rng.normal(0., .3, size=len(REAL)))))
        for fold, grade in itertools.product(FOLDS, range(4))
    ])
    order = {str(fold): observed.case_id.tolist()[::-1] for fold in FOLDS}
    tables = {}
    for prefix in ("sdf", *(f"seed_{seed}" for seed in SEEDS)):
        for a, b in itertools.combinations(FOLDS, 2):
            rows = observed[observed.patient_fold.isin([a, b])]
            frame = pd.DataFrame(rows.true_grade.to_numpy()[:, None] +
                                 rng.normal(0., .2, size=(len(rows), len(ADDED))),
                                 columns=ADDED, index=rows.case_id)
            frame.iloc[0, 0] = np.nan
            tables[f"{prefix}_exclude_{a}_{b}"] = frame
    predictions = fit_primary(observed, order, tables)
    assert len(predictions) == len(observed) * len(SEEDS) * 3
    assert not predictions.duplicated(["seed", "arm", "case_id"]).any()
    assert predictions.pred_g2.eq(predictions.margin.gt(0)).all()
    summaries, resampling = summarize(predictions, SEEDS, n_bootstrap=100)
    assert resampling["family_size"] == 36
    assert (summaries["paired_contrasts"].family_size > 0).sum() == 36
    assert set(summaries["confusion_counts"].task) == {"four_class_genant", "direct_g2plus"}
    contaminated = observed.copy()
    contaminated.loc[4, "canonical_patient_id"] = contaminated.loc[0, "canonical_patient_id"]
    with pytest.raises(ValueError, match="patient-disjoint"):
        fit_primary(contaminated, order, tables)
