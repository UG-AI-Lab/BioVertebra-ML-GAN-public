"""Verify the frozen GAN checkpoints and identify the study's shape fits."""
from __future__ import annotations

import gzip
import hashlib
import itertools
from pathlib import Path
import shutil
import tarfile
import tempfile

from .data import FOLDS, SEEDS, digest, read_json


def model_names():
    for a, b in itertools.combinations(FOLDS, 2):
        yield f"sdf_exclude_{a}_{b}.npz"
        for seed in SEEDS:
            yield f"seed_{seed}_exclude_{a}_{b}.pth"


def records(manifest):
    data = read_json(manifest)
    models, controls = data["models"], data["statistical_shape"]
    names = set(model_names())
    if (len(models) != 30 or {r["file"] for r in models} != {n for n in names if n.endswith(".pth")}
            or len(controls) != 10 or {r["file"] for r in controls} != {n for n in names if n.endswith(".npz")}):
        raise ValueError("Expected exactly 30 distributed GAN checkpoints and 10 shape-control checksums")
    files = {r["file"]: r for r in models + controls}
    for name, record in files.items():
        pair = tuple(map(int, Path(name).stem.split("_")[-2:]))
        kind = "gan" if name.endswith(".pth") else "statistical_shape"
        if (record["kind"] != kind or record["excluded_folds"] != list(pair)
                or record["fitting_folds"] != sorted(set(FOLDS) - set(pair))):
            raise ValueError(f"Invalid fitting/test partition for {name}")
    if data["demo_checkpoint"] not in {r["file"] for r in models}:
        raise ValueError("The demo checkpoint must be one of the 30 released GANs")
    return files


def verify_model(path, record):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Model file is missing or differs from its release checksum: {path.name}")
    return path


def read_demo_model(path, record):
    """Read and verify the underlying GAN weights, not their gzip wrapper."""
    path = Path(path)
    try:
        with gzip.open(path, "rb") as stream:
            weights = stream.read(record["bytes"] + 1)
    except (OSError, EOFError) as exc:
        raise ValueError(f"Cannot read bundled GAN checkpoint: {path.name}") from exc
    if len(weights) != record["bytes"] or hashlib.sha256(weights).hexdigest() != record["sha256"]:
        raise ValueError(f"Bundled GAN checkpoint differs from the release checksum: {path.name}")
    return weights


def install(archive, manifest, output, demo_file=Path("examples/verse/demo_generator.pth.gz")):
    """Verify 29 archive members and add the verified checkout's demo checkpoint."""
    data = read_json(manifest)
    files = records(manifest)
    name = data["demo_checkpoint"]
    demo_weights = read_demo_model(demo_file, files[name])
    archive_files = {r["file"]: r for r in data["models"] if r["file"] != name}
    if Path(archive).stat().st_size != data["archive"]["bytes"] or digest(archive) != data["archive"]["sha256"]:
        raise ValueError("Archive SHA-256 differs from the release manifest")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "weights"
        staging.mkdir()
        found = set()
        with tarfile.open(archive, "r|gz") as bundle:
            for item in bundle:
                if (not item.isfile() or item.name not in archive_files or item.name in found
                        or item.size != archive_files[item.name]["bytes"]):
                    raise ValueError(f"Unexpected archive member: {item.name}")
                with bundle.extractfile(item) as source, (staging / item.name).open("xb") as target:
                    shutil.copyfileobj(source, target)
                verify_model(staging / item.name, archive_files[item.name])
                found.add(item.name)
        if found != set(archive_files):
            raise ValueError("GAN checkpoint archive is incomplete")
        (staging / name).write_bytes(demo_weights)
        verify_model(staging / name, files[name])
        staging.rename(output)
