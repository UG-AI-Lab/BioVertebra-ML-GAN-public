"""Run the Paper 1 demonstration or reproduce the primary comparison."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("demo", "reconstruct"):
        p = sub.add_parser(mode, help="Run one case and write masks, measurements and a PNG")
        if mode == "demo":
            p.add_argument("--example", type=Path, default=Path("examples/verse"))
        else:
            p.add_argument("--ct", type=Path, required=True)
            p.add_argument("--labels", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--slice", type=int, help="Optional zero-based sagittal slice index")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("install-weights", help="Verify the archive and add the checkpoint bundled with the demo")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p.add_argument("--demo-checkpoint", type=Path, default=Path("examples/verse/demo_generator.pth.gz"))
    p = sub.add_parser("list-jobs", help="List the 30 GAN and 10 statistical-shape reference jobs")
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p = sub.add_parser("prepare-native", help="Verify the cohort and write the selected native CTs and labels")
    p.add_argument("--native-root", type=Path, action="append", required=True,
                   help="Unpacked subject-based VerSe release; repeat in order of preference")
    p.add_argument("--annotations", type=Path, required=True, help="Revised Genant annotation CSV")
    p.add_argument("--reference", type=Path, default=Path("reproduction_reference"))
    p.add_argument("--output", type=Path)
    p.add_argument("--check-only", action="store_true", help="Verify target and grade coverage without writing volumes")
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("prepare", help="Check the exact cohort and measure observed features")
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--grades", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("reproduction_reference"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("prepare-controls", help="Measure observed heights and matched template controls")
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("fit-shape", help="Recreate one study shape control from healthy fitting targets")
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p.add_argument("--model", required=True)
    p = sub.add_parser("run-job", help="Generate and measure held-out references for one fit")
    p.add_argument("--crops", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p = sub.add_parser("evaluate", help="Fit outer-fold classifiers and recompute the primary intervals")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--include-predictions", action="store_true", help="Also save local individual predictions")
    p = sub.add_parser("evaluate-comparisons", help="Run the manuscript's measurement-matched comparisons")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("reproduction_reference/jbhi/models.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--include-predictions", action="store_true", help="Also save local individual predictions")
    a = parser.parse_args(argv)
    if a.command == "demo":
        from .demo import run_demo
        run_demo(a.example, a.output, a.device, a.threads)
    elif a.command == "reconstruct":
        from .demo import reconstruct
        reconstruct(a.ct, a.labels, a.checkpoint, a.output, a.device, a.threads, a.slice)
    elif a.command == "install-weights":
        from .weights import install
        install(a.archive, a.manifest, a.output, a.demo_checkpoint)
    elif a.command == "list-jobs":
        from .weights import records
        print("\n".join(sorted(records(a.manifest))))
    elif a.command == "prepare-native":
        from .native import build
        build(a.native_root, a.annotations, a.reference, a.output, a.workers, check_only=a.check_only)
    elif a.command == "prepare":
        from .reproduce import prepare
        prepare(a.crops, a.grades, a.reference, a.output, a.workers)
    elif a.command == "prepare-controls":
        from .control_measurements import prepare_controls
        prepare_controls(a.crops, a.prepared, a.output, a.workers)
    elif a.command == "fit-shape":
        from .reproduce import fit_shape
        fit_shape(a.crops, a.prepared, a.weights, a.manifest, a.model)
    elif a.command == "run-job":
        from .reproduce import run_job
        run_job(a.crops, a.prepared, a.weights, a.manifest, a.jobs, a.model, a.device, a.threads)
    elif a.command == "evaluate":
        from .reproduce import evaluate
        evaluate(a.prepared, a.jobs, a.manifest, a.output, a.draws, a.include_predictions)
    elif a.command == "evaluate-comparisons":
        from .comparison import evaluate_comparisons
        evaluate_comparisons(a.prepared, a.controls, a.jobs, a.manifest, a.output, a.workers, a.draws,
                             a.include_predictions)


if __name__ == "__main__":
    main()
