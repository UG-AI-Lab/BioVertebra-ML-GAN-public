from __future__ import annotations

import argparse

from .config import load_config
from .run import run_stage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the BioVertebra Paper 1 pipeline.")
    parser.add_argument("--config", required=True, help="Path to a paper1 YAML config.")
    parser.add_argument("--profile", default="default", help="Run profile used in output paths.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["audit", "train", "infer", "features", "evaluate", "report", "validate-results", "all", "train-infer-evaluate"],
    )
    parser.add_argument("--protocol", default=None, help="Evaluation protocol override.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stage outputs.")
    parser.add_argument("--force", action="store_true", help="Run stages even if status is completed.")
    parser.add_argument("--allow-skip", action="store_true", help="Write diagnostics instead of failing for missing stage inputs.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override number of parallel workers / jobs.")
    parser.add_argument("--feature-family", default=None, help="Evaluate or extract one feature family only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, profile=args.profile)
    if args.output_root:
        cfg["output_root"] = args.output_root
        cfg.setdefault("project", {})["output_root"] = args.output_root
    if args.num_workers is not None:
        cfg.setdefault("runtime", {})["num_workers"] = args.num_workers
        cfg.setdefault("inference", {})["max_parallel_jobs"] = args.num_workers
        cfg.setdefault("training", {})["max_parallel_jobs"] = args.num_workers
    run_stage(
        cfg,
        stage=args.stage,
        protocol=args.protocol,
        resume=args.resume,
        force=args.force,
        allow_skip=args.allow_skip,
        feature_family=args.feature_family,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
