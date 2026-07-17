from __future__ import annotations

import argparse
import sys
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from biovertebra.paper1.config import load_config
from biovertebra.paper1.evaluation.protocols import _write_evaluation_outputs, compile_final_paper_outputs
from biovertebra.paper1.reporting.aggregate_folds import aggregate_fold_local


def pool_fold_local_predictions(
    run_dir: Path,
    fold_configs: list[Path],
    *,
    bootstrap_samples: int = 1000,
) -> Path:
    """Pool held-out predictions and compute manuscript-style patient bootstrap CIs."""
    output_dir = run_dir / "Paper1FoldLocalPooled" / "04_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(fold_configs[0])
    cfg.setdefault("evaluation", {})["bootstrap_samples"] = int(bootstrap_samples)

    for protocol in ("holdout_trainval_test", "direct_binary_ge2"):
        tables = []
        for fold_config in fold_configs:
            fold_name = fold_config.parent.name
            path = run_dir / "Paper1FoldLocalRuns" / fold_name / "04_evaluation" / f"predictions_{protocol}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing fold-local predictions: {path}")
            table = pd.read_csv(path)
            if "dataset_variant" in table.columns:
                table["dataset_variant"] = table["dataset_variant"].astype(str).str.replace(
                    r"_fold_\d+$", "", regex=True
                )
            tables.append(table)
        pooled = pd.concat(tables, ignore_index=True)
        if pooled.duplicated(["case_id", "feature_family", "classifier_name", "pseudo_set"]).any():
            raise ValueError(f"Duplicate held-out predictions detected for {protocol}")
        _write_evaluation_outputs(cfg, output_dir, pooled, protocol)

    compile_final_paper_outputs(cfg, output_dir)
    return output_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fold-local and out-of-fold evaluations for generated configs programmatically."
    )
    parser.add_argument(
        "--generated_root",
        required=True,
        help="Path to the GeneratedOutputs directory containing config folders.",
    )
    parser.add_argument(
        "--run_dir",
        default=None,
        help="Output directory for runs. Defaults to '{generated_root}/runs_YYYYMMDD_HHMMSS'.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Override number of parallel workers passed to evaluation.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force execution of stage all even if outputs exist.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume execution of stage all, skipping existing outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    gen_root = Path(args.generated_root).resolve()
    if not gen_root.exists():
        print(f"Error: Generated root directory '{gen_root}' does not exist.", file=sys.stderr)
        return 1

    fold_config_root = gen_root / "Paper1FoldLocalConfig"
    if not fold_config_root.exists():
        print(
            f"Error: Fold config directory '{fold_config_root}' not found. "
            "Please run fold generation first.",
            file=sys.stderr,
        )
        return 1

    # Define run output directory
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = gen_root / f"runs_{timestamp}"

    print(f"[*] Run outputs will be saved to: {run_dir}")

    # Discover fold configuration files
    fold_configs = sorted(fold_config_root.glob("**/paper1_fold_*.yaml"))
    if not fold_configs:
        print(f"Error: No paper1_fold_*.yaml files found under '{fold_config_root}'.", file=sys.stderr)
        return 1

    # CLI extra arguments
    cli_args = []
    if args.resume:
        cli_args.append("--resume")
    if args.force:
        cli_args.append("--force")
    if args.num_workers is not None:
        cli_args.extend(["--num-workers", str(args.num_workers)])

    # 1. Run Fold-Local Evaluations
    print(f"[*] Running fold-local evaluations ({len(fold_configs)} configs found)...")
    for cfg in fold_configs:
        fold_name = cfg.parent.name
        out_dir = run_dir / "Paper1FoldLocalRuns" / fold_name
        print(f"\n[+] Processing {fold_name} with config: {cfg}")

        # Run paper1 CLI
        cmd_cli = [
            sys.executable,
            "-m",
            "biovertebra.paper1.cli",
            "--config",
            str(cfg),
            "--stage",
            "all",
            "--output-root",
            str(out_dir),
        ] + cli_args
        print(f"Running: {' '.join(cmd_cli)}")
        subprocess.run(cmd_cli, check=True)

        # Run validate_outputs
        cmd_val = [
            sys.executable,
            "-m",
            "biovertebra.paper1.validate_outputs",
            "--output",
            str(out_dir),
            "--mode",
            "paper",
        ]
        print(f"Running: {' '.join(cmd_val)}")
        subprocess.run(cmd_val, check=True)

    pooled_dir = pool_fold_local_predictions(run_dir, fold_configs)
    print(f"[*] Pooled fold-local predictions and 1,000-resample patient bootstrap outputs: {pooled_dir}")

    # 2. Run Out-Of-Fold Evaluation
    oof_cfg = gen_root / "Paper1OutOfFoldConfig" / "paper1_out_of_fold.yaml"
    oof_out = run_dir / "Paper1OutOfFoldRuns"

    if not oof_cfg.exists():
        print(f"Warning: Out-of-fold configuration '{oof_cfg}' not found. Skipping out-of-fold stage.")
    else:
        print(f"\n[*] Running out-of-fold evaluation using config: {oof_cfg}")
        cmd_oof = [
            sys.executable,
            "-m",
            "biovertebra.paper1.cli",
            "--config",
            str(oof_cfg),
            "--stage",
            "all",
            "--output-root",
            str(oof_out),
        ] + cli_args
        print(f"Running: {' '.join(cmd_oof)}")
        subprocess.run(cmd_oof, check=True)

        cmd_val_oof = [
            sys.executable,
            "-m",
            "biovertebra.paper1.validate_outputs",
            "--output",
            str(oof_out),
            "--mode",
            "paper",
        ]
        print(f"Running: {' '.join(cmd_val_oof)}")
        subprocess.run(cmd_val_oof, check=True)

    # 3. Aggregate results
    print("\n[*] Aggregating fold-local and out-of-fold metrics across folds...")
    aggregate_fold_local(run_dir)
    print(f"\n[*] Done. Results successfully written to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
