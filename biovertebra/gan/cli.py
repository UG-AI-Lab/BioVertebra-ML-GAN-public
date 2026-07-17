from __future__ import annotations

import argparse
import logging
import sys
import yaml
import torch

from .model import VertebraGANModel
from .dataset import create_gan_dataloader
from .pipeline import train_gan_model, evaluate_gan_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="BioVertebra GAN CLI")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file specifying hyperparameters.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "evaluate"],
        default="train",
        help="Execution mode: train a new model or evaluate an existing checkpoint.",
    )
    parser.add_argument("--dataroot", type=str, default=None, help="Root path to the dataset.")
    parser.add_argument(
        "--grade_json",
        type=str,
        default=None,
        help="Frozen cleaned split JSON specifying train/val/test splits.",
    )
    parser.add_argument(
        "--fold_root",
        type=str,
        default=None,
        help="Root path to the cross-validation folds directory (contains fold_0, fold_1, etc.).",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated list of fold indices/names to process (e.g. 3,4 or all).",
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default="./checkpoints", help="Directory to save checkpoints."
    )
    parser.add_argument(
        "--model_name", type=str, default="vertebra_gan", help="Name prefix for model checkpoints."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to a specific model checkpoint to load (for evaluate or resuming train).",
    )
    parser.add_argument(
        "--input_pad_multiple",
        type=int,
        default=4,
        help="Internally pad inputs to a multiple of this value before inpainting forward pass.",
    )
    parser.add_argument(
        "--n_epochs", type=int, default=1200, help="Number of training epochs at base learning rate."
    )
    parser.add_argument(
        "--n_epochs_decay",
        type=int,
        default=1000,
        help="Number of epochs to linearly decay learning rate to 0.",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training.")
    parser.add_argument(
        "--eval_batch_size", type=int, default=5, help="Batch size for validation evaluation."
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of DataLoader workers."
    )
    parser.add_argument(
        "--eval_every", type=int, default=15, help="Epoch interval to run validation evaluation."
    )
    parser.add_argument(
        "--save_every", type=int, default=20, help="Epoch interval to save model checkpoints."
    )
    parser.add_argument(
        "--no_flip",
        action="store_true",
        help="Disable random horizontal flipping (the recorded paper runs did not set this flag).",
    )
    parser.add_argument(
        "--no_validate_shapes",
        action="store_true",
        help="Skip the dataset-wide startup shape audit, as in the recorded paper runs.",
    )
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default="0",
        help="Comma-separated GPU IDs to use (e.g. 0 or 0,1,2). Use empty string for CPU.",
    )
    parser.add_argument("--lr", type=float, default=0.0002, help="Initial learning rate for Adam.")
    parser.add_argument("--beta1", type=float, default=0.5, help="Beta1 parameter for Adam.")
    parser.add_argument(
        "--local_band_width",
        type=float,
        default=70.0,
        help="Centered local CT discriminator band width in pixels.",
    )
    parser.add_argument(
        "--ct_l1_region",
        type=str,
        default="fixed_band",
        choices=["fixed_band", "composed"],
        help="Region used for CT L1 loss.",
    )
    parser.add_argument("--lambda_L1", type=float, default=50.0, help="Weight for L1 loss.")
    parser.add_argument(
        "--lambda_h", type=float, default=1.0, help="Weight for height prediction loss."
    )
    parser.add_argument(
        "--height_source",
        type=str,
        default="head",
        choices=["head", "mask_bbox"],
        help="Source for composition height.",
    )
    parser.add_argument(
        "--mask_bbox_threshold",
        type=float,
        default=0.5,
        help="Threshold used when --height_source mask_bbox.",
    )
    parser.add_argument(
        "--edge_loss_source",
        type=str,
        default="legacy_binary",
        choices=["legacy_binary", "soft_probability"],
        help="Input used for edge loss.",
    )
    parser.add_argument(
        "--mask_gan_source",
        type=str,
        default="legacy_binary",
        choices=["legacy_binary", "soft_probability"],
        help="Fake mask used for generator-side mask adversarial loss.",
    )
    parser.add_argument(
        "--level_aware",
        action="store_true",
        help="Condition the generator and height head on target vertebra ID.",
    )
    parser.add_argument(
        "--level_embed_dim", type=int, default=16, help="Embedding dimension for --level_aware."
    )
    parser.add_argument(
        "--max_vertebra_id",
        type=int,
        default=64,
        help="Maximum vertebra ID index used by --level_aware embedding.",
    )
    parser.add_argument(
        "--vert_class",
        type=str,
        choices=["normal", "abnormal"],
        default="normal",
        help="Vertebra grade class to select from grade_json.",
    )
    parser.add_argument(
        "--ct_intensity_mode",
        type=str,
        default="uint8",
        help="CT preprocessing normalization mode.",
    )
    parser.add_argument(
        "--normal_min_grade",
        type=int,
        default=0,
        help="Min grade to consider a vertebra normal.",
    )
    parser.add_argument(
        "--normal_max_grade",
        type=int,
        default=0,
        help="Max grade to consider a vertebra normal.",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default="BtoA",
        help="Translation direction.",
    )
    parser.add_argument(
        "--ignore_cam",
        action="store_true",
        help="Disable CAM conditioning, as in the recorded paper training runs.",
    )
    parser.add_argument(
        "--segcam_mode",
        type=str,
        choices=["legacy_dummy", "all_vertebrae", "all_except_target", "height_gt"],
        default=None,
        help="Segcam mode to run HGAM attention ablation experiments.",
    )
    parser.add_argument(
        "--axis0_spacing_mm",
        type=float,
        default=1.0,
        help="Spacing in mm for axis 0 when measuring heights.",
    )
    parser.add_argument(
        "--segcam_height_threshold_mm",
        type=float,
        default=17.0,
        help="Height threshold in mm for segcam attention activation.",
    )
    parser.add_argument(
        "--ct_window_min",
        type=float,
        default=None,
        help="Min HU window value.",
    )
    parser.add_argument(
        "--ct_window_max",
        type=float,
        default=None,
        help="Max HU window value.",
    )
    return parser.parse_args(argv)


def load_config_overrides(args):
    """Overrides command-line args defaults with values from YAML config if provided."""
    if args.config is not None:
        logger.info(f"Loading configuration file: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)
            else:
                logger.warning(f"Configuration key '{k}' is not a recognized CLI option.")


def main(argv: list[str] | None = None):
    from pathlib import Path

    args = parse_args(argv)
    load_config_overrides(args)

    if not args.dataroot:
        logger.error("--dataroot is required.")
        sys.exit(1)

    runs = []
    if args.fold_root:
        fold_root_path = Path(args.fold_root).resolve()
        if not fold_root_path.exists():
            logger.error(f"fold_root path does not exist: {fold_root_path}")
            sys.exit(1)

        # Discover folds
        all_fold_dirs = sorted([d.name for d in fold_root_path.iterdir() if d.is_dir() and d.name.startswith("fold_")])
        if not all_fold_dirs:
            # Fallback: check if fold directories are digit-only or named differently
            all_fold_dirs = sorted([d.name for d in fold_root_path.iterdir() if d.is_dir()])

        selected_folds = []
        if args.folds:
            if args.folds.strip().lower() == "all":
                selected_folds = all_fold_dirs
            else:
                for f_part in args.folds.split(","):
                    f_part = f_part.strip()
                    if f_part.isdigit():
                        # check if directory exists as fold_X or X
                        if f"fold_{f_part}" in all_fold_dirs:
                            selected_folds.append(f"fold_{f_part}")
                        elif f_part in all_fold_dirs:
                            selected_folds.append(f_part)
                    else:
                        selected_folds.append(f_part)
        else:
            selected_folds = all_fold_dirs

        for fold_dir in selected_folds:
            if fold_dir not in all_fold_dirs:
                logger.warning(f"Fold '{fold_dir}' requested but not found in {fold_root_path}. Skipping.")
                continue
            grade_json = fold_root_path / fold_dir / "labels.json"
            if not grade_json.exists():
                logger.error(f"labels.json not found in {fold_root_path / fold_dir}. Skipping fold.")
                continue

            fold_checkpoint_dir = Path(args.checkpoint_dir) / f"{args.model_name}_{fold_dir}"
            runs.append({
                "grade_json": str(grade_json),
                "checkpoint_dir": str(fold_checkpoint_dir),
                "model_name": f"{args.model_name}_{fold_dir}",
                "checkpoint_path": args.checkpoint_path,
            })
    else:
        if not args.grade_json:
            logger.error("--grade_json or --fold_root is required.")
            sys.exit(1)
        runs.append({
            "grade_json": args.grade_json,
            "checkpoint_dir": args.checkpoint_dir,
            "model_name": args.model_name,
            "checkpoint_path": args.checkpoint_path,
        })

    # Parse GPU IDs
    gpu_ids = []
    if args.gpu_ids.strip():
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip().isdigit()]

    device = "cuda" if len(gpu_ids) > 0 and torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device} (GPUs: {gpu_ids})")

    for run in runs:
        logger.info(f"[*] Processing: model_name={run['model_name']} grade_json={run['grade_json']} checkpoint_dir={run['checkpoint_dir']}")

        # Instantiate model
        model = VertebraGANModel(
            input_nc=1,
            ndf=64,
            ngf=32,
            input_pad_multiple=args.input_pad_multiple,
            local_band_width=args.local_band_width,
            ct_l1_region=args.ct_l1_region,
            lambda_L1=args.lambda_L1,
            lambda_h=args.lambda_h,
            height_source=args.height_source,
            mask_bbox_threshold=args.mask_bbox_threshold,
            edge_loss_source=args.edge_loss_source,
            mask_gan_source=args.mask_gan_source,
            level_aware=args.level_aware,
            level_embed_dim=args.level_embed_dim,
            max_vertebra_id=args.max_vertebra_id,
            gan_mode="vanilla",
            lr=args.lr,
            beta1=args.beta1,
            direction=args.direction,
            ignore_cam=args.ignore_cam,
            gpu_ids=gpu_ids,
            is_train=(args.mode == "train"),
            device=device,
        )

        # Load checkpoint if provided
        ckpt_path = run["checkpoint_path"]
        if ckpt_path:
            logger.info(f"Loading checkpoint from {ckpt_path}")
            epoch = model.load_checkpoint(ckpt_path, load_optimizers=(args.mode == "train"))
            logger.info(f"Loaded checkpoint at epoch {epoch}")

        if args.mode == "train":
            logger.info("Setting up datasets and data loaders for training...")
            train_loader = create_gan_dataloader(
                dataroot=args.dataroot,
                grade_json=run["grade_json"],
                phase="train",
                vert_class=args.vert_class,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                normal_min_grade=args.normal_min_grade,
                normal_max_grade=args.normal_max_grade,
                ct_intensity_mode=args.ct_intensity_mode,
                no_flip=args.no_flip,
                validate_shapes=not args.no_validate_shapes,
                direction=args.direction,
                segcam_mode=args.segcam_mode,
                axis0_spacing_mm=args.axis0_spacing_mm,
                segcam_height_threshold_mm=args.segcam_height_threshold_mm,
                ct_window_min=args.ct_window_min,
                ct_window_max=args.ct_window_max,
            )

            val_loader = None
            if args.eval_every > 0:
                val_loader = create_gan_dataloader(
                    dataroot=args.dataroot,
                    grade_json=run["grade_json"],
                    phase="val",
                    vert_class=args.vert_class,
                    batch_size=args.eval_batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    normal_min_grade=args.normal_min_grade,
                    normal_max_grade=args.normal_max_grade,
                    ct_intensity_mode=args.ct_intensity_mode,
                    no_flip=args.no_flip,
                    validate_shapes=not args.no_validate_shapes,
                    direction=args.direction,
                    segcam_mode=args.segcam_mode,
                    axis0_spacing_mm=args.axis0_spacing_mm,
                    segcam_height_threshold_mm=args.segcam_height_threshold_mm,
                    ct_window_min=args.ct_window_min,
                    ct_window_max=args.ct_window_max,
                )

            logger.info(f"Starting training on {len(train_loader.dataset)} samples...")
            train_gan_model(
                model=model,
                train_dataloader=train_loader,
                val_dataloader=val_loader,
                n_epochs=args.n_epochs,
                n_epochs_decay=args.n_epochs_decay,
                eval_every=args.eval_every,
                save_every=args.save_every,
                checkpoint_dir=run["checkpoint_dir"],
                model_name=run["model_name"],
                device=device,
            )
            logger.info(f"[-] Training completed for: {run['model_name']}")

        elif args.mode == "evaluate":
            logger.info("Setting up datasets and data loaders for evaluation...")
            eval_loader = create_gan_dataloader(
                dataroot=args.dataroot,
                grade_json=run["grade_json"],
                phase="test",
                vert_class=args.vert_class,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                normal_min_grade=args.normal_min_grade,
                normal_max_grade=args.normal_max_grade,
                ct_intensity_mode=args.ct_intensity_mode,
                no_flip=args.no_flip,
                validate_shapes=not args.no_validate_shapes,
                direction=args.direction,
                segcam_mode=args.segcam_mode,
                axis0_spacing_mm=args.axis0_spacing_mm,
                segcam_height_threshold_mm=args.segcam_height_threshold_mm,
                ct_window_min=args.ct_window_min,
                ct_window_max=args.ct_window_max,
            )

            logger.info(f"Evaluating model on {len(eval_loader.dataset)} samples...")
            metrics = evaluate_gan_model(model, eval_loader, device)
            logger.info(f"Evaluation results for {run['model_name']}:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.6f}")


if __name__ == "__main__":
    main()
