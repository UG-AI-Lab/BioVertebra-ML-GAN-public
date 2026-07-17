from __future__ import annotations

import csv
import logging
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from .model import VertebraGANModel

logger = logging.getLogger(__name__)


def dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def _safe_float(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _safe_ssim(masked_gt: np.ndarray, masked_pred: np.ndarray) -> float:
    data_range = max(
        float(masked_pred.max() - masked_pred.min()),
        float(masked_gt.max() - masked_gt.min()),
        1e-6,
    )
    channel_kwarg = {} if masked_gt.ndim == 2 else {"channel_axis": -1}
    try:
        return float(ssim(masked_gt, masked_pred, data_range=data_range, **channel_kwarg))
    except TypeError:
        if masked_gt.ndim == 2:
            raise
        return float(ssim(masked_gt, masked_pred, data_range=data_range, multichannel=True))


def _safe_psnr(masked_gt: np.ndarray, masked_pred: np.ndarray) -> float:
    combined_min = min(float(masked_pred.min()), float(masked_gt.min()))
    combined_max = max(float(masked_pred.max()), float(masked_gt.max()))
    data_range = max(combined_max - combined_min, 1e-6)
    return float(psnr(masked_gt, masked_pred, data_range=data_range))


def evaluate_gan_model(
    model: VertebraGANModel,
    dataloader: DataLoader,
    device: str | torch.device = "cpu",
    save_dir: str | Path | None = None,
    epoch: int | None = None,
) -> dict[str, float]:
    """
    Evaluates the model on the provided validation dataloader.
    Computes SSIM, PSNR, coarse Dice, fine IoU, and height difference.
    """
    model.eval()
    device = torch.device(device)

    ssim_scores = []
    psnr_scores = []
    coarse_dice_scores = []
    fine_iou_scores = []
    diff_h_pct_scores = []

    saved_visuals = False

    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue

            target_key, input_key = ("B", "A") if model.direction == "AtoB" else ("A", "B")
            real_A = batch[input_key].to(device, non_blocking=True)
            real_B = batch[target_key].to(device, non_blocking=True)
            real_B_mask = batch["A_mask"].to(device, non_blocking=True)
            CAM = batch["CAM"].to(device, non_blocking=True)
            height = batch["height"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            slice_ratio = batch["slice_ratio"].to(device, non_blocking=True)
            x1 = batch["x1"].to(device, non_blocking=True)
            x2 = batch["x2"].to(device, non_blocking=True)
            maxheight = batch["h2"].to(device, non_blocking=True)
            vertebra_id = (
                batch["vertebra_id"].to(device, non_blocking=True)
                if "vertebra_id" in batch and model.level_aware
                else None
            )

            outputs = model.forward(
                real_A=real_A,
                mask=mask,
                CAM=CAM,
                slice_ratio=slice_ratio,
                vertebra_id=vertebra_id,
                height=height,
                x1=x1,
                x2=x2,
                maxheight=maxheight,
                real_B=real_B,
                real_B_mask=real_B_mask,
                normal_vert=batch["normal_vert"].to(device, non_blocking=True),
            )

            fake_B = outputs["fake_B"]
            coarse_seg_sigmoid = outputs["coarse_seg_sigmoid"]
            fake_B_mask_sigmoid = outputs["fake_B_mask_sigmoid"]
            pred2_h = outputs["pred2_h"]

            # Save visual validation progress images if requested (first batch only)
            if save_dir is not None and epoch is not None and not saved_visuals:
                try:
                    import torchvision.utils as vutils
                    os.makedirs(save_dir, exist_ok=True)
                    num_samples = min(real_A.size(0), 8)

                    viz_inputs = real_A[:num_samples]
                    viz_fake_B = fake_B[:num_samples]
                    viz_real_B = real_B[:num_samples]
                    viz_coarse_binary = (coarse_seg_sigmoid[:num_samples] > 0.5).float()
                    viz_normal_vert = batch["normal_vert"][:num_samples].to(device)
                    viz_fine_binary = (fake_B_mask_sigmoid[:num_samples] > 0.5).float()
                    viz_real_B_mask = real_B_mask[:num_samples]
                    viz_CAM = CAM[:num_samples]

                    viz_list = [
                        viz_inputs,
                        viz_fake_B,
                        viz_real_B,
                        viz_coarse_binary,
                        viz_normal_vert,
                        viz_fine_binary,
                        viz_real_B_mask,
                        viz_CAM,
                    ]
                    viz_list_4d = []
                    for t in viz_list:
                        if t.ndim == 3:
                            t = t.unsqueeze(1)
                        elif t.ndim == 4 and t.size(1) != 1:
                            t = t.mean(dim=1, keepdim=True)
                        viz_list_4d.append(t.float())

                    stacked = torch.stack(viz_list_4d, dim=1)  # [num_samples, 8, 1, H, W]
                    flat_grid = stacked.view(-1, 1, real_A.size(2), real_A.size(3))
                    img_path = os.path.join(save_dir, f"epoch_{epoch:04d}_val.png")
                    vutils.save_image(flat_grid, img_path, nrow=8, normalize=True)
                    logger.info(f"Saved validation progress image to {img_path}")
                    saved_visuals = True
                except Exception as e:
                    logger.warning(f"Failed to save visual validation progress: {e}")

            # Compute slice metrics
            for i in range(real_A.size(0)):
                gt_np = real_B[i].cpu().numpy()
                mask_np = mask[i].cpu().numpy()
                fake_np = fake_B[i].cpu().numpy()

                masked_gt = (gt_np * mask_np).squeeze()
                masked_pred = (fake_np * mask_np).squeeze()

                try:
                    s_score = _safe_ssim(masked_gt, masked_pred)
                    p_score = _safe_psnr(masked_gt, masked_pred)
                    ssim_scores.append(s_score)
                    psnr_scores.append(p_score)
                except Exception as e:
                    logger.warning(f"Error computing SSIM/PSNR for slice: {e}")

                # Dice & IoU
                coarse_binary = (coarse_seg_sigmoid[i] > 0.5).float()
                fine_binary = (fake_B_mask_sigmoid[i] > 0.5).float()

                # Legacy comparison: coarse Dice compares coarse segmentation to the normal vertebra mask
                # and fine IoU compares fine segmentation to real_B_mask
                c_dice = float(dice_score(coarse_binary, batch["normal_vert"][i].to(device)).item())
                f_iou = float(iou_score(fine_binary, real_B_mask[i]).item())

                coarse_dice_scores.append(c_dice)
                fine_iou_scores.append(f_iou)

                # Height diff pct
                gt_h = _safe_float(height[i])
                pred_h = _safe_float(pred2_h[0][i])
                safe_h = max(gt_h, 1e-6)
                diff_h_pct_scores.append((abs(pred_h - gt_h) / safe_h) * 100.0)

    if not ssim_scores:
        return {
            "ssim": 0.0,
            "psnr": 0.0,
            "coarse_dice": 0.0,
            "fine_iou": 0.0,
            "diff_h_pct": 0.0,
        }

    return {
        "ssim": float(np.mean(ssim_scores)),
        "psnr": float(np.mean(psnr_scores)),
        "coarse_dice": float(np.mean(coarse_dice_scores)),
        "fine_iou": float(np.mean(fine_iou_scores)),
        "diff_h_pct": float(np.mean(diff_h_pct_scores)),
    }


def train_gan_model(
    model: VertebraGANModel,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader | None = None,
    n_epochs: int = 1200,
    n_epochs_decay: int = 1000,
    eval_every: int = 15,
    save_every: int = 20,
    checkpoint_dir: str = "./checkpoints",
    model_name: str = "vertebra_gan",
    device: str | torch.device = "cuda",
) -> list[dict[str, float]]:
    """
    Trains a VertebraGANModel. Decays learning rate linearly to 0 after n_epochs.
    """
    device = torch.device(device)
    model.to(device)
    model.is_train = True
    if device.type == "cuda":
        # BaseModel enabled this for the recorded runs because preprocessing was "none".
        torch.backends.cudnn.benchmark = True

    # Setup linear LR scheduler matching networks.get_scheduler linear rule
    def lambda_rule(epoch):
        # Match the recorded CycleGAN scheduler with epoch_count=1 exactly.
        return 1.0 - max(0, epoch + 1 - n_epochs) / float(n_epochs_decay + 1)

    schedulers = [
        LambdaLR(model.optimizer_G, lr_lambda=lambda_rule),
        LambdaLR(model.optimizer_D_1, lr_lambda=lambda_rule),
        LambdaLR(model.optimizer_D_2, lr_lambda=lambda_rule),
        LambdaLR(model.optimizer_D_3, lr_lambda=lambda_rule),
    ]

    history: list[dict[str, float]] = []
    os.makedirs(checkpoint_dir, exist_ok=True)
    history_csv = os.path.join(checkpoint_dir, "train_history.csv")

    total_epochs = n_epochs + n_epochs_decay

    for epoch in range(1, total_epochs + 1):
        epoch_start_time = time.time()
        model.train()

        epoch_losses: dict[str, list[float]] = {}

        for batch in train_dataloader:
            if batch is None:
                continue

            # Optimize step
            step_losses = model.optimize_parameters(batch)
            for k, v in step_losses.items():
                epoch_losses.setdefault(k, []).append(v)

        # Update learning rates
        for scheduler in schedulers:
            scheduler.step()

        # Compile epoch results
        epoch_summary = {
            "epoch": epoch,
            "time": time.time() - epoch_start_time,
            "lr": float(model.optimizer_G.param_groups[0]["lr"]),
        }
        for k, v in epoch_losses.items():
            epoch_summary[f"loss_{k}"] = float(np.mean(v))

        # Run Validation
        if val_dataloader is not None and (epoch % eval_every == 0 or epoch == total_epochs):
            eval_imgs_dir = os.path.join(checkpoint_dir, "eval_imgs")
            val_metrics = evaluate_gan_model(
                model=model,
                dataloader=val_dataloader,
                device=device,
                save_dir=eval_imgs_dir,
                epoch=epoch,
            )
            for k, v in val_metrics.items():
                epoch_summary[f"val_{k}"] = v
            logger.info(
                f"Epoch {epoch}/{total_epochs} - SSIM: {val_metrics['ssim']:.4f} | "
                f"PSNR: {val_metrics['psnr']:.2f} | Dice: {val_metrics['coarse_dice']:.4f}"
            )
        else:
            logger.info(f"Epoch {epoch}/{total_epochs} complete.")

        history.append(epoch_summary)

        # Write to history CSV
        write_header = not os.path.exists(history_csv)
        with open(history_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=epoch_summary.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(epoch_summary)

        # Save checkpoint
        if epoch % save_every == 0 or epoch == total_epochs:
            ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_epoch_{epoch}.pth")
            model.save_checkpoint(ckpt_path, epoch)
            # Raw generator state dict consumed by sagittal_eval and the
            # fold-generation workflow; updated only at checkpoint epochs.
            torch.save(model.netG.state_dict(), os.path.join(checkpoint_dir, "latest_net_G.pth"))
            logger.info(f"Saved checkpoint: {ckpt_path}")

    return history
