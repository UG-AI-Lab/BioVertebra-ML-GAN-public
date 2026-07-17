from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from biovertebra.gan.networks.inpaint_networks import Generator as InpaintGenerator
from biovertebra.gan.networks.networks import NLayerDiscriminator, init_net, GANLoss
from biovertebra.gan.networks.edge_operator import Sobel
from biovertebra.gan.networks.pix2pix_model import (
    compose_from_real_and_fake,
    build_center_band_mask,
    bbox_height_from_mask,
    pad_for_patch_discriminator,
    diceCoeff,
)


class VertebraGANModel(nn.Module):
    """
    Refactored, clean, and reusable PyTorch module for Vertebra CT Inpainting.
    Decoupled from the legacy CycleGAN options parser for ease of reuse and testing.
    """

    def __init__(
        self,
        input_nc: int = 1,
        ndf: int = 64,
        ngf: int = 32,
        input_pad_multiple: int = 4,
        local_band_width: float = 70.0,
        ct_l1_region: str = "fixed_band",
        lambda_L1: float = 50.0,
        lambda_h: float = 1.0,
        height_source: str = "head",
        mask_bbox_threshold: float = 0.5,
        edge_loss_source: str = "legacy_binary",
        mask_gan_source: str = "legacy_binary",
        level_aware: bool = False,
        level_embed_dim: int = 16,
        max_vertebra_id: int = 64,
        gan_mode: str = "vanilla",
        lr: float = 0.0002,
        beta1: float = 0.5,
        direction: str = "BtoA",
        ignore_cam: bool = False,
        gpu_ids: list[int] = [],
        is_train: bool = True,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.input_nc = input_nc
        self.ndf = ndf
        self.ngf = ngf
        self.input_pad_multiple = input_pad_multiple
        self.local_band_width = local_band_width
        self.ct_l1_region = ct_l1_region
        self.lambda_L1 = lambda_L1
        self.lambda_h = lambda_h
        self.height_source = height_source
        self.mask_bbox_threshold = mask_bbox_threshold
        self.edge_loss_source = edge_loss_source
        self.mask_gan_source = mask_gan_source
        self.level_aware = level_aware
        self.level_embed_dim = level_embed_dim
        self.max_vertebra_id = max_vertebra_id
        self.gan_mode = gan_mode
        self.lr = lr
        self.beta1 = beta1
        if direction not in {"AtoB", "BtoA"}:
            raise ValueError(f"direction must be AtoB or BtoA, got {direction!r}")
        self.direction = direction
        self.ignore_cam = bool(ignore_cam)
        self.gpu_ids = gpu_ids
        self.is_train = is_train
        self.device = torch.device(device)

        # 1. Generator Network
        netG_params = {
            "input_dim": 1,
            "ngf": self.ngf,
            "input_pad_multiple": self.input_pad_multiple,
            "level_aware": self.level_aware,
            "level_embed_dim": self.level_embed_dim,
            "max_vertebra_id": self.max_vertebra_id,
        }
        use_cuda = len(self.gpu_ids) > 0 and torch.cuda.is_available()
        self.netG = InpaintGenerator(netG_params, use_cuda).to(self.device)

        # 2. Edge Extractor
        self.sobel_edge = Sobel(requires_grad=False).to(self.device)
        self.edge_loss = F.mse_loss

        # 3. Discriminator Networks (only needed for training)
        if self.is_train:
            # Conditional GANs need to classify real/fake CT and masks.
            # define_D dynamically sets up NLayerDiscriminator and applies initialization.
            self.netD_1 = init_net(
                NLayerDiscriminator(self.input_nc, self.ndf, n_layers=3),
                init_type="normal",
                init_gain=0.02,
                gpu_ids=self.gpu_ids,
            ).to(self.device)

            self.netD_2 = init_net(
                NLayerDiscriminator(self.input_nc, self.ndf, n_layers=3),
                init_type="normal",
                init_gain=0.02,
                gpu_ids=self.gpu_ids,
            ).to(self.device)

            self.netD_3 = init_net(
                NLayerDiscriminator(self.input_nc, self.ndf, n_layers=3),
                init_type="normal",
                init_gain=0.02,
                gpu_ids=self.gpu_ids,
            ).to(self.device)

            # 4. Losses & Optimizers
            self.criterionGAN = GANLoss(self.gan_mode).to(self.device)
            self.criterionL1 = nn.L1Loss()

            self.optimizer_G = torch.optim.Adam(
                self.netG.parameters(), lr=self.lr, betas=(self.beta1, 0.999)
            )
            self.optimizer_D_1 = torch.optim.Adam(
                self.netD_1.parameters(), lr=self.lr, betas=(self.beta1, 0.999)
            )
            self.optimizer_D_2 = torch.optim.Adam(
                self.netD_2.parameters(), lr=self.lr, betas=(self.beta1, 0.999)
            )
            self.optimizer_D_3 = torch.optim.Adam(
                self.netD_3.parameters(), lr=self.lr, betas=(self.beta1, 0.999)
            )
        else:
            self.netD_1 = None
            self.netD_2 = None
            self.netD_3 = None

    def forward(
        self,
        real_A: torch.Tensor,
        mask: torch.Tensor,
        CAM: torch.Tensor,
        slice_ratio: torch.Tensor,
        vertebra_id: torch.Tensor | None,
        height: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        maxheight: torch.Tensor,
        real_B: torch.Tensor | None = None,
        real_B_mask: torch.Tensor | None = None,
        normal_vert: torch.Tensor | None = None,
        ignore_cam: bool | None = None,
        compute_generator_gan: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Runs the forward pass for generator inpainting.
        Returns a dictionary of output tensors and optionally computes losses if targets are provided.
        """
        # Prepare inputs
        ignore_cam = self.ignore_cam if ignore_cam is None else bool(ignore_cam)
        CAM_temp = torch.zeros_like(mask) if ignore_cam else (1 - CAM)

        # Run Generator
        (
            coarse_seg_sigmoid,
            fake_B_mask_sigmoid,
            x_stage1,
            fake_B_raw,
            offset_flow,
            pred1_h,
            pred2_h,
        ) = self.netG(real_A, mask, CAM_temp, slice_ratio, vertebra_id)

        # Transpose/scale height predictions
        pred1_h = pred1_h.T * maxheight
        pred2_h = pred2_h.T * maxheight

        # Binarize outputs
        fake_B_mask_raw = (fake_B_mask_sigmoid > 0.5).to(fake_B_mask_sigmoid.dtype)
        coarse_seg_binary = (coarse_seg_sigmoid > 0.5).to(coarse_seg_sigmoid.dtype)

        # Determine height used for composition
        if self.height_source == "mask_bbox":
            pred1_h_use = bbox_height_from_mask(coarse_seg_sigmoid, height, self.mask_bbox_threshold)
            pred2_h_use = bbox_height_from_mask(fake_B_mask_sigmoid, height, self.mask_bbox_threshold)
        else:
            pred1_h_use = pred1_h
            pred2_h_use = pred2_h

        # Compose output CT images
        composition_background = real_B if real_B is not None else real_A
        fake_B = compose_from_real_and_fake(
            fake_B_raw, composition_background, pred2_h_use, height, x1, x2
        )
        fake_B_coarse = compose_from_real_and_fake(
            x_stage1, composition_background, pred1_h_use, height, x1, x2
        )

        # Create centered local bands
        mask_center = build_center_band_mask(mask, band_width=self.local_band_width)
        fake_B_local = mask * fake_B * mask_center

        outputs = {
            "coarse_seg_sigmoid": coarse_seg_sigmoid,
            "fake_B_mask_sigmoid": fake_B_mask_sigmoid,
            "fake_B_mask_raw": fake_B_mask_raw,
            "coarse_seg_binary": coarse_seg_binary,
            "x_stage1": x_stage1,
            "fake_B_raw": fake_B_raw,
            "offset_flow": offset_flow,
            "pred1_h": pred1_h,
            "pred2_h": pred2_h,
            "fake_B": fake_B,
            "fake_B_coarse": fake_B_coarse,
            "fake_B_local": fake_B_local,
        }

        # Calculate losses if real target signals are provided (typically during training/val)
        if real_B is not None and real_B_mask is not None:
            losses = {}
            real_B_local = mask * real_B * mask_center
            outputs["real_B_local"] = real_B_local

            # Extract edges
            real_edges = self.sobel_edge(real_B_mask)
            edge_source = (
                fake_B_mask_sigmoid
                if self.edge_loss_source == "soft_probability"
                else fake_B_mask_raw
            )
            fake_edges = self.sobel_edge(edge_source)

            # --- D losses (can be calculated here for validation auditing) ---
            if self.is_train:
                # D1 (CT)
                pred_fake_ct = self.netD_1(pad_for_patch_discriminator(fake_B.detach()))
                pred_real_ct = self.netD_1(pad_for_patch_discriminator(real_B))
                losses["D_fake_1"] = self.criterionGAN(pred_fake_ct, False)
                losses["D_real_1"] = self.criterionGAN(pred_real_ct, True)
                losses["D_1"] = (losses["D_fake_1"] + losses["D_real_1"]) * 0.5

                # D2 (Mask)
                fake_mask_for_gan = (
                    fake_B_mask_sigmoid
                    if self.mask_gan_source == "soft_probability"
                    else fake_B_mask_raw
                )
                pred_fake_mask = self.netD_2(pad_for_patch_discriminator(fake_mask_for_gan.detach()))
                pred_real_mask = self.netD_2(pad_for_patch_discriminator(real_B_mask))
                losses["D_fake_2"] = self.criterionGAN(pred_fake_mask, False)
                losses["D_real_2"] = self.criterionGAN(pred_real_mask, True)
                losses["D_2"] = (losses["D_fake_2"] + losses["D_real_2"]) * 0.5

                # D3 (Local Band CT)
                pred_fake_ct_local = self.netD_3(pad_for_patch_discriminator(fake_B_local.detach()))
                pred_real_ct_local = self.netD_3(pad_for_patch_discriminator(real_B_local))
                losses["D_fake_3"] = self.criterionGAN(pred_fake_ct_local, False)
                losses["D_real_3"] = self.criterionGAN(pred_real_ct_local, True)
                losses["D_3"] = (losses["D_fake_3"] + losses["D_real_3"]) * 0.5

                if compute_generator_gan:
                    # Generator adversarial objective. During optimization this is
                    # evaluated after the discriminator updates, as in the recorded code.
                    g_fake_ct = self.netD_1(pad_for_patch_discriminator(fake_B))
                    g_fake_mask = self.netD_2(pad_for_patch_discriminator(fake_mask_for_gan))
                    g_fake_ct_local = self.netD_3(pad_for_patch_discriminator(fake_B_local))
                    losses["G_GAN"] = (
                        self.criterionGAN(g_fake_ct, True)
                        + self.criterionGAN(g_fake_mask, True)
                        + self.criterionGAN(g_fake_ct_local, True)
                    ) / 6.0

            # L1 reconstruction
            if self.ct_l1_region == "fixed_band":
                l1_mask = (mask > 0.5).to(dtype=real_B.dtype)
                mask_non_zero_count = l1_mask.sum().clamp_min(1.0)
                fine_l1 = torch.sum(torch.abs(fake_B_raw - real_B) * l1_mask) / mask_non_zero_count
                coarse_l1 = torch.sum(torch.abs(x_stage1 - real_B) * l1_mask) / mask_non_zero_count
                losses["G_maskL1"] = (fine_l1 + coarse_l1) * self.lambda_L1
            else:
                mask_non_zero_count = torch.count_nonzero(mask).clamp_min(1)
                total_pixels = mask.shape[-2] * mask.shape[-1]
                losses["G_maskL1"] = (
                    (self.criterionL1(fake_B, real_B) + self.criterionL1(fake_B_coarse, real_B))
                    * 0.5
                    * self.lambda_L1
                    * (total_pixels / mask_non_zero_count)
                    * 2.0
                )

            # Dice loss
            coarse_target = normal_vert if normal_vert is not None else real_B_mask
            losses["coarse_Dice"] = (
                1 - diceCoeff(coarse_seg_sigmoid, coarse_target, activation="none")
            ) * 10.0
            losses["G_Dice"] = (
                1 - diceCoeff(fake_B_mask_sigmoid, real_B_mask, activation="none")
            ) * 15.0

            # Edges loss
            losses["edge"] = self.edge_loss(fake_edges, real_edges, reduction="mean") * 800.0

            # Height loss
            safe_height = torch.clamp(height.to(dtype=pred1_h.dtype), min=1.0)
            losses["h"] = torch.mean(
                (torch.abs(pred1_h - height) / safe_height) * 40.0
                + (torch.abs(pred2_h - height) / safe_height) * 40.0
            )

            if self.is_train and compute_generator_gan:
                losses["G"] = (
                    losses["G_GAN"]
                    + losses["G_maskL1"]
                    + losses["G_Dice"]
                    + losses["edge"]
                    + losses["coarse_Dice"]
                    + losses["h"] * self.lambda_h
                )

            outputs["losses"] = losses

        return outputs

    def optimize_parameters(self, batch: dict) -> dict[str, float]:
        """
        Performs one optimization step for discriminators and generator.
        Returns loss values as floats.
        """
        if not self.is_train:
            raise RuntimeError("optimize_parameters can only be called when is_train=True")

        # Match the recorded pix2pix BtoA semantics: B is the masked context
        # supplied to G, while A is the complete healthy reconstruction target.
        target_key, input_key = ("B", "A") if self.direction == "AtoB" else ("A", "B")
        real_A = batch[input_key].to(self.device, non_blocking=True)
        real_B_mask = batch["A_mask"].to(self.device, non_blocking=True)
        real_B = batch[target_key].to(self.device, non_blocking=True)
        normal_vert = batch["normal_vert"].to(self.device, non_blocking=True)
        CAM = batch["CAM"].to(self.device, non_blocking=True)
        height = batch["height"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True)
        slice_ratio = batch["slice_ratio"].to(self.device, non_blocking=True)
        x1 = batch["x1"].to(self.device, non_blocking=True)
        x2 = batch["x2"].to(self.device, non_blocking=True)
        maxheight = batch["h2"].to(self.device, non_blocking=True)
        vertebra_id = (
            batch["vertebra_id"].to(self.device, non_blocking=True)
            if "vertebra_id" in batch and self.level_aware
            else None
        )

        # 1. Forward Pass & compute loss terms
        outputs = self.forward(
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
            normal_vert=normal_vert,
            compute_generator_gan=False,
        )
        losses = outputs["losses"]

        # Update the three discriminators first, matching the recorded model.
        self.optimizer_D_1.zero_grad()
        losses["D_1"].backward(retain_graph=True)
        self.optimizer_D_1.step()
        self.optimizer_D_2.zero_grad()
        losses["D_2"].backward(retain_graph=True)
        self.optimizer_D_2.step()
        self.optimizer_D_3.zero_grad()
        losses["D_3"].backward()
        self.optimizer_D_3.step()

        # Evaluate the saved generator outputs against the updated, frozen Ds.
        # The recorded implementation calls G once per batch, updates D1/D2/D3,
        # and then backpropagates G through those same generated tensors.
        for discriminator in (self.netD_1, self.netD_2, self.netD_3):
            discriminator.requires_grad_(False)
        fake_mask_for_gan = (
            outputs["fake_B_mask_sigmoid"]
            if self.mask_gan_source == "soft_probability"
            else outputs["fake_B_mask_raw"]
        )
        generator_losses = losses
        generator_losses["G_GAN"] = (
            self.criterionGAN(
                self.netD_1(pad_for_patch_discriminator(outputs["fake_B"])), True
            )
            + self.criterionGAN(
                self.netD_2(pad_for_patch_discriminator(fake_mask_for_gan)), True
            )
            + self.criterionGAN(
                self.netD_3(pad_for_patch_discriminator(outputs["fake_B_local"])), True
            )
        ) / 6.0
        generator_losses["G"] = (
            generator_losses["G_GAN"]
            + generator_losses["G_maskL1"]
            + generator_losses["G_Dice"]
            + generator_losses["edge"]
            + generator_losses["coarse_Dice"]
            + generator_losses["h"] * self.lambda_h
        )
        self.optimizer_G.zero_grad()
        generator_losses["G"].backward()
        self.optimizer_G.step()
        for discriminator in (self.netD_1, self.netD_2, self.netD_3):
            discriminator.requires_grad_(True)

        logged = dict(generator_losses)
        for key in ("D_fake_1", "D_real_1", "D_1", "D_fake_2", "D_real_2", "D_2", "D_fake_3", "D_real_3", "D_3"):
            logged[key] = losses[key]
        return {k: float(v.detach().item()) for k, v in logged.items()}

    def save_checkpoint(self, path: str, epoch: int) -> None:
        """Saves weights and states to checkpoint path."""
        state = {
            "epoch": epoch,
            "netG": self.netG.state_dict(),
        }
        if self.is_train:
            state["netD_1"] = self.netD_1.state_dict()
            state["netD_2"] = self.netD_2.state_dict()
            state["netD_3"] = self.netD_3.state_dict()
            state["opt_G"] = self.optimizer_G.state_dict()
            state["opt_D_1"] = self.optimizer_D_1.state_dict()
            state["opt_D_2"] = self.optimizer_D_2.state_dict()
            state["opt_D_3"] = self.optimizer_D_3.state_dict()

        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)

    def load_checkpoint(self, path: str, load_optimizers: bool = False) -> int:
        """Loads state from checkpoint. Returns the loaded epoch."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        try:
            state = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(path, map_location=self.device)
        generator_state = state.get("netG") if isinstance(state, dict) and "netG" in state else state
        self.netG.load_state_dict(generator_state, strict=True)

        if self.is_train:
            if "netD_1" in state and self.netD_1 is not None:
                self.netD_1.load_state_dict(state["netD_1"])
            if "netD_2" in state and self.netD_2 is not None:
                self.netD_2.load_state_dict(state["netD_2"])
            if "netD_3" in state and self.netD_3 is not None:
                self.netD_3.load_state_dict(state["netD_3"])
            if load_optimizers:
                if "opt_G" in state:
                    self.optimizer_G.load_state_dict(state["opt_G"])
                if "opt_D_1" in state:
                    self.optimizer_D_1.load_state_dict(state["opt_D_1"])
                if "opt_D_2" in state:
                    self.optimizer_D_2.load_state_dict(state["opt_D_2"])
                if "opt_D_3" in state:
                    self.optimizer_D_3.load_state_dict(state["opt_D_3"])

        return state.get("epoch", 0) if isinstance(state, dict) else 0
