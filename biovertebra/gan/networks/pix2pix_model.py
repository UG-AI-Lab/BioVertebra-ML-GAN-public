import torch
from .base_model import BaseModel
from . import networks
import torch.nn as nn
from .UnetG_CT_mask import define_G
from .inpaint_networks import Generator
from .edge_operator import edge_loss, Sobel
import torch.nn.functional as F
import random
import math


def compose_from_real_and_fake(fake_src, real, pred_h, height, x1, x2):
    """Compose the final inpainted image using predicted center content and real context."""
    B, C, H, W = real.shape
    device = real.device

    ph = torch.ceil(pred_h.reshape(-1)).to(dtype=torch.long, device=device)
    hgt = height.reshape(-1).to(dtype=torch.long, device=device)
    x1 = x1.reshape(-1).to(dtype=torch.long, device=device)
    x2 = x2.reshape(-1).to(dtype=torch.long, device=device)

    height_eff = torch.maximum(ph, hgt)
    height_diff = height_eff - hgt
    half = torch.div(height_diff, 2, rounding_mode="floor")

    x_upper = (x1 - half).clamp(0, H)
    x_bottom = (x_upper + height_eff).clamp(0, H)

    y = torch.arange(H, device=device, dtype=torch.long).view(1, H).expand(B, H)
    upper = y < x_upper.view(B, 1)
    mid = (y >= x_upper.view(B, 1)) & (y < x_bottom.view(B, 1))
    lower = y >= x_bottom.view(B, 1)

    src_up = half.view(B, 1) + y
    valid_up = upper & (src_up >= 0) & (src_up < H)

    src_lo = x2.view(B, 1) + (y - x_bottom.view(B, 1))
    valid_lo = lower & (src_lo >= 0) & (src_lo < H)

    zero_idx = torch.zeros_like(y)
    src_real = torch.where(valid_up, src_up, torch.where(valid_lo, src_lo, zero_idx))
    src_real = src_real.clamp(0, H - 1)

    idx4 = src_real[:, None, :, None].expand(B, C, H, W)
    real_fill = real.gather(dim=2, index=idx4)

    valid_real = (valid_up | valid_lo)[:, None, :, None].to(dtype=real_fill.dtype)
    real_fill = real_fill * valid_real

    mid4 = mid[:, None, :, None]
    return torch.where(mid4, fake_src, real_fill)


def build_center_band_mask(mask_like, band_width=None, band_ratio=None):
    """Build a centered width band used by the local CT discriminator.

    Preferred behavior uses a pixel width cap so narrow sagittal crops keep
    the full image width instead of shrinking the local band too aggressively.
    `band_ratio` is kept only as a backward-compatible fallback.
    """
    _, _, _, width = mask_like.shape
    if band_width is not None:
        band_width = int(round(float(band_width)))
    elif band_ratio is not None:
        band_width = int(round(width * float(band_ratio)))
    else:
        band_width = 70

    band_width = max(1, min(width, band_width))

    center = width // 2
    start = max(0, center - band_width // 2)
    end = min(width, start + band_width)
    start = max(0, end - band_width)

    mask_center = torch.zeros_like(mask_like)
    mask_center[:, :, :, start:end] = 1
    return mask_center


def bbox_height_from_mask(mask_prob, fallback_height, threshold=0.5):
    """Estimate SI bbox height from a predicted segmentation mask.

    This is for the ablation where composition height comes from the predicted
    segmentation mask instead of the scalar pred_h head.

    If the predicted mask is empty, fall back to observed height. The returned
    height is never smaller than observed height, matching the old compose rule.
    """
    B, _, H, _ = mask_prob.shape
    device = mask_prob.device

    row_has_mask = (mask_prob > float(threshold)).any(dim=(1, 3))
    has_any = row_has_mask.any(dim=1)

    y = torch.arange(H, device=device, dtype=torch.long).view(1, H).expand(B, H)
    top = torch.where(row_has_mask, y, torch.full_like(y, H)).min(dim=1).values
    bottom = torch.where(row_has_mask, y, torch.full_like(y, -1)).max(dim=1).values

    bbox_h = (bottom - top + 1).to(dtype=fallback_height.dtype)
    fallback = fallback_height.reshape(-1).to(dtype=bbox_h.dtype, device=device)
    bbox_h = torch.where(has_any, bbox_h, fallback)
    bbox_h = torch.maximum(bbox_h, fallback)
    return bbox_h.view_as(fallback_height)


def pad_for_patch_discriminator(x, min_size=32):
    """Pad very narrow native slices enough for the default PatchGAN stack."""
    pad_h = max(0, int(min_size) - int(x.shape[-2]))
    pad_w = max(0, int(min_size) - int(x.shape[-1]))
    if pad_h or pad_w:
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x


def diceCoeff(pred, gt, eps=1e-5, activation='sigmoid'):
    r"""Computational formula:
        dice = (2 * tp) / (2 * tp + fp + fn)
    """

    if activation is None or activation == "none":
        activation_fn = lambda x: x
    elif activation == "sigmoid":
        activation_fn = nn.Sigmoid()
    elif activation == "softmax2d":
        activation_fn = nn.Softmax2d()
    else:
        raise NotImplementedError("Activation implemented for sigmoid and softmax2d")

    pred = activation_fn(pred)

    N = gt.shape[0]
    pred_flat = pred.reshape(N, -1)
    gt_flat = gt.reshape(N, -1)

    tp = torch.sum(gt_flat * pred_flat, dim=1)
    fp = torch.sum(pred_flat, dim=1)
    fn = torch.sum(gt_flat, dim=1)
    loss = (2 * tp + eps) / (fp + fn + eps)
    return loss.sum() / N

class Pix2PixModel(BaseModel):
    """ This class implements the pix2pix model, for learning a mapping from input images to output images given paired data.

    The model training requires '--dataset_mode aligned' dataset.
    By default, it uses a '--netG unet256' U-Net generator,
    a '--netD basic' discriminator (PatchGAN),
    and a '--gan_mode' vanilla GAN loss (the cross-entropy objective used in the orignal GAN paper).

    pix2pix paper: https://arxiv.org/pdf/1611.07004.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For pix2pix, we do not use image buffer
        The training objective is: GAN Loss + lambda_L1 * ||G(A)-B||_1
        By default, we use vanilla GAN loss, UNet with batchnorm, and aligned datasets.
        """
        # changing the default values to match the pix2pix paper (https://phillipi.github.io/pix2pix/)
        parser.set_defaults(norm='batch', netG='unet_256', dataset_mode='aligned')
        parser.add_argument(
            '--input_pad_multiple',
            type=int,
            default=4,
            help='Internally pad inputs to a multiple of this value before inpainting forward pass.',
        )
        parser.add_argument(
            '--local_band_width',
            type=float,
            default=70.0,
            help=(
                'Centered local CT discriminator band width in pixels. '
                'The effective band is min(image_width, local_band_width).'
            ),
        )
        parser.add_argument(
            '--local_band_ratio',
            type=float,
            default=None,
            help='Deprecated fallback for relative local CT discriminator band width.',
        )
        parser.add_argument(
            '--ct_l1_region',
            type=str,
            default='fixed_band',
            choices=['fixed_band', 'composed'],
            help=(
                'Region used for CT L1 loss. fixed_band compares fake_B_raw/x_stage1 '
                'to real_B only inside the fixed inpainting mask; composed keeps legacy behavior.'
            ),
        )
        parser.add_argument('--lambda_h', type=float, default=1.0, help='weight for height prediction loss')
        parser.add_argument(
            '--height_source',
            type=str,
            default='head',
            choices=['head', 'mask_bbox'],
            help=(
                'Source for composition height. head uses pred1_h/pred2_h. '
                'mask_bbox uses bbox height from predicted segmentation masks; useful '
                'for testing lambda_h=0 without leaving composition height uncontrolled.'
            ),
        )
        parser.add_argument(
            '--mask_bbox_threshold',
            type=float,
            default=0.5,
            help='Threshold used when --height_source mask_bbox.',
        )
        parser.add_argument(
            '--edge_loss_source',
            type=str,
            default='legacy_binary',
            choices=['legacy_binary', 'soft_probability'],
            help=(
                'Input used for edge loss. legacy_binary preserves historical '
                'thresholded-mask behavior; soft_probability keeps gradients '
                'through the fine segmentation probability.'
            ),
        )
        parser.add_argument(
            '--mask_gan_source',
            type=str,
            default='legacy_binary',
            choices=['legacy_binary', 'soft_probability'],
            help=(
                'Fake mask used for the generator-side mask adversarial loss. '
                'legacy_binary preserves historical behavior; soft_probability '
                'lets the mask discriminator term backpropagate to the mask head.'
            ),
        )
        parser.add_argument(
            '--level_aware',
            action='store_true',
            help='Condition the generator and height head on the target vertebra ID.',
        )
        parser.add_argument(
            '--level_embed_dim',
            type=int,
            default=16,
            help='Embedding dimension for --level_aware.',
        )
        parser.add_argument(
            '--max_vertebra_id',
            type=int,
            default=64,
            help='Maximum vertebra ID index used by --level_aware embedding.',
        )
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='vanilla')
            parser.add_argument('--lambda_L1', type=float, default=50.0, help='weight for L1 loss')

        return parser

    def __init__(self, opt):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_GAN', 'G_maskL1', 'G_Dice', 'coarse_Dice', 'edge', \
                           'D_real_1', 'D_fake_1', 'D_real_2', 'D_fake_2', 'D_real_3', 'D_fake_3', 'h']
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        self.visual_names = ['real_A', 'fake_B', 'fake_B_mask_raw', 'normal_vert', 'coarse_seg_binary', \
                             'fake_B_coarse', 'real_B', 'mask', 'fake_B_raw', 'real_B_mask', 'CAM', 'real_edges',
                             'fake_B_local']
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>
        if self.isTrain:
            self.model_names = ['G', 'D_1', 'D_2', 'D_3']
        else:  # during test time, only load G
            self.model_names = ['G']
        # define networks (both generator and discriminator)

        # using inpainting network
        netG_params = {
            "input_dim": 1,
            "ngf": opt.ngf,
            "input_pad_multiple": opt.input_pad_multiple,
            "level_aware": bool(getattr(opt, "level_aware", False)),
            "level_embed_dim": int(getattr(opt, "level_embed_dim", 16)),
            "max_vertebra_id": int(getattr(opt, "max_vertebra_id", 64)),
        }
        self.netG = Generator(netG_params, bool(self.gpu_ids and torch.cuda.is_available())).to(self.device)

        # Edge extractor used for the edge loss.
        self.sobel_edge = Sobel(requires_grad=False).to(self.device)
        self.edge_loss = F.mse_loss

        if self.isTrain:  # define a discriminator; conditional GANs need to take both input and output images; Therefore, #channels for D is input_nc + output_nc
            self.netD_1 = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_2 = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_3 = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

        if self.isTrain:
            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            # Note: If the discriminator dominates, consider tuning learning rates.
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D_1 = torch.optim.Adam(self.netD_1.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D_2 = torch.optim.Adam(self.netD_2.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D_3 = torch.optim.Adam(self.netD_3.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

            self.optimizers.append(self.optimizer_G)
            self.optimizer_names.append('G')
            self.optimizers.append(self.optimizer_D_1)
            self.optimizer_names.append('D_1')
            self.optimizers.append(self.optimizer_D_2)
            self.optimizer_names.append('D_2')
            self.optimizers.append(self.optimizer_D_3)
            self.optimizer_names.append('D_3')

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap images in domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device, non_blocking=True)
        self.real_B_mask = input['A_mask'].to(self.device, non_blocking=True)
        self.real_A = input['A' if AtoB else 'B'].to(self.device, non_blocking=True)
        self.CAM = input['CAM'].to(self.device, non_blocking=True)
        self.normal_vert = input['normal_vert'].to(self.device, non_blocking=True)
        self.height = input['height'].to(self.device, non_blocking=True)
        self.mask = input['mask'].to(self.device, non_blocking=True)
        self.slice_ratio = input['slice_ratio'].to(self.device, non_blocking=True)
        self.x1 = input['x1'].to(self.device, non_blocking=True)
        self.x2 = input['x2'].to(self.device, non_blocking=True)
        self.maxheight = input['h2'].to(self.device, non_blocking=True)
        if 'vertebra_id' in input:
            self.vertebra_id = torch.as_tensor(input['vertebra_id'], device=self.device).long()
        elif getattr(self.opt, "level_aware", False):
            raise KeyError("Dataset batch is missing required 'vertebra_id' for --level_aware.")
        else:
            self.vertebra_id = None

        self.image_paths = input['A_paths' if AtoB else 'B_paths']


    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""

        # ---- Generator ----
        # CAM conditioning:
        # - Default behavior (ignore_cam=False): use the provided CAM tensor.
        # - If ignore_cam=True: remove CAM influence by feeding an all-zeros conditioning map.
        if getattr(self.opt, "ignore_cam", False):
            CAM_temp = torch.zeros_like(self.mask)
        else:
            CAM_temp = 1 - self.CAM
        (
            self.coarse_seg_sigmoid,
            self.fake_B_mask_sigmoid,
            self.x_stage1,
            self.fake_B_raw,
            self.offset_flow,
            self.pred1_h,
            self.pred2_h,
        ) = self.netG(self.real_A, self.mask, CAM_temp, self.slice_ratio, self.vertebra_id)

        # keep same behavior
        self.pred1_h = self.pred1_h.T * self.maxheight
        self.pred2_h = self.pred2_h.T * self.maxheight

        # ---- binarize (same as torch.where(..., 1, 0)) ----
        self.fake_B_mask_raw = (self.fake_B_mask_sigmoid > 0.5).to(self.fake_B_mask_sigmoid.dtype)
        self.coarse_seg_binary = (self.coarse_seg_sigmoid > 0.5).to(self.coarse_seg_sigmoid.dtype)

        if getattr(self.opt, "height_source", "head") == "mask_bbox":
            pred1_h_use = bbox_height_from_mask(
                self.coarse_seg_sigmoid,
                self.height,
                getattr(self.opt, "mask_bbox_threshold", 0.5),
            )
            pred2_h_use = bbox_height_from_mask(
                self.fake_B_mask_sigmoid,
                self.height,
                getattr(self.opt, "mask_bbox_threshold", 0.5),
            )
        else:
            pred1_h_use = self.pred1_h
            pred2_h_use = self.pred2_h

        self.fake_B = compose_from_real_and_fake(
            self.fake_B_raw, self.real_B, pred2_h_use, self.height, self.x1, self.x2
        )

        self.fake_B_coarse = compose_from_real_and_fake(
            self.x_stage1, self.real_B, pred1_h_use, self.height, self.x1, self.x2
        )
        mask_center = build_center_band_mask(
            self.mask,
            band_width=getattr(self.opt, "local_band_width", 70.0),
            band_ratio=getattr(self.opt, "local_band_ratio", None),
        )

        self.fake_B_local = self.mask * self.fake_B * mask_center
        self.real_B_local = self.mask * self.real_B * mask_center

        # ---- edges ----
        self.real_edges = self.sobel_edge(self.real_B_mask)
        if getattr(self.opt, "edge_loss_source", "legacy_binary") == "soft_probability":
            edge_source = self.fake_B_mask_sigmoid
        else:
            edge_source = self.fake_B_mask_raw
        self.fake_edges = self.sobel_edge(edge_source)

    def backward_D_1(self):
        """Calculate GAN loss for the discriminator"""
        pred_fake = self.netD_1(pad_for_patch_discriminator(self.fake_B.detach()))

        self.loss_D_fake_1 = self.criterionGAN(pred_fake, False)
        pred_real = self.netD_1(pad_for_patch_discriminator(self.real_B))
        self.loss_D_real_1 = self.criterionGAN(pred_real, True)
        self.loss_D_1 = (self.loss_D_fake_1 + self.loss_D_real_1) * 0.5
        self.loss_D_1.backward()

    def backward_D_2(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        pred_fake = self.netD_2(pad_for_patch_discriminator(self.fake_B_mask_raw.detach()))
        self.loss_D_fake_2 = self.criterionGAN(pred_fake, False)
        # Real
        pred_real = self.netD_2(pad_for_patch_discriminator(self.real_B_mask))
        self.loss_D_real_2 = self.criterionGAN(pred_real, True)
        # combine loss and calculate gradients
        self.loss_D_2 = (self.loss_D_fake_2 + self.loss_D_real_2) * 0.5
        self.loss_D_2.backward()

    def backward_D_3(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        pred_fake = self.netD_3(pad_for_patch_discriminator(self.fake_B_local.detach()))
        self.loss_D_fake_3 = self.criterionGAN(pred_fake, False)
        # Real
        pred_real = self.netD_3(pad_for_patch_discriminator(self.real_B_local))
        self.loss_D_real_3 = self.criterionGAN(pred_real, True)
        # combine loss and calculate gradients
        self.loss_D_3 = (self.loss_D_fake_3 + self.loss_D_real_3) * 0.5
        self.loss_D_3.backward()


    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        pred_fake_ct = self.netD_1(pad_for_patch_discriminator(self.fake_B))
        if getattr(self.opt, "mask_gan_source", "legacy_binary") == "soft_probability":
            fake_mask_for_gan = self.fake_B_mask_sigmoid
        else:
            fake_mask_for_gan = self.fake_B_mask_raw
        pred_fake_mask = self.netD_2(pad_for_patch_discriminator(fake_mask_for_gan))
        pred_fake_ct_local = self.netD_3(pad_for_patch_discriminator(self.fake_B_local))

        self.loss_G_GAN = (self.criterionGAN(pred_fake_ct, True) + self.criterionGAN(pred_fake_mask, True) \
                           + self.criterionGAN(pred_fake_ct_local, True) )/6
        # Second, G(A) = B

        # CT reconstruction loss.
        #
        # Legacy behavior used self.fake_B/self.fake_B_coarse, which are composed with pred_h.
        # That means the L1 region can move when pred_h changes.
        #
        # fixed_band behavior keeps the CT L1 supervision fixed to the input inpainting band:
        #   - pred_h still exists
        #   - loss_h still supervises pred_h
        #   - fake_B is still composed for GAN/visualization/inference-style behavior
        #   - but CT L1 no longer changes its supervised region because of pred_h
        if getattr(self.opt, "ct_l1_region", "fixed_band") == "fixed_band":
            l1_mask = (self.mask > 0.5).to(dtype=self.real_B.dtype)
            mask_non_zero_count = l1_mask.sum().clamp_min(1.0)

            fine_l1 = torch.sum(torch.abs(self.fake_B_raw - self.real_B) * l1_mask) / mask_non_zero_count
            coarse_l1 = torch.sum(torch.abs(self.x_stage1 - self.real_B) * l1_mask) / mask_non_zero_count

            self.loss_G_maskL1 = (fine_l1 + coarse_l1) * self.opt.lambda_L1
        else:
            # Legacy composed-image L1 behavior.
            mask_non_zero_count = torch.count_nonzero(self.mask).clamp_min(1)
            total_pixels = self.mask.shape[-2] * self.mask.shape[-1]
            self.loss_G_maskL1 = (self.criterionL1(self.fake_B, self.real_B) + self.criterionL1(self.fake_B_coarse,
                                                                                                self.real_B)) * 0.5 * \
                                 self.opt.lambda_L1 * (total_pixels / mask_non_zero_count) * 2

        # Third, Dice loss for mask
        self.loss_coarse_Dice = (1 - diceCoeff(self.coarse_seg_sigmoid, self.normal_vert, activation='none')) * 10
        self.loss_G_Dice = (1 - diceCoeff(self.fake_B_mask_sigmoid, self.real_B_mask, activation='none')) * 15

        self.loss_edge = self.edge_loss(self.fake_edges, self.real_edges, reduction='mean') * 800
        safe_height = torch.clamp(self.height.to(dtype=self.pred1_h.dtype), min=1.0)
        self.loss_h = torch.mean(
            (abs(self.pred1_h - self.height) / safe_height) * 40
            + (abs(self.pred2_h - self.height) / safe_height) * 40
        )
        # combine loss and calculate gradients
        self.loss_G = self.loss_G_GAN + self.loss_G_maskL1 + self.loss_G_Dice + self.loss_edge + \
              self.loss_coarse_Dice + self.loss_h * self.opt.lambda_h
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()  # compute fake images: G(A)
        # update D
        self.set_requires_grad(self.netD_1, True)  # enable backprop for D
        self.optimizer_D_1.zero_grad()  # set D's gradients to zero
        self.backward_D_1()  # calculate gradients for D
        self.optimizer_D_1.step()  # update D's weights

        self.set_requires_grad(self.netD_2, True)  # enable backprop for D
        self.optimizer_D_2.zero_grad()  # set D's gradients to zero
        self.backward_D_2()  # calculate gradients for D
        self.optimizer_D_2.step()  # update D's weights

        self.set_requires_grad(self.netD_3, True)  # enable backprop for D
        self.optimizer_D_3.zero_grad()  # set D's gradients to zero
        self.backward_D_3()  # calculate gradients for D
        self.optimizer_D_3.step()  # update D's weights


        # update G
        self.set_requires_grad(self.netD_1, False)  # D requires no gradients when optimizing G
        self.set_requires_grad(self.netD_2, False)  # D requires no gradients when optimizing G
        self.set_requires_grad(self.netD_3, False)  # D requires no gradients when optimizing G

        self.optimizer_G.zero_grad()  # set G's gradients to zero
        self.backward_G()  # calculate graidents for G
        self.optimizer_G.step()  # update G's weights
