# this code was taken and only slightly addapted from https://github.com/DAA233/generative-inpainting-pytorch in September 2019

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as spectral_norm_fn
from torch.nn.utils import weight_norm as weight_norm_fn
from PIL import Image
from torchvision import transforms
from torchvision import utils as vutils

from .inpaint_tools import extract_image_patches, flow_to_image, reduce_mean, reduce_sum, same_padding


def _pad_to_multiple(x, multiple, mode="replicate", value=0.0):
    if multiple <= 1:
        return x, 0, 0
    _, _, height, width = x.shape
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, 0, 0
    if mode == 'constant':
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode=mode, value=value)
    else:
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return padded, pad_h, pad_w


def _crop_like_input(x, out):
    pad_h = max(0, x.shape[-2] - out.shape[-2])
    pad_w = max(0, x.shape[-1] - out.shape[-1])
    if pad_h or pad_w:
        out = F.pad(out, (0, pad_w, 0, pad_h))
    return out[..., :x.shape[-2], :x.shape[-1]]


class Generator(nn.Module):
    def __init__(self, config, use_cuda):
        super(Generator, self).__init__()
        self.input_dim = config['input_dim']

        self.cnum = config['ngf']
        self.use_cuda = use_cuda
        self.use_cuda = use_cuda
        self.input_pad_multiple = max(1, int(config.get('input_pad_multiple', 4)))
        self.level_aware = bool(config.get('level_aware', False))
        self.level_embed_dim = int(config.get('level_embed_dim', 16)) if self.level_aware else 0
        self.max_vertebra_id = int(config.get('max_vertebra_id', 64))
        self.level_embedding = (
            nn.Embedding(self.max_vertebra_id + 1, self.level_embed_dim)
            if self.level_aware
            else None
        )

        self.coarse_generator = CoarseGenerator(self.input_dim, self.cnum, self.use_cuda, self.level_embed_dim)
        self.fine_generator = FineGenerator(self.input_dim, self.cnum, self.use_cuda, self.level_embed_dim)

    def _level_features(self, vertebra_id, batch_size, device):
        if not self.level_aware:
            return None
        if vertebra_id is None:
            raise ValueError("level_aware Generator requires vertebra_id in every forward pass.")
        level_id = torch.as_tensor(vertebra_id, device=device).long().view(-1)
        if level_id.numel() == 1 and batch_size > 1:
            level_id = level_id.expand(batch_size)
        if level_id.numel() != batch_size:
            raise ValueError(f"Expected {batch_size} vertebra ids, got {level_id.numel()}.")
        level_id = level_id.clamp(0, self.max_vertebra_id)
        return self.level_embedding(level_id)

    def forward(self, x, mask, CAM, slice_ratio, vertebra_id=None):
        x_input = x
        level_embed = self._level_features(vertebra_id, x.shape[0], x.device)
        x, _, _ = _pad_to_multiple(x, self.input_pad_multiple, mode='replicate')
        mask, _, _ = _pad_to_multiple(mask, self.input_pad_multiple, mode='constant', value=0.0)
        CAM, _, _ = _pad_to_multiple(CAM, self.input_pad_multiple, mode='constant', value=0.0)

        coarse_seg, x_stage1, pred1_h = self.coarse_generator(x, mask, CAM, slice_ratio, level_embed)
        fine_seg, x_stage2, offset_flow, pred2_h = self.fine_generator(x, x_stage1, mask, coarse_seg, slice_ratio, level_embed)

        coarse_seg = _crop_like_input(x_input, coarse_seg)
        fine_seg = _crop_like_input(x_input, fine_seg)
        x_stage1 = _crop_like_input(x_input, x_stage1)
        x_stage2 = _crop_like_input(x_input, x_stage2)
        offset_flow = _crop_like_input(x_input, offset_flow)

        return coarse_seg, fine_seg, x_stage1, x_stage2, offset_flow, pred1_h, pred2_h



class CoarseGenerator(nn.Module):
    def __init__(self, input_dim, cnum, use_cuda, level_embed_dim=0):
        super(CoarseGenerator, self).__init__()
        self.use_cuda = use_cuda
        self.level_embed_dim = int(level_embed_dim)

        self.conv1 = gen_conv(input_dim + 2 + self.level_embed_dim, cnum, 5, 1, 2)
        self.conv2_downsample = gen_conv(cnum, cnum*2, 3, 2, 1)
        self.conv3 = gen_conv(cnum*2, cnum*2, 3, 1, 1)
        self.conv4_downsample = gen_conv(cnum*2, cnum*4, 3, 2, 1)
        self.conv5 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.conv6 = gen_conv(cnum*4, cnum*4, 3, 1, 1)

        self.conv7_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 2, rate=2)
        self.conv8_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 4, rate=4)
        self.conv9_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 8, rate=8)
        self.conv10_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 16, rate=16)

        self.conv11 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.conv12 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.conv20 = gen_conv(cnum*4+1, cnum*4, 3, 1, 1)

        self.conv13 = gen_conv(cnum*4, cnum*2, 3, 1, 1)
        self.conv14 = gen_conv(cnum*2, cnum*2, 3, 1, 1)
        self.conv19 = gen_conv(cnum*2+1, cnum*2, 3, 1, 1)
        self.conv15 = gen_conv(cnum*2, cnum, 3, 1, 1)
        self.conv16 = gen_conv(cnum, cnum//2, 3, 1, 1)
        self.conv17 = gen_conv(cnum//2, input_dim, 3, 1, 1, activation='none')
        self.conv18 = gen_conv(cnum//2, input_dim, 3, 1, 1, activation='sigmoid')
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_height = nn.Linear(cnum*4 + self.level_embed_dim, 1)


    def forward(self, x, mask, CAM, slice_ratio, level_embed=None):
        # For indicating the boundaries of images
        device = x.device
        batch_size, channels, height, width = x.shape
        expanded_value = slice_ratio.view(batch_size, 1, 1, 1).expand(-1, -1, height, width).float().to(device)
        mask = mask.to(device)
        inputs = [x, expanded_value, mask]
        if self.level_embed_dim > 0:
            if level_embed is None:
                raise ValueError("CoarseGenerator requires level_embed when level_embed_dim > 0.")
            level_map = level_embed.to(device=device, dtype=x.dtype).view(batch_size, self.level_embed_dim, 1, 1)
            inputs.insert(2, level_map.expand(-1, -1, height, width))
        # 5 x 256 x 256
        
        x = self.conv1(torch.cat(inputs, dim=1))
        #x = self.conv1(torch.cat([x,  mask], dim=1))
        x = self.conv2_downsample(x)
        # cnum*2 x 128 x 128
        x = self.conv3(x)
        x = self.conv4_downsample(x)
        # cnum*4 x 64 x 64
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7_atrous(x)
        x = self.conv8_atrous(x)
        x = self.conv9_atrous(x)
        x = self.conv10_atrous(x)
        pred1_h = self.global_pool(x)
        pred1_h = pred1_h.view(pred1_h.size(0), -1)  # flatten
        if self.level_embed_dim > 0:
            pred1_h = torch.cat([pred1_h, level_embed.to(device=device, dtype=pred1_h.dtype)], dim=1)
        pred1_h = self.fc_height(pred1_h)
        pred1_h = torch.sigmoid(pred1_h)
        x = self.conv11(x)
        x = self.conv12(x)

        x = F.interpolate(x, scale_factor=2, mode='nearest')
        CAM_128 = F.interpolate(CAM, scale_factor=0.5, mode='nearest')
        x = torch.cat((x,CAM_128),dim=1)
        x = self.conv20(x)
        #print(x.size(),CAM.size())
        # cnum*2 x 128 x 128
        x = self.conv13(x)
        x = self.conv14(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.cat((x,CAM),dim=1)
        x = self.conv19(x)
        # cnum x 256 x 256
        x = self.conv15(x)
        x = self.conv16(x)

        x_stage1 = self.conv17(x)
        coarse_seg_sigmoid = self.conv18(x)
        # 3 x 256 x 256
        x_stage1 = torch.clamp(x_stage1, -1., 1.)

        return coarse_seg_sigmoid, x_stage1,pred1_h


class FineGenerator(nn.Module):
    def __init__(self, input_dim, cnum, use_cuda=True, level_embed_dim=0):
        super(FineGenerator, self).__init__()
        self.use_cuda = use_cuda
        self.level_embed_dim = int(level_embed_dim)

        # 3 x 256 x 256
        self.conv1 = gen_conv(input_dim + 3 + self.level_embed_dim, cnum, 5, 1, 2)
        self.conv2_downsample = gen_conv(cnum, cnum, 3, 2, 1)
        # cnum*2 x 128 x 128
        self.conv3 = gen_conv(cnum, cnum*2, 3, 1, 1)
        self.conv4_downsample = gen_conv(cnum*2, cnum*2, 3, 2, 1)
        # cnum*4 x 64 x 64
        self.conv5 = gen_conv(cnum*2, cnum*4, 3, 1, 1)
        self.conv6 = gen_conv(cnum*4, cnum*4, 3, 1, 1)

        self.conv7_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 2, rate=2)
        self.conv8_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 4, rate=4)
        self.conv9_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 8, rate=8)
        self.conv10_atrous = gen_conv(cnum*4, cnum*4, 3, 1, 16, rate=16)

        # attention branch
        # 3 x 256 x 256
        self.pmconv1 = gen_conv(input_dim + 3 + self.level_embed_dim, cnum, 5, 1, 2)
        self.pmconv2_downsample = gen_conv(cnum, cnum, 3, 2, 1)
        # cnum*2 x 128 x 128
        self.pmconv3 = gen_conv(cnum, cnum*2, 3, 1, 1)
        self.pmconv4_downsample = gen_conv(cnum*2, cnum*4, 3, 2, 1)
        # cnum*4 x 64 x 64
        self.pmconv5 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.pmconv6 = gen_conv(cnum*4, cnum*4, 3, 1, 1, activation='relu')
        self.contextul_attention = ContextualAttention(self.use_cuda, ksize=3, stride=1, 
                                        rate=2, fuse_k=3, softmax_scale=10,fuse=True)
        self.pmconv9 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.pmconv10 = gen_conv(cnum*4, cnum*4, 3, 1, 1)

        self.allconv11 = gen_conv(cnum*8, cnum*4, 3, 1, 1)
        self.allconv19 = gen_conv(cnum*4, cnum*4, 3, 1, 1)

        self.allconv12 = gen_conv(cnum*4, cnum*4, 3, 1, 1)
        self.allconv13 = gen_conv(cnum*4, cnum*2, 3, 1, 1)
        self.allconv14 = gen_conv(cnum*2, cnum*2, 3, 1, 1)
        self.allconv15 = gen_conv(cnum*2, cnum, 3, 1, 1)
        self.allconv16 = gen_conv(cnum, cnum//2, 3, 1, 1)
        
        self.allconv17 = gen_conv(cnum//2+1, 1, 3, 1, 1, activation='none')
        self.allconv18 = gen_conv(cnum//2+1, 1, 3, 1, 1, activation='sigmoid')
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_height = nn.Linear(cnum*4 + self.level_embed_dim, 1)

    def forward(self, xin, x_stage1, mask, coarse_seg, slice_ratio, level_embed=None):
        
        # For indicating the boundaries of images
        device = xin.device
        batch_size, channels, height, width = xin.shape
        expanded_value = slice_ratio.view(batch_size, 1, 1, 1).expand(-1, -1, height, width).float().to(device)
        mask = mask.to(device)
        inputs = [xin, coarse_seg, mask, expanded_value]
        if self.level_embed_dim > 0:
            if level_embed is None:
                raise ValueError("FineGenerator requires level_embed when level_embed_dim > 0.")
            level_map = level_embed.to(device=device, dtype=xin.dtype).view(batch_size, self.level_embed_dim, 1, 1)
            inputs.append(level_map.expand(-1, -1, height, width))

        # conv branch
        xnow = torch.cat(inputs, dim=1)

        x = self.conv1(xnow)
        x = self.conv2_downsample(x)
        x = self.conv3(x)
        x = self.conv4_downsample(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7_atrous(x)
        x = self.conv8_atrous(x)
        x = self.conv9_atrous(x)
        x = self.conv10_atrous(x)
        
        x_hallu = x
        
        # attention branch
        x = self.pmconv1(xnow)
        x = self.pmconv2_downsample(x)
        x = self.pmconv3(x)
        x = self.pmconv4_downsample(x)
        x = self.pmconv5(x)
        x = self.pmconv6(x)
        x, offset_flow = self.contextul_attention(x, x, mask)
        
        x = self.pmconv9(x)
        x = self.pmconv10(x)
        pm = x

        x = torch.cat([x_hallu, pm], dim=1)

        # merge two branches
        x = self.allconv11(x)
        pred2_h = self.global_pool(x)
        pred2_h = pred2_h.view(pred2_h.size(0), -1)  # flatten
        if self.level_embed_dim > 0:
            pred2_h = torch.cat([pred2_h, level_embed.to(device=device, dtype=pred2_h.dtype)], dim=1)
        pred2_h = self.fc_height(pred2_h)
        pred2_h = torch.sigmoid(pred2_h)

        x = self.allconv12(x)
        x = self.allconv19(x)
        
        x = F.interpolate(x, scale_factor=2, mode='nearest', recompute_scale_factor=True)
        x = self.allconv13(x)
        x = self.allconv14(x)
        x = F.interpolate(x, scale_factor=2, mode='nearest', recompute_scale_factor=True)
        x = self.allconv15(x)
        x = self.allconv16(x)
        x = torch.cat([x, x_stage1], dim=1)

        x_stage2 = self.allconv17(x)

        fine_seg_sigmoid = self.allconv18(x)
        x_stage2 = torch.clamp(x_stage2, -1., 1.)

        return fine_seg_sigmoid, x_stage2, offset_flow,pred2_h


class ContextualAttention(nn.Module):
    def __init__(self, use_cuda, ksize=3, stride=1, rate=1, fuse_k=3, softmax_scale=10,
                 fuse=False):
        super(ContextualAttention, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.rate = rate
        self.fuse_k = fuse_k
        self.softmax_scale = softmax_scale
        self.fuse = fuse
        self.use_cuda = use_cuda

    def forward(self, f, b, mask=None):
        # inputs are x,x,mask
        """ Contextual attention layer implementation.
        Contextual attention is first introduced in publication:
            Generative Image Inpainting with Contextual Attention, Yu et al.
        Args:
            f: Input feature to match (foreground).
            b: Input feature for match (background).
            mask: Input mask for b, indicating patches not available.
            ksize: Kernel size for contextual attention.
            stride: Stride for extracting patches from b.
            rate: Dilation for matching.
            softmax_scale: Scaled softmax for attention.
        Returns:
            torch.tensor: output
        """
        # get shapes
        raw_int_fs = list(f.size())   # b*c*h*w
        raw_int_bs = list(b.size())   # b*c*h*w

        # extract patches from background with stride and rate
        kernel = 2 * self.rate
        # raw_w is extracted for reconstruction
        raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
                                      strides=[self.rate*self.stride,
                                               self.rate*self.stride],
                                      rates=[1, 1],
                                      padding='same') # [N, C*k*k, L]
        # raw_shape: [N, C, k, k, L]
        raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1)
        raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k]
        raw_w_groups = torch.split(raw_w, 1, dim=0)

        # downscaling foreground option: downscaling both foreground and
        # background for matching and use original background for reconstruction.
        f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest', recompute_scale_factor=True)
        b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest', recompute_scale_factor=True)
        int_fs = list(f.size())     # b*c*h*w
        int_bs = list(b.size())
        f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension
        # w shape: [N, C*k*k, L]
        w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')
        # w shape: [N, C, k, k, L]
        w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1)
        w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]
        w_groups = torch.split(w, 1, dim=0)

        # process mask
        if mask is None:
            mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]], device=b.device)
        else:
            mask = F.interpolate(mask, scale_factor=1./(4*self.rate), mode='nearest', recompute_scale_factor=True)
        int_ms = list(mask.size())
        # m shape: [N, C*k*k, L]
        m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')
        # m shape: [N, C, k, k, L]
        m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)
        m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k]
        m_groups = torch.split(m, 1, dim=0)
        y = []
        offsets = []
        k = self.fuse_k
        scale = self.softmax_scale    # to fit the PyTorch tensor image value range
        fuse_weight = torch.eye(k, device=f.device).view(1, 1, k, k)  # 1*1*k*k

        for xi, wi, raw_wi, mi in zip(f_groups, w_groups, raw_w_groups, m_groups):
            '''
            O => output channel as a conv filter
            I => input channel as a conv filter
            xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
            wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
            raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
            '''
            # conv for compare
            escape_NaN = torch.tensor([1e-4], device=xi.device, dtype=xi.dtype)
            wi = wi[0]  # [L, C, k, k]
            mi = mi[0]  # [L, C, k, k]
            # mm shape: [1, L, 1, 1]; compute it per sample so each
            # batch item applies its own invalid-patch mask.
            mm = (reduce_mean(mi, axis=[1, 2, 3], keepdim=True) == 0.).to(torch.float32)
            mm = mm.permute(1, 0, 2, 3)
            max_wi = torch.max(torch.sqrt(reduce_sum(torch.pow(wi, 2),
                                                     axis=[1, 2, 3],
                                                     keepdim=True)),
                               escape_NaN)
            wi_normed = wi / max_wi
            # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
            xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  # xi: 1*c*H*W
            yi = F.conv2d(xi, wi_normed, stride=1)   # [1, L, H, W]
            # conv implementation for fuse scores to encourage large patches
            if self.fuse:
                # make all of depth to spatial resolution
                yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  # (B=1, I=1, H=32*32, W=32*32)
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])
                yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)
                yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])  # (B=1, 32, 32, 32, 32)
                yi = yi.permute(0, 2, 1, 4, 3)
                yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])
                yi = F.conv2d(yi, fuse_weight, stride=1)
                yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])
                yi = yi.permute(0, 2, 1, 4, 3).contiguous()
            yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)
            # softmax to match
            yi = yi * mm
            yi = F.softmax(yi*scale, dim=1)
            yi = yi * mm  # [1, L, H, W]

            offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W

            if int_bs != int_fs:
                # Normalize the offset value to match foreground dimension
                times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
                offset = ((offset + 1).float() * times - 1).to(torch.int64)
            offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W

            # deconv for patch pasting
            wi_center = raw_wi[0]
            if wi_center.shape[0] != yi.shape[1]:
                # Non-square/native inputs can produce a one-stride mismatch
                # between the low-res attention map and the raw reconstruction
                # patch bank. Keep their shared support so conv_transpose2d has
                # a valid channel/patch correspondence.
                n_patches = min(int(wi_center.shape[0]), int(yi.shape[1]))
                wi_center = wi_center[:n_patches]
                yi = yi[:, :n_patches]
            # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
            yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
            y.append(yi)
            offsets.append(offset)

        y = torch.cat(y, dim=0)  # back to the mini-batch
        target_h, target_w = int(raw_int_fs[2]), int(raw_int_fs[3])
        pad_h = max(0, target_h - int(y.shape[2]))
        pad_w = max(0, target_w - int(y.shape[3]))
        if pad_h or pad_w:
            y = F.pad(y, (0, pad_w, 0, pad_h))
        y = y[:, :, :target_h, :target_w].contiguous()

        offsets = torch.cat(offsets, dim=0)
        offsets = offsets.view(int_fs[0], 2, *int_fs[2:])

        # case1: visualize optical flow: minus current position
        h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
        w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
        ref_coordinate = torch.cat([h_add, w_add], dim=1)
        ref_coordinate = ref_coordinate.to(f.device)

        offsets = offsets - ref_coordinate
        # flow = pt_flow_to_image(offsets)
        flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
        #flow = flow.unsqueeze(1)
        flow = flow.permute(0, 3, 1, 2)
        flow = flow.to(f.device)
        # case2: visualize which pixels are attended
        # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))
        if self.rate != 1:
            flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest', recompute_scale_factor=True)

        return y, flow


def gen_conv(input_dim, output_dim, kernel_size=3, stride=1, padding=0, rate=1,
             activation='elu'):
    return Conv2dBlock(input_dim, output_dim, kernel_size, stride,
                       conv_padding=padding, dilation=rate,
                       activation=activation)


class Conv2dBlock(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size, stride, padding=0,
                 conv_padding=0, dilation=1, weight_norm='sn', norm='none',
                 activation='relu', pad_type='zero', transpose=False):
        super(Conv2dBlock, self).__init__()
        self.use_bias = True
        # initialize padding
        if pad_type == 'reflect':
            self.pad = nn.ReflectionPad2d(padding)
        elif pad_type == 'replicate':
            self.pad = nn.ReplicationPad2d(padding)
        elif pad_type == 'zero':
            self.pad = nn.ZeroPad2d(padding)
        elif pad_type == 'none':
            self.pad = None
        else:
            assert 0, "Unsupported padding type: {}".format(pad_type)

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm2d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm2d(norm_dim)
        elif norm == 'none':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        if weight_norm == 'sn':
            self.weight_norm = spectral_norm_fn
        elif weight_norm == 'wn':
            self.weight_norm = weight_norm_fn
        elif weight_norm == 'none':
            self.weight_norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(weight_norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'elu':
            self.activation = nn.ELU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation =='sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'none':
            self.activation = None
        else:
            assert 0, "Unsupported activation: {}".format(activation)

        # initialize convolution
        if transpose:
            self.conv = nn.ConvTranspose2d(input_dim, output_dim,
                                           kernel_size, stride,
                                           padding=conv_padding,
                                           output_padding=conv_padding,
                                           dilation=dilation,
                                           bias=self.use_bias)
        else:
            self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride,
                                  padding=conv_padding, dilation=dilation,
                                  bias=self.use_bias)

        if self.weight_norm:
            self.conv = self.weight_norm(self.conv)

    def forward(self, x):
        if self.pad:
            x = self.conv(self.pad(x))
        else:
            x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.activation:
            x = self.activation(x)
        return x
