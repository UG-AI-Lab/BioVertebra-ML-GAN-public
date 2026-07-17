import argparse
import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import torch
from biovertebra.gan.networks.inpaint_networks import Generator
from scipy.ndimage import label as cc_label


def remove_small_connected_components(input_array: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components smaller than min_size from a binary 2D array."""
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, ncomponents = cc_label(input_array, structure=structure)

    for i in range(1, ncomponents + 1):
        if np.sum(labeled == i) < min_size:
            input_array[labeled == i] = 0

    return input_array


def load_model(model_path: str, netG_params: dict, device: str) -> Generator:
    model = Generator(netG_params, True)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)

    if isinstance(state_dict, dict):
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "netG" in state_dict:
            state_dict = state_dict["netG"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _split_nifti_stem(file_name: str) -> str:
    """Return the base stem without .nii or .nii.gz."""
    if file_name.endswith(".nii.gz"):
        return file_name[:-7]
    if file_name.endswith(".nii"):
        return file_name[:-4]
    return os.path.splitext(file_name)[0]


def _derive_label_path_from_ct_path(file_path: str) -> str:
    """Derive the matching label path by replacing only path components.

    Never use global string replacement here: run names such as ``FRACTURE``
    contain the substring ``CT`` and would become ``FRAlabelURE``.  Only the
    dataset directory component is allowed to change.
    """
    parts = list(os.path.normpath(file_path).split(os.sep))
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "CT":
            parts[idx] = "label"
            return os.sep.join(parts) if parts[0] else os.sep + os.path.join(*parts[1:])
        if parts[idx] == "CT_fake":
            parts[idx] = "label_fake"
            return os.sep.join(parts) if parts[0] else os.sep + os.path.join(*parts[1:])

    raise ValueError(
        "Could not derive label path because no 'CT' or 'CT_fake' path component "
        f"was found in: {file_path}"
    )


def _to_uint8_clip(x: np.ndarray) -> np.ndarray:
    """Clip to [0,255] then cast to uint8 (prevents wraparound)."""
    if x.dtype == np.uint8:
        return x
    return np.clip(x, 0, 255).astype(np.uint8)


def _ct_to_u8(x: np.ndarray, ct_window: tuple[float, float] | None = None) -> np.ndarray:
    """Convert CT intensities to uint8 with explicit clipping/windowing."""
    x = np.asarray(x, dtype=np.float32)
    if ct_window is not None:
        wmin, wmax = ct_window
        x = np.clip(x, wmin, wmax)
        x = (x - wmin) / max(wmax - wmin, 1e-6) * 255.0
    else:
        x = np.clip(x, 0.0, 255.0)
    return x.astype(np.uint8, copy=False)


def _to_int32_labels(x: np.ndarray) -> np.ndarray:
    """Round then cast to int32 to stabilize equality checks."""
    if x.dtype == np.int32:
        return x
    return np.rint(x).astype(np.int32)


def _ct_u8_to_norm_tensor_chw(ct_u8: np.ndarray, device: str) -> torch.Tensor:
    """Convert uint8 HxW to float tensor 1xHxW normalized to [-1, 1]."""
    t = torch.from_numpy(ct_u8).to(device=device, dtype=torch.float32)
    t = t.div(255.0).mul(2.0).sub(1.0)
    return t.unsqueeze(0)


def _ct_hu_to_norm_tensor_chw(
    ct_hu: np.ndarray,
    device: str,
    ct_window: tuple[float, float],
) -> torch.Tensor:
    """Convert raw/windowed HU HxW to float tensor 1xHxW normalized to [-1, 1]."""
    wmin, wmax = ct_window
    x = np.asarray(ct_hu, dtype=np.float32)
    x = np.clip(x, wmin, wmax)
    x = (x - wmin) / max(wmax - wmin, 1e-6)
    x = x * 2.0 - 1.0
    return torch.from_numpy(x[None, ...]).to(device=device, dtype=torch.float32)


def _ct_to_model_tensor_chw(
    ct_slice: np.ndarray,
    device: str,
    ct_window: tuple[float, float] | None = None,
    ct_intensity_mode: str = "uint8",
) -> torch.Tensor:
    """Convert an HxW CT slice in the current processing units to model [-1, 1]."""
    if ct_intensity_mode == "hu_window_float":
        if ct_window is None:
            raise ValueError("ct_intensity_mode='hu_window_float' requires a fixed CT window.")
        return _ct_hu_to_norm_tensor_chw(ct_slice, device, ct_window)
    return _ct_u8_to_norm_tensor_chw(_to_uint8_clip(np.asarray(ct_slice)), device)


def _model_tensor_to_ct_array(
    image_tensor: torch.Tensor,
    ct_window: tuple[float, float] | None = None,
    ct_intensity_mode: str = "uint8",
) -> np.ndarray:
    """Convert a model [-1, 1] CT tensor back to the output CT value scale."""
    image_np = image_tensor.squeeze().cpu().numpy().astype(np.float32, copy=False)
    if ct_intensity_mode == "hu_window_float":
        if ct_window is None:
            raise ValueError("ct_intensity_mode='hu_window_float' requires a fixed CT window.")
        wmin, wmax = ct_window
        return (image_np + 1.0) * 0.5 * (wmax - wmin) + wmin
    return (image_np + 1.0) * 127.5


def _u8_to_tensor_n01_bchw(u8: np.ndarray, device: str) -> torch.Tensor:
    """Convert uint8 HxW to float tensor 1x1xHxW in [0, 1]."""
    t = torch.from_numpy(u8).to(device=device, dtype=torch.float32)
    t = t.div(255.0)
    return t.unsqueeze(0).unsqueeze(0)


def _cast_seg_slice(seg_slice: np.ndarray, out_dtype: np.dtype) -> np.ndarray:
    """Cast a segmentation slice to out_dtype safely."""
    seg_i64 = np.rint(seg_slice).astype(np.int64, copy=False)
    if np.issubdtype(out_dtype, np.unsignedinteger):
        info = np.iinfo(out_dtype)
        seg_i64 = np.clip(seg_i64, info.min, info.max)
    return seg_i64.astype(out_dtype, copy=False)


def _prepare_stage_inputs(
    ct_slice: np.ndarray,
    label_slice: np.ndarray,
    device: str,
    ct_window: tuple[float, float] | None = None,
    ct_intensity_mode: str = "uint8",
):
    """Prepare ct/label for a single model call."""
    if ct_intensity_mode == "hu_window_float":
        ct_model_slice = np.asarray(ct_slice, dtype=np.float32)
    else:
        ct_model_slice = _to_uint8_clip(np.asarray(ct_slice))
    label_i32 = _to_int32_labels(np.asarray(label_slice))
    ori_ct = _ct_to_model_tensor_chw(
        ct_model_slice,
        device,
        ct_window=ct_window,
        ct_intensity_mode=ct_intensity_mode,
    )
    return ct_model_slice, label_i32, ori_ct


def _focused_z_window(z0: int, z1: int, keep_ratio: float = 4.0 / 5.0, min_range_for_trim: int = 5):
    """Return a robust center-focused z-window.

    Legacy behavior keeps the central 80% of slices. For short ranges, keep the
    full range so no vertebra is skipped due to over-trimming.
    """
    if z1 < z0:
        raise ValueError(f"Invalid z-range: z0={z0}, z1={z1}")

    range_length = z1 - z0 + 1
    if range_length < int(min_range_for_trim):
        return int(z0), int(z1)

    new_range_length = max(1, int(range_length * float(keep_ratio)))
    new_z0 = int(z0 + (range_length - new_range_length) // 2)
    new_z1 = int(new_z0 + new_range_length - 1)
    return max(z0, new_z0), min(z1, new_z1)


def _prepare_model_call(
        cam_slice: np.ndarray,
        label_slice_i32: np.ndarray,
        ct_slice_model: np.ndarray,
        ori_ct: torch.Tensor,
        vert_id: int,
        index_ratio: torch.Tensor,
        device: str,
        maxheight: int = 40,
        ignore_cam: bool = False,
        ct_window: tuple[float, float] | None = None,
        ct_intensity_mode: str = "uint8",
):
    """Prepare tensors and geometry metadata for one inpainting call."""

    vert_label_slice = np.zeros_like(label_slice_i32, dtype=np.uint8)
    vert_label_slice[label_slice_i32 == int(vert_id)] = 1

    vert_label_slice = remove_small_connected_components(vert_label_slice, 50)
    coords = np.argwhere(vert_label_slice)
    if coords.size == 0:
        return None

    width, length = vert_label_slice.shape
    x1 = int(np.min(coords[:, 0]))
    x2 = int(np.max(coords[:, 0]))  # inclusive
    x1 = max(0, x1)
    x2 = min(width - 1, x2)

    height = x2 - x1
    if height > maxheight:
        x_mean = int(np.round(float(np.mean(coords[:, 0]))))

        if width <= maxheight:
            x1 = 0
            x2 = width - 1
        else:
            x1 = x_mean - (maxheight // 2)
            x1 = max(0, min(x1, width - maxheight))
            x2 = x1 + maxheight - 1

        height = x2 - x1

    mask_x = (x1 + x2) // 2
    h2 = maxheight

    # If width is smaller than band size, use full height
    if width <= h2:
        min_x = 0
        max_x = width
    else:
        if mask_x <= h2 // 2:
            min_x = 0
            max_x = min_x + h2
        elif width - mask_x <= h2 / 2:
            max_x = width
            min_x = max_x - h2
        else:
            min_x = mask_x - h2 // 2
            max_x = min_x + h2

    mask_slice_u8 = np.zeros_like(vert_label_slice, dtype=np.uint8)
    mask_slice_u8[min_x:max_x] = 255

    # Build stitched input CT safely.
    ct_in_dtype = np.float32 if ct_intensity_mode == "hu_window_float" else np.uint8
    ct_in = np.zeros_like(mask_slice_u8, dtype=ct_in_dtype)
    ct_source = np.asarray(ct_slice_model, dtype=ct_in_dtype)

    # Top part: fill rows [0:min_x) from rows above x1
    top_needed = int(min_x)
    if top_needed > 0:
        src_start = int(x1 - top_needed)
        if src_start < 0:
            avail = int(x1)
            if avail > 0:
                ct_in[top_needed - avail:top_needed, :] = ct_source[0:x1, :]
        else:
            ct_in[:top_needed, :] = ct_source[src_start:x1, :]

    # Bottom part: fill rows [max_x:width) from rows below x2 (inclusive)
    bottom_needed = int(width - max_x)
    if bottom_needed > 0:
        src_start = int(x2)
        src_end = int(min(width, x2 + bottom_needed))
        avail = int(max(0, src_end - src_start))
        if avail > 0:
            ct_in[max_x:max_x + avail, :] = ct_source[src_start:src_start + avail, :]

    ct_batch = _ct_to_model_tensor_chw(
        ct_in,
        device,
        ct_window=ct_window,
        ct_intensity_mode=ct_intensity_mode,
    ).unsqueeze(0)  # 1x1xHxW
    mask_batch = _u8_to_tensor_n01_bchw(mask_slice_u8, device)

    # CAM control
    if ignore_cam:
        cam_cond = torch.zeros_like(mask_batch)
    else:
        cam_in_u8 = np.zeros_like(mask_slice_u8, dtype=np.uint8)
        if cam_slice is not None:
            cam_u8 = _to_uint8_clip(np.asarray(cam_slice))

            if top_needed > 0:
                src_start = int(x1 - top_needed)
                if src_start < 0:
                    avail = int(x1)
                    if avail > 0:
                        cam_in_u8[top_needed - avail:top_needed, :] = cam_u8[0:x1, :]
                else:
                    cam_in_u8[:top_needed, :] = cam_u8[src_start:x1, :]

            if bottom_needed > 0:
                src_start = int(x2)
                src_end = int(min(width, x2 + bottom_needed))
                avail = int(max(0, src_end - src_start))
                if avail > 0:
                    cam_in_u8[max_x:max_x + avail, :] = cam_u8[src_start:src_start + avail, :]

        cam_tensor = _u8_to_tensor_n01_bchw(cam_in_u8, device)
        cam_cond = 1.0 - cam_tensor

    return {
        "ct_batch": ct_batch,
        "mask_batch": mask_batch,
        "cam_cond": cam_cond,
        "index_ratio": index_ratio.reshape(1),
        "label_slice_i32": label_slice_i32,
        "ori_ct": ori_ct,
        "vert_id": int(vert_id),
        "vertebra_id": torch.tensor([int(vert_id)], device=device, dtype=torch.long),
        "maxheight": int(maxheight),
        "ct_window": ct_window,
        "ct_intensity_mode": ct_intensity_mode,
        "width": int(width),
        "x1": int(x1),
        "x2": int(x2),
        "height": int(height),
    }


def _finalize_model_call(prepared, fake_B_mask_sigmoid: torch.Tensor, fake_B_raw: torch.Tensor, pred_h_value) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert one model output back to full-slice segmentation/CT arrays."""
    label_slice_i32 = prepared["label_slice_i32"]
    ori_ct = prepared["ori_ct"]
    vert_id = prepared["vert_id"]
    maxheight = prepared["maxheight"]
    ct_window = prepared["ct_window"]
    ct_intensity_mode = prepared["ct_intensity_mode"]
    width = prepared["width"]
    x1 = prepared["x1"]
    x2 = prepared["x2"]
    height = prepared["height"]

    pred_h = int(math.ceil(float(pred_h_value) * maxheight))

    fake_B_mask_raw_t = torch.where(
        fake_B_mask_sigmoid > 0.5,
        torch.ones_like(fake_B_mask_sigmoid),
        torch.zeros_like(fake_B_mask_sigmoid),
    )

    if pred_h < height:
        pred_h = height

    height_diff = pred_h - height

    # Compute predicted window and clamp safely inside [0, width]
    x_upper = int(x1 - height_diff // 2)
    if pred_h >= width:
        x_upper = 0
        x_bottom = width
        pred_h = width
    else:
        if x_upper < 0:
            x_upper = 0
        if x_upper + pred_h > width:
            x_upper = width - pred_h
        x_bottom = x_upper + pred_h

    # Recompute upper source start so shapes always match after clamping
    upper_src_start = int(x1 - x_upper)

    single_image = torch.zeros_like(fake_B_raw)
    single_image[:, :, x_upper:x_bottom, :] = fake_B_raw[:, :, x_upper:x_bottom, :]

    ct_upper = torch.zeros_like(single_image)
    if x_upper > 0:
        ct_upper[0, :, :x_upper, :] = ori_ct[:, upper_src_start:x1, :]

    ct_bottom = torch.zeros_like(single_image)
    bottom_len = int(width - x_bottom)
    if bottom_len > 0:
        src_end = int(min(width, x2 + bottom_len))
        avail = int(max(0, src_end - x2))
        if avail > 0:
            ct_bottom[0, :, x_bottom:x_bottom + avail, :] = ori_ct[:, x2:x2 + avail, :]

    interpolated_image = single_image + ct_upper + ct_bottom
    fake_B = _model_tensor_to_ct_array(
        interpolated_image,
        ct_window=ct_window,
        ct_intensity_mode=ct_intensity_mode,
    )

    # Build segmentation (full slice)
    mid_seg = np.zeros_like(fake_B_mask_raw_t.squeeze().cpu().numpy())
    mid_seg[x_upper:x_bottom, :] = (
            fake_B_mask_raw_t[:, :, x_upper:x_bottom, :].squeeze().cpu().numpy() * int(vert_id)
    )

    seg_upper = np.zeros_like(mid_seg)
    if x_upper > 0:
        seg_upper[:x_upper, :] = label_slice_i32[upper_src_start:x1, :]

    seg_bottom = np.zeros_like(mid_seg)
    if bottom_len > 0:
        src_end = int(min(width, x2 + bottom_len))
        avail = int(max(0, src_end - x2))
        if avail > 0:
            seg_bottom[x_bottom:x_bottom + avail, :] = label_slice_i32[x2:x2 + avail, :]

    fake_B_seg = mid_seg + seg_upper + seg_bottom

    return fake_B_seg, fake_B, height


def _run_prepared_model_batch(model: Generator, prepared_items: list[dict], batch_size: int = 1):
    """Run prepared model calls in order, batching independent slices.

    Geometry, source CT/labels, CAM handling, and postprocessing are identical
    to the single-slice path.  ContextualAttention now applies each sample's
    own mask inside the model, so different inpaint masks can safely share the
    same forward batch.
    """
    if not prepared_items:
        return []

    results = []
    batch_size = max(1, int(batch_size))

    for start in range(0, len(prepared_items), batch_size):
        batch_items = prepared_items[start:start + batch_size]
        ct_batch = torch.cat([item["ct_batch"] for item in batch_items], dim=0)
        mask_batch = torch.cat([item["mask_batch"] for item in batch_items], dim=0)
        cam_cond = torch.cat([item["cam_cond"] for item in batch_items], dim=0)
        index_ratio = torch.cat([item["index_ratio"] for item in batch_items], dim=0)
        vertebra_id = torch.cat([item["vertebra_id"] for item in batch_items], dim=0)

        with torch.inference_mode():
            _, fake_B_mask_sigmoid, _, fake_B_raw, _, _, pred_h = model(
                ct_batch,
                mask_batch,
                cam_cond,
                index_ratio,
                vertebra_id,
            )

        for i, item in enumerate(batch_items):
            results.append(_finalize_model_call(item, fake_B_mask_sigmoid[i:i + 1], fake_B_raw[i:i + 1], pred_h[i]))

    return results


def run_model(
        model: Generator,
        cam_slice: np.ndarray,
        label_slice_i32: np.ndarray,
        ct_slice_model: np.ndarray,
        ori_ct: torch.Tensor,
        vert_id: int,
        index_ratio: torch.Tensor,
        device: str,
        maxheight: int = 40,
        ignore_cam: bool = False,
        ct_window: tuple[float, float] | None = None,
        ct_intensity_mode: str = "uint8",
):
    """Run inpainting model for a single sagittal slice.

    Inputs must already be prepared:
      - label_slice_i32: int32 HxW
      - ct_slice_model: HxW CT in the selected processing value scale
      - ori_ct: float tensor 1xHxW in [-1, 1]
    """
    prepared = _prepare_model_call(
        cam_slice,
        label_slice_i32,
        ct_slice_model,
        ori_ct,
        vert_id,
        index_ratio,
        device,
        maxheight=maxheight,
        ignore_cam=ignore_cam,
        ct_window=ct_window,
        ct_intensity_mode=ct_intensity_mode,
    )
    if prepared is None:
        return None
    return _run_prepared_model_batch(model, [prepared], batch_size=1)[0]

def find_cam_path(cam_folder: str, file_name: str):
    """Return a CAM path matching file_name.

    Preference order:
      1) .nii
      2) .nii.gz

    Looks for: <stem>_0, <stem>_1, or <stem> with extensions above.
    """
    if cam_folder is None:
        return None

    stem = _split_nifti_stem(file_name)
    candidates = []
    for suffix in ("_0", "_1", ""):
        candidates.append(os.path.join(cam_folder, stem + suffix + ".nii"))
        candidates.append(os.path.join(cam_folder, stem + suffix + ".nii.gz"))

    for p in candidates:
        if os.path.exists(p):
            return p

    return None


def load_cam_volume(cam_path: str, fallback_shape):
    """Load a CAM volume; if missing, return zeros (float32)."""
    if cam_path and os.path.exists(cam_path):
        cam = nib.load(cam_path).get_fdata(dtype=np.float32)

        # Normalize to 0..255 for uint8 conversion downstream
        mx = float(np.max(cam)) if cam.size else 0.0
        if mx <= 1.5 and mx > 0:
            cam = cam * 255.0
        elif mx > 255.0:
            cam = cam / (mx + 1e-6) * 255.0

        return cam, cam_path

    return np.zeros(fallback_shape, dtype=np.float32), None


def load_split_lookup(config_path: str):
    """Load split lookup from JSON mapping split -> {vertebra_id: grade}."""
    with open(config_path, "r") as f:
        data = json.load(f)
    lookup = {}
    for split_name, items in data.items():
        if isinstance(items, dict):
            for vertebra_id in items.keys():
                lookup[str(vertebra_id)] = str(split_name)
    return lookup


def load_case_ids_for_splits(config_path: str, include_splits: set[str]) -> set[str]:
    """Load vertebra IDs from a split JSON for the requested split names."""
    with open(config_path, "r") as f:
        data = json.load(f)
    selected = {str(item).strip().lower() for item in include_splits if str(item).strip()}
    case_ids = set()
    for split_name, items in data.items():
        if str(split_name).strip().lower() not in selected:
            continue
        if isinstance(items, dict):
            case_ids.update(str(vertebra_id) for vertebra_id in items.keys())
        elif isinstance(items, list):
            case_ids.update(str(vertebra_id) for vertebra_id in items)
    return case_ids


def load_case_ids_file(path: str) -> set[str]:
    """Load one case ID per line, ignoring empty lines and comments."""
    case_ids = set()
    with open(path, "r") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            case_ids.add(text)
    return case_ids


def _parse_csv_set(value: str | None) -> set[str]:
    if value is None:
        return set()
    return {item.strip() for item in value.split(",") if item.strip()}


def _write_csv(path: str, fieldnames, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _target_label_height_difference(
    real_label_i32: np.ndarray,
    fake_label: np.ndarray,
    vert_id: int,
) -> np.ndarray:
    """Return a signed target-mask difference map for height-change review.

    Values are intentionally geometric instead of CT-intensity based so the
    pseudo-healthy height change is visible even when generated CT texture is
    similar to the source CT:
      +1 = voxel present only in the pseudo-healthy target vertebra
      -1 = voxel present only in the original target vertebra
       0 = overlap or background
    """
    real_mask = _to_int32_labels(real_label_i32) == int(vert_id)
    fake_mask = _to_int32_labels(fake_label) == int(vert_id)
    diff = np.zeros(real_mask.shape, dtype=np.int8)
    diff[np.logical_and(fake_mask, ~real_mask)] = 1
    diff[np.logical_and(real_mask, ~fake_mask)] = -1
    return diff


def _build_difference_volume(
    ct_data_f32: np.ndarray,
    output_ct_data: np.ndarray,
    label_data_i32: np.ndarray,
    output_seg_data: np.ndarray,
    vert_id: int,
    diff_mode: str,
) -> np.ndarray:
    """Build an optional one-file-per-case difference volume."""
    if diff_mode == "label_height":
        return _target_label_height_difference(label_data_i32, output_seg_data, vert_id).astype(np.float32)

    signed = output_ct_data.astype(np.float32, copy=False) - ct_data_f32.astype(np.float32, copy=False)
    if diff_mode == "ct_abs":
        return np.abs(signed).astype(np.float32, copy=False)
    if diff_mode == "ct_signed":
        return signed.astype(np.float32, copy=False)

    raise ValueError(f"Unsupported diff_mode: {diff_mode}")


def _save_nifti(path: str, data: np.ndarray, affine) -> str:
    """Save one NIfTI image and return its path for async error reporting."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


def _wait_for_save_futures(save_futures):
    """Raise any asynchronous NIfTI-save exception before reporting completion."""
    for future in as_completed(save_futures):
        future.result()
    save_futures.clear()


def process_nii_files(
        folder_path: str,
        cam_folder: str,
        model: Generator,
        output_folder: str,
        device: str,
        allow_missing_cam: bool = False,
        ignore_cam: bool = False,
        pipeline_mode: str = "NIR",
        save_gz: bool = False,
        maxheight: int = 40,
        failure_policy: str = "strict",
        debug: bool = False,
        split_lookup: dict | None = None,
        z_window_keep_ratio: float = 0.8,
        z_window_min_range_for_trim: int = 5,
        ct_window: tuple[float, float] | None = None,
        ct_intensity_mode: str = "uint8",
        diff_output_dir: str | None = None,
        diff_mode: str = "label_height",
        num_workers: int = 1,
        batch_size: int = 1,
        case_filter: set[str] | None = None,
):
    os.makedirs(os.path.join(output_folder, "CT_fake"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "label_fake"), exist_ok=True)
    if diff_output_dir is not None:
        os.makedirs(diff_output_dir, exist_ok=True)

    save_executor = ThreadPoolExecutor(max_workers=int(num_workers)) if int(num_workers) > 1 else None
    save_futures = []

    # Collect nifti files, preferring .nii over .nii.gz when both exist
    by_stem = {}
    for fn in os.listdir(folder_path):
        if fn.endswith(".nii") or fn.endswith(".nii.gz"):
            stem = _split_nifti_stem(fn)
            if stem not in by_stem or fn.endswith(".nii"):
                by_stem[stem] = fn

    per_case_rows = []
    per_slice_rows = []

    for stem in sorted(by_stem.keys()):
        if case_filter is not None and stem not in case_filter:
            continue

        file_name = by_stem[stem]
        out_name = (stem + ".nii.gz") if save_gz else file_name
        split_name = (split_lookup or {}).get(stem, "unknown")

        out_ct_path = os.path.join(output_folder, "CT_fake", out_name)
        out_seg_path = os.path.join(output_folder, "label_fake", out_name)
        out_diff_path = os.path.join(diff_output_dir, out_name) if diff_output_dir is not None else None
        main_outputs_exist = os.path.exists(out_ct_path) and os.path.exists(out_seg_path)
        diff_output_exists = (out_diff_path is not None) and os.path.exists(out_diff_path)
        if main_outputs_exist and (out_diff_path is None or diff_output_exists):
            continue

        file_path = os.path.join(folder_path, file_name)
        label_path = _derive_label_path_from_ct_path(file_path)

        if not os.path.exists(label_path):
            if label_path.endswith(".nii") and os.path.exists(label_path + ".gz"):
                label_path = label_path + ".gz"
            elif label_path.endswith(".nii.gz") and os.path.exists(label_path[:-3]):
                label_path = label_path[:-3]

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Label file not found for {file_name}. Tried: {label_path}")

        ct_nii = nib.load(file_path)
        ct_data_f32 = ct_nii.get_fdata(dtype=np.float32)
        if ct_intensity_mode == "hu_window_float":
            ct_model_vol = ct_data_f32
        else:
            ct_model_vol = _ct_to_u8(ct_data_f32, ct_window=ct_window)

        label_nii = nib.load(label_path)
        label_dtype = np.dtype(label_nii.get_data_dtype())
        label_data_i32 = _to_int32_labels(label_nii.get_fdata(dtype=np.float32))

        _patient_id, vert_id_str = stem.rsplit("_", 1)
        vert_id = int(vert_id_str)

        if main_outputs_exist and out_diff_path is not None:
            fake_ct_existing = nib.load(out_ct_path).get_fdata(dtype=np.float32)
            fake_label_existing = nib.load(out_seg_path).get_fdata(dtype=np.float32)
            diff_data = _build_difference_volume(
                ct_data_f32,
                fake_ct_existing,
                label_data_i32,
                fake_label_existing,
                vert_id,
                diff_mode,
            )
            if save_executor is None:
                _save_nifti(out_diff_path, diff_data, ct_nii.affine)
            else:
                save_futures.append(save_executor.submit(_save_nifti, out_diff_path, diff_data, ct_nii.affine))
            print(f"Existing outputs found for {file_name}; generated difference map in {out_diff_path}")
            continue

        # CAM handling
        if ignore_cam:
            cam_vol = None
        else:
            cam_path = find_cam_path(cam_folder, file_name)
            if cam_path is None and not allow_missing_cam:
                raise FileNotFoundError(
                    f"No CAM file found for {file_name}. Expected <stem>_0(.nii/.nii.gz), <stem>_1(.nii/.nii.gz), or <stem>(.nii/.nii.gz) in {cam_folder}."
                )
            cam_vol, _ = load_cam_volume(cam_path, ct_model_vol.shape)

        # Locate z-range for target vertebra
        vert_label_3d = (label_data_i32 == vert_id).astype(np.uint8)
        loc = np.where(vert_label_3d)
        if loc[0].size == 0:
            continue

        z0 = int(np.min(loc[2]))
        z1 = int(np.max(loc[2]))
        range_length = z1 - z0 + 1
        new_z0, new_z1 = _focused_z_window(
            z0,
            z1,
            keep_ratio=z_window_keep_ratio,
            min_range_for_trim=z_window_min_range_for_trim,
        )

        output_ct_data = np.zeros_like(ct_data_f32, dtype=np.float32)
        output_seg_data = np.zeros_like(label_data_i32, dtype=label_dtype)

        center_index = (new_z0 + new_z1) // 2

        last_good_seg = None
        last_good_ct = None
        total_slices = 0
        success_slices = 0
        final_fail_slices = 0
        previous_fake_fills = 0
        zero_fills = 0
        stage_fail_counts = {
            "target_stage1_fail": 0,
            "upper_fail": 0,
            "lower_fail": 0,
            "target_final_fail": 0,
        }

        if int(batch_size) > 1:
            z_values = list(range(new_z0, new_z1 + 1))
            slice_states = {}

            def _make_prepared_for_state(z, ct_slice, label_slice, stage_vert_id):
                ct_slice_model, lab_i32, ori_ct = _prepare_stage_inputs(
                    ct_slice,
                    label_slice,
                    device,
                    ct_window=ct_window,
                    ct_intensity_mode=ct_intensity_mode,
                )
                return _prepare_model_call(
                    slice_states[z]["cam_slice"],
                    lab_i32,
                    ct_slice_model,
                    ori_ct,
                    stage_vert_id,
                    slice_states[z]["index_ratio"],
                    device,
                    maxheight=maxheight,
                    ignore_cam=ignore_cam,
                    ct_window=ct_window,
                    ct_intensity_mode=ct_intensity_mode,
                )

            def _run_stage(stage_jobs, stage_zs):
                return zip(stage_zs, _run_prepared_model_batch(model, stage_jobs, batch_size=batch_size))

            for z in z_values:
                index_ratio_val = abs(z - center_index) / max(1, range_length) * 2.0
                cam_slice = None
                if (not ignore_cam) and (cam_vol is not None):
                    cam_slice = cam_vol[:, :, z]

                base_label = label_data_i32[:, :, z]
                base_ct = ct_model_vol[:, :, z]
                slice_states[z] = {
                    "cam_slice": cam_slice,
                    "index_ratio": torch.tensor([index_ratio_val], device=device, dtype=torch.float32),
                    "base_label": base_label,
                    "base_ct": base_ct,
                    "work_label": base_label,
                    "work_ct": base_ct,
                    "label_after_upper": base_label,
                    "ct_after_upper": base_ct,
                    "label_after_lower": base_label,
                    "ct_after_lower": base_ct,
                    "stage_notes": [],
                    "out": None,
                }

            if pipeline_mode == "DTR":
                target_jobs = []
                target_zs = []
                for z in z_values:
                    state = slice_states[z]
                    prepared = _make_prepared_for_state(z, state["base_ct"], state["base_label"], vert_id)
                    if prepared is None:
                        stage_fail_counts["target_final_fail"] += 1
                        state["stage_notes"].append("target_final_fail")
                    else:
                        target_zs.append(z)
                        target_jobs.append(prepared)

                for z, out in _run_stage(target_jobs, target_zs):
                    slice_states[z]["out"] = out

            else:
                if pipeline_mode == "CRR":
                    target1_jobs = []
                    target1_zs = []
                    for z in z_values:
                        state = slice_states[z]
                        prepared = _make_prepared_for_state(z, state["base_ct"], state["base_label"], vert_id)
                        if prepared is None:
                            stage_fail_counts["target_stage1_fail"] += 1
                            state["stage_notes"].append("target_stage1_fail")
                        else:
                            target1_zs.append(z)
                            target1_jobs.append(prepared)

                    for z, t1 in _run_stage(target1_jobs, target1_zs):
                        slice_states[z]["work_label"], slice_states[z]["work_ct"], _ = t1

                # Upper then lower, followed by final target.  This preserves
                # each pipeline_mode's serial stage order while batching the
                # independent same-stage model forwards across z-slices.
                upper_jobs = []
                upper_zs = []
                if int(vert_id) > 8:
                    for z in z_values:
                        state = slice_states[z]
                        state["label_after_upper"] = state["work_label"]
                        state["ct_after_upper"] = state["work_ct"]
                        upper_source_label = state["base_label"] if pipeline_mode == "NIR" else _to_int32_labels(state["label_after_upper"])
                        if np.count_nonzero(upper_source_label == (vert_id - 1)) > 200:
                            prepared = _make_prepared_for_state(z, state["ct_after_upper"], state["label_after_upper"], vert_id - 1)
                            if prepared is None:
                                stage_fail_counts["upper_fail"] += 1
                                state["stage_notes"].append("upper_fail")
                            else:
                                upper_zs.append(z)
                                upper_jobs.append(prepared)

                for z, res_u in _run_stage(upper_jobs, upper_zs):
                    slice_states[z]["label_after_upper"], slice_states[z]["ct_after_upper"], _ = res_u

                lower_jobs = []
                lower_zs = []
                if int(vert_id) < 24:
                    for z in z_values:
                        state = slice_states[z]
                        state["label_after_lower"] = state["label_after_upper"]
                        state["ct_after_lower"] = state["ct_after_upper"]
                        lower_source_label = state["base_label"] if pipeline_mode == "NIR" else _to_int32_labels(state["label_after_lower"])
                        if np.count_nonzero(lower_source_label == (vert_id + 1)) > 200:
                            prepared = _make_prepared_for_state(z, state["ct_after_lower"], state["label_after_lower"], vert_id + 1)
                            if prepared is None:
                                stage_fail_counts["lower_fail"] += 1
                                state["stage_notes"].append("lower_fail")
                            else:
                                lower_zs.append(z)
                                lower_jobs.append(prepared)

                for z, res_l in _run_stage(lower_jobs, lower_zs):
                    slice_states[z]["label_after_lower"], slice_states[z]["ct_after_lower"], _ = res_l

                target_jobs = []
                target_zs = []
                for z in z_values:
                    state = slice_states[z]
                    prepared = _make_prepared_for_state(z, state["ct_after_lower"], state["label_after_lower"], vert_id)
                    if prepared is None:
                        stage_fail_counts["target_final_fail"] += 1
                        state["stage_notes"].append("target_final_fail")
                    else:
                        target_zs.append(z)
                        target_jobs.append(prepared)

                for z, out in _run_stage(target_jobs, target_zs):
                    slice_states[z]["out"] = out

            for z in z_values:
                state = slice_states[z]
                total_slices += 1
                out = state["out"]
                stage_notes = state["stage_notes"]

                if out is None:
                    final_fail_slices += 1
                    if failure_policy == "previous_fake" and last_good_seg is not None:
                        output_seg_data[:, :, z] = last_good_seg
                        output_ct_data[:, :, z] = last_good_ct
                        action = "previous_fake"
                        previous_fake_fills += 1
                    else:
                        action = "strict_zero"
                        zero_fills += 1
                    if debug:
                        per_slice_rows.append({
                            "split": split_name, "vertebra": stem, "file": file_name, "z": int(z),
                            "status": "fail", "action": action, "stage_notes": ";".join(stage_notes),
                        })
                    continue

                fake_seg, fake_ct, _ = out
                output_seg_data[:, :, z] = _cast_seg_slice(fake_seg, label_dtype)
                output_ct_data[:, :, z] = fake_ct.astype(np.float32, copy=False)
                last_good_seg = output_seg_data[:, :, z].copy()
                last_good_ct = output_ct_data[:, :, z].copy()
                success_slices += 1
                if debug:
                    per_slice_rows.append({
                        "split": split_name, "vertebra": stem, "file": file_name, "z": int(z),
                        "status": "success", "action": "predicted", "stage_notes": ";".join(stage_notes),
                    })
        else:
            for z in range(new_z0, new_z1 + 1):
                index_ratio_val = abs(z - center_index) / max(1, range_length) * 2.0
                index_ratio = torch.tensor([index_ratio_val], device=device, dtype=torch.float32)

                cam_slice = None
                if (not ignore_cam) and (cam_vol is not None):
                    cam_slice = cam_vol[:, :, z]

                base_label = label_data_i32[:, :, z]
                base_ct = ct_model_vol[:, :, z]
                stage_notes = []

                # Pipeline mode controls
                if pipeline_mode == "DTR":
                    ct_u8, lab_i32, ori_ct = _prepare_stage_inputs(base_ct, base_label, device, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    out = run_model(model, cam_slice, lab_i32, ct_u8, ori_ct, vert_id, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    if out is None:
                        stage_fail_counts["target_final_fail"] += 1
                        stage_notes.append("target_final_fail")

                elif pipeline_mode == "CRR":
                    ct_u8_0, lab_i32_0, ori_ct_0 = _prepare_stage_inputs(base_ct, base_label, device, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    t1 = run_model(model, cam_slice, lab_i32_0, ct_u8_0, ori_ct_0, vert_id, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    if t1 is None:
                        stage_fail_counts["target_stage1_fail"] += 1
                        stage_notes.append("target_stage1_fail")
                        work_label, work_ct = base_label, base_ct
                    else:
                        work_label, work_ct, _ = t1

                    # Upper then lower on T1 slice
                    label_after_upper, ct_after_upper = work_label, work_ct
                    if int(vert_id) > 8 and np.count_nonzero(_to_int32_labels(label_after_upper) == (vert_id - 1)) > 200:
                        ct_u8_u, lab_i32_u, ori_ct_u = _prepare_stage_inputs(
                            ct_after_upper,
                            label_after_upper,
                            device,
                            ct_window=ct_window,
                            ct_intensity_mode=ct_intensity_mode,
                        )
                        res_u = run_model(model, cam_slice, lab_i32_u, ct_u8_u, ori_ct_u, vert_id - 1, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                        if res_u is not None:
                            label_after_upper, ct_after_upper, _ = res_u
                        else:
                            stage_fail_counts["upper_fail"] += 1
                            stage_notes.append("upper_fail")

                    label_after_lower, ct_after_lower = label_after_upper, ct_after_upper
                    if int(vert_id) < 24 and np.count_nonzero(_to_int32_labels(label_after_lower) == (vert_id + 1)) > 200:
                        ct_u8_l, lab_i32_l, ori_ct_l = _prepare_stage_inputs(
                            ct_after_lower,
                            label_after_lower,
                            device,
                            ct_window=ct_window,
                            ct_intensity_mode=ct_intensity_mode,
                        )
                        res_l = run_model(model, cam_slice, lab_i32_l, ct_u8_l, ori_ct_l, vert_id + 1, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                        if res_l is not None:
                            label_after_lower, ct_after_lower, _ = res_l
                        else:
                            stage_fail_counts["lower_fail"] += 1
                            stage_notes.append("lower_fail")

                    ct_u8_t2, lab_i32_t2, ori_ct_t2 = _prepare_stage_inputs(
                        ct_after_lower,
                        label_after_lower,
                        device,
                        ct_window=ct_window,
                        ct_intensity_mode=ct_intensity_mode,
                    )
                    out = run_model(model, cam_slice, lab_i32_t2, ct_u8_t2, ori_ct_t2, vert_id, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    if out is None:
                        stage_fail_counts["target_final_fail"] += 1
                        stage_notes.append("target_final_fail")

                else:
                    # Default: upper -> lower -> target
                    label_after_upper, ct_after_upper = base_label, base_ct
                    if int(vert_id) > 8 and np.count_nonzero(base_label == (vert_id - 1)) > 200:
                        ct_u8_u, lab_i32_u, ori_ct_u = _prepare_stage_inputs(
                            ct_after_upper,
                            label_after_upper,
                            device,
                            ct_window=ct_window,
                            ct_intensity_mode=ct_intensity_mode,
                        )
                        res_u = run_model(model, cam_slice, lab_i32_u, ct_u8_u, ori_ct_u, vert_id - 1, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                        if res_u is not None:
                            label_after_upper, ct_after_upper, _ = res_u
                        else:
                            stage_fail_counts["upper_fail"] += 1
                            stage_notes.append("upper_fail")

                    label_after_lower, ct_after_lower = label_after_upper, ct_after_upper
                    if int(vert_id) < 24 and np.count_nonzero(base_label == (vert_id + 1)) > 200:
                        ct_u8_l, lab_i32_l, ori_ct_l = _prepare_stage_inputs(
                            ct_after_lower,
                            label_after_lower,
                            device,
                            ct_window=ct_window,
                            ct_intensity_mode=ct_intensity_mode,
                        )
                        res_l = run_model(model, cam_slice, lab_i32_l, ct_u8_l, ori_ct_l, vert_id + 1, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                        if res_l is not None:
                            label_after_lower, ct_after_lower, _ = res_l
                        else:
                            stage_fail_counts["lower_fail"] += 1
                            stage_notes.append("lower_fail")

                    ct_u8_t, lab_i32_t, ori_ct_t = _prepare_stage_inputs(
                        ct_after_lower,
                        label_after_lower,
                        device,
                        ct_window=ct_window,
                        ct_intensity_mode=ct_intensity_mode,
                    )
                    out = run_model(model, cam_slice, lab_i32_t, ct_u8_t, ori_ct_t, vert_id, index_ratio, device, maxheight=maxheight, ignore_cam=ignore_cam, ct_window=ct_window, ct_intensity_mode=ct_intensity_mode)
                    if out is None:
                        stage_fail_counts["target_final_fail"] += 1
                        stage_notes.append("target_final_fail")

                total_slices += 1

                if out is None:
                    final_fail_slices += 1
                    if failure_policy == "previous_fake" and last_good_seg is not None:
                        output_seg_data[:, :, z] = last_good_seg
                        output_ct_data[:, :, z] = last_good_ct
                        action = "previous_fake"
                        previous_fake_fills += 1
                    else:
                        action = "strict_zero"
                        zero_fills += 1
                    if debug:
                        per_slice_rows.append({
                            "split": split_name, "vertebra": stem, "file": file_name, "z": int(z),
                            "status": "fail", "action": action, "stage_notes": ";".join(stage_notes),
                        })
                    continue

                fake_seg, fake_ct, _ = out
                output_seg_data[:, :, z] = _cast_seg_slice(fake_seg, label_dtype)
                output_ct_data[:, :, z] = fake_ct.astype(np.float32, copy=False)
                last_good_seg = output_seg_data[:, :, z].copy()
                last_good_ct = output_ct_data[:, :, z].copy()
                success_slices += 1
                if debug:
                    per_slice_rows.append({
                        "split": split_name, "vertebra": stem, "file": file_name, "z": int(z),
                        "status": "success", "action": "predicted", "stage_notes": ";".join(stage_notes),
                    })

        if save_executor is None:
            _save_nifti(out_ct_path, output_ct_data, ct_nii.affine)
            _save_nifti(out_seg_path, output_seg_data, ct_nii.affine)
        else:
            save_futures.append(save_executor.submit(_save_nifti, out_ct_path, output_ct_data, ct_nii.affine))
            save_futures.append(save_executor.submit(_save_nifti, out_seg_path, output_seg_data, ct_nii.affine))

        if out_diff_path is not None:
            diff_data = _build_difference_volume(
                ct_data_f32,
                output_ct_data,
                label_data_i32,
                output_seg_data,
                vert_id,
                diff_mode,
            )
            if save_executor is None:
                _save_nifti(out_diff_path, diff_data, ct_nii.affine)
            else:
                save_futures.append(save_executor.submit(_save_nifti, out_diff_path, diff_data, ct_nii.affine))

        print(f"Now {file_name} has been generated in {output_folder} [SUMMARY] {file_name}: success={success_slices}/{total_slices}, final_fail={final_fail_slices}, previous_fake={previous_fake_fills}, strict_zero={zero_fills}")
        if save_executor is not None and len(save_futures) >= max(4, int(num_workers) * 4):
            _wait_for_save_futures(save_futures)

        if debug:
            per_case_rows.append({
                "split": split_name,
                "vertebra": stem,
                "file": file_name,
                "pipeline_mode": pipeline_mode,
                "failure_policy": failure_policy,
                "total_slices": total_slices,
                "success_slices": success_slices,
                "final_fail_slices": final_fail_slices,
                "previous_fake_fills": previous_fake_fills,
                "strict_zero_slices": zero_fills,
                "target_stage1_fail": stage_fail_counts["target_stage1_fail"],
                "upper_fail": stage_fail_counts["upper_fail"],
                "lower_fail": stage_fail_counts["lower_fail"],
                "target_final_fail": stage_fail_counts["target_final_fail"],
            })

    if save_executor is not None:
        _wait_for_save_futures(save_futures)
        save_executor.shutdown()

    if debug:
        reports_dir = os.path.join(output_folder, "REPORTS")
        os.makedirs(reports_dir, exist_ok=True)
        _write_csv(
            os.path.join(reports_dir, "per_case_summary.csv"),
            ["split","vertebra","file","pipeline_mode","failure_policy","total_slices","success_slices","final_fail_slices","previous_fake_fills","strict_zero_slices","target_stage1_fail","upper_fail","lower_fail","target_final_fail"],
            per_case_rows,
        )
        _write_csv(
            os.path.join(reports_dir, "per_slice_summary.csv"),
            ["split","vertebra","file","z","status","action","stage_notes"],
            per_slice_rows,
        )
        if per_case_rows:
            split_summary = {}
            for row in per_case_rows:
                key = row["split"]
                d = split_summary.setdefault(key, {
                    "split": key, "n_cases": 0, "total_slices": 0, "success_slices": 0,
                    "final_fail_slices": 0, "previous_fake_fills": 0, "strict_zero_slices": 0,
                    "cases_with_any_fail": 0,
                })
                d["n_cases"] += 1
                d["total_slices"] += int(row["total_slices"])
                d["success_slices"] += int(row["success_slices"])
                d["final_fail_slices"] += int(row["final_fail_slices"])
                d["previous_fake_fills"] += int(row["previous_fake_fills"])
                d["strict_zero_slices"] += int(row["strict_zero_slices"])
                if int(row["final_fail_slices"]) > 0:
                    d["cases_with_any_fail"] += 1
            _write_csv(
                os.path.join(reports_dir, "split_summary.csv"),
                ["split","n_cases","total_slices","success_slices","final_fail_slices","previous_fake_fills","strict_zero_slices","cases_with_any_fail"],
                list(split_summary.values()),
            )



def main():
    parser = argparse.ArgumentParser(description="3D sagittal inference with optional leakage-control modes")
    parser.add_argument(
        "--model_path",
        required=True,
        help="Path to the trained generator checkpoint (latest_net_G.pth)",
    )
    parser.add_argument(
        "--input_ct",
        default="./datasets/raw/straightened_noEdit_1mm_final/CT",
        help="Folder containing straightened CT volumes (.nii preferred, fallback .nii.gz)",
    )
    parser.add_argument(
        "--output_dir",
        default="OUTPUT_LOGS2",
        help="Output directory where CT_fake/ and label_fake/ will be written",
    )
    parser.add_argument("--device", default="cuda:0", help="Device, e.g. cuda:0 or cpu")
    parser.add_argument(
        "--ngf",
        type=int,
        default=32,
        help="Base number of generator filters (must match training)",
    )
    parser.add_argument(
        "--level_aware",
        action="store_true",
        help="Load a level-aware generator and condition each generated vertebra on its label ID.",
    )
    parser.add_argument(
        "--level_embed_dim",
        type=int,
        default=16,
        help="Embedding dimension used by --level_aware checkpoints.",
    )
    parser.add_argument(
        "--max_vertebra_id",
        type=int,
        default=64,
        help="Maximum vertebra ID index used by --level_aware checkpoints.",
    )
    parser.add_argument(
        "--cam_folder",
        default=None,
        help="Folder containing CAM heatmaps (.nii preferred, fallback .nii.gz). Required unless --ignore_cam is set.",
    )
    parser.add_argument(
        "--allow_missing_cam",
        action="store_true",
        help="If a CAM file is missing, use a zero CAM volume (CAM will be active everywhere).",
    )
    parser.add_argument(
        "--ignore_cam",
        action="store_true",
        help="Ignore CAM effect completely.",
    )

    parser.add_argument(
        "--pipeline_mode",
        choices=["two_stage", "only_target", "target_first", "NIR", "DTR", "CRR"],
        default="NIR",
        help=(
            "Inference pipeline mode. "
            "NIR (Neighbor-First Iterative Restoration / two_stage, default). "
            "DTR (Direct Target Restoration / only_target). "
            "CRR (Context-Refined Restoration / target_first)."
        ),
    )

    # Backward-compatible alias
    parser.add_argument(
        "--only_target",
        action="store_true",
        help="Alias for --pipeline_mode only_target (kept for backward compatibility).",
    )

    parser.add_argument(
        "--save_gz",
        action="store_true",
        help="Save outputs as .nii.gz regardless of input extension.",
    )
    
    parser.add_argument(
        "--maxheight",
        type=int,
        default=40,
        help="Maximum height for band context window (must match training value)",
    )
    parser.add_argument(
        "--failure_policy",
        choices=["strict", "previous_fake"],
        default="strict",
        help="How to handle final failed slices: strict keeps them zero, previous_fake copies only the previous successful fake slice.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write per-case, per-slice, and split summary reports under <output_dir>/REPORTS.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional split JSON to populate split summary reports.",
    )
    parser.add_argument(
        "--include_splits",
        default=None,
        help=(
            "Optional comma-separated split names to process from --config, e.g. test or test,val. "
            "When omitted, all CT files in --input_ct are eligible."
        ),
    )
    parser.add_argument(
        "--case_ids_file",
        default=None,
        help="Optional text file with one vertebra/case ID per line to process.",
    )
    parser.add_argument(
        "--z_window_keep_ratio",
        type=float,
        default=0.8,
        help=(
            "Fraction of vertebra z-range kept around center during per-case processing. "
            "Use 1.0 to keep full z-range."
        ),
    )
    parser.add_argument(
        "--z_window_min_range_for_trim",
        type=int,
        default=5,
        help=(
            "Minimum z-range length required before applying center trimming. "
            "Shorter ranges keep full [z0, z1]."
        ),
    )
    parser.add_argument(
        "--ct_window_min",
        type=float,
        default=None,
        help=(
            "Optional lower bound of fixed CT window used before CT intensity scaling. "
            "Must be set together with --ct_window_max."
        ),
    )
    parser.add_argument(
        "--ct_window_max",
        type=float,
        default=None,
        help=(
            "Optional upper bound of fixed CT window used before CT intensity scaling. "
            "Must be set together with --ct_window_min."
        ),
    )
    parser.add_argument(
        "--ct_intensity_mode",
        choices=["uint8", "hu_window_float"],
        default="uint8",
        help=(
            "CT tensor preparation. uint8 preserves legacy behavior: clip/window, cast to uint8, "
            "then normalize to [-1, 1]. hu_window_float clips raw HU to the fixed CT window and "
            "normalizes float32 directly to [-1, 1] without 8-bit quantization; generated CT_fake "
            "volumes are written back in HU units."
        ),
    )
    parser.add_argument(
        "--diff_output_dir",
        default=None,
        help=(
            "Optional folder for one additional same-named NIfTI per case. By default, no "
            "difference maps are written and CT_fake/label_fake behavior is unchanged."
        ),
    )
    parser.add_argument(
        "--diff_mode",
        choices=["label_height", "ct_signed", "ct_abs"],
        default="label_height",
        help=(
            "Difference-map content when --diff_output_dir is set. label_height writes a signed "
            "target-label geometry map (+1 pseudo-healthy only, -1 original only) to make height "
            "changes clear; ct_signed writes CT_fake - CT; ct_abs writes abs(CT_fake - CT)."
        ),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help=(
            "Number of background NIfTI save workers. Values >1 also set the default "
            "inference batch size when --batch_size is omitted, matching the common expectation "
            "that this option speeds inference."
        ),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help=(
            "Optional model-forward batch size for all pipeline modes. If omitted, "
            "uses --num_workers. ContextualAttention applies a separate mask per sample, so "
            "different masks can be batched safely; set 1 to force the original serial forward path."
        ),
    )

    args = parser.parse_args()

    pipeline_mode = args.pipeline_mode
    if args.only_target:
        pipeline_mode = "DTR"
    mapping = {
        "only_target": "DTR",
        "two_stage": "NIR",
        "target_first": "CRR",
        "DTR": "DTR",
        "NIR": "NIR",
        "CRR": "CRR"
    }
    pipeline_mode = mapping.get(pipeline_mode, "NIR")

    if (not args.ignore_cam) and (args.cam_folder is None):
        parser.error("--cam_folder is required unless --ignore_cam is set")
    if not (0.0 < float(args.z_window_keep_ratio) <= 1.0):
        parser.error("--z_window_keep_ratio must be in (0, 1]")
    if int(args.z_window_min_range_for_trim) < 1:
        parser.error("--z_window_min_range_for_trim must be >= 1")
    if (args.ct_window_min is None) != (args.ct_window_max is None):
        parser.error("--ct_window_min and --ct_window_max must be set together")
    if (args.ct_window_min is not None) and (float(args.ct_window_max) <= float(args.ct_window_min)):
        parser.error("--ct_window_max must be greater than --ct_window_min")
    if args.ct_intensity_mode == "hu_window_float" and args.ct_window_min is None:
        parser.error("--ct_intensity_mode hu_window_float requires --ct_window_min and --ct_window_max")
    if int(args.num_workers) < 1:
        parser.error("--num_workers must be >= 1")
    if args.include_splits and not args.config:
        parser.error("--include_splits requires --config")
    effective_batch_size = int(args.batch_size) if args.batch_size is not None else int(args.num_workers)
    if effective_batch_size < 1:
        parser.error("--batch_size must be >= 1")

    os.makedirs(os.path.join(args.output_dir, "CT_fake"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "label_fake"), exist_ok=True)

    split_lookup = load_split_lookup(args.config) if args.config else None
    case_filter = None
    if args.include_splits:
        case_filter = load_case_ids_for_splits(args.config, _parse_csv_set(args.include_splits))
    if args.case_ids_file:
        from_file = load_case_ids_file(args.case_ids_file)
        case_filter = from_file if case_filter is None else case_filter.intersection(from_file)
    if case_filter is not None:
        print(f"Case filter active: {len(case_filter)} case IDs selected.")

    netG_params = {
        "input_dim": 1,
        "ngf": args.ngf,
        "level_aware": bool(args.level_aware),
        "level_embed_dim": int(args.level_embed_dim),
        "max_vertebra_id": int(args.max_vertebra_id),
    }
    model = load_model(args.model_path, netG_params, args.device)
    ct_window = (
        (float(args.ct_window_min), float(args.ct_window_max))
        if (args.ct_window_min is not None and args.ct_window_max is not None)
        else None
    )
    if args.ct_intensity_mode == "hu_window_float":
        print(
            "CT intensity policy: fixed window "
            f"[{ct_window[0]}, {ct_window[1]}] normalized as float32 HU to [-1, 1]; CT_fake written in HU units."
        )
    elif ct_window is None:
        print("CT intensity policy: clip to [0, 255] before uint8 conversion.")
    else:
        print(f"CT intensity policy: fixed window [{ct_window[0]}, {ct_window[1]}] mapped to [0, 255].")
    if effective_batch_size > 1:
        print(
            f"Inference batching: requested batch_size={effective_batch_size}. "
            "Different masks are batched safely because ContextualAttention applies masks per sample."
        )

    process_nii_files(
        folder_path=args.input_ct,
        cam_folder=args.cam_folder,
        model=model,
        output_folder=args.output_dir,
        device=args.device,
        allow_missing_cam=args.allow_missing_cam,
        ignore_cam=args.ignore_cam,
        pipeline_mode=pipeline_mode,
        save_gz=args.save_gz,
        maxheight=args.maxheight,
        failure_policy=args.failure_policy,
        debug=args.debug,
        split_lookup=split_lookup,
        z_window_keep_ratio=args.z_window_keep_ratio,
        z_window_min_range_for_trim=args.z_window_min_range_for_trim,
        ct_window=ct_window,
        ct_intensity_mode=args.ct_intensity_mode,
        diff_output_dir=args.diff_output_dir,
        diff_mode=args.diff_mode,
        num_workers=args.num_workers,
        batch_size=effective_batch_size,
        case_filter=case_filter,
    )


if __name__ == "__main__":
    main()
