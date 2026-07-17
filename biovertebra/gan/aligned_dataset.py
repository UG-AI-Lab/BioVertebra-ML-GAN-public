import os
import json
import logging
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from scipy.ndimage import label as cc_label

from biovertebra.gan.base_dataset import BaseDataset

logger = logging.getLogger(__name__)


def remove_small_connected_components(input_array: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components smaller than min_size from a 2D binary array.

    The input array is modified in-place and returned.
    """
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, ncomponents = cc_label(input_array, structure)

    for i in range(1, ncomponents + 1):
        if np.sum(labeled == i) < min_size:
            input_array[labeled == i] = 0

    return input_array


class AlignedDataset(BaseDataset):
    """Strict paired dataset for pix2pix training.

    Research-grade design:
    - Training must never silently skip samples.
    - The train/val/test split must be frozen before training starts.
    - This dataset assumes `opt.grade_json` already points to a cleaned split
      produced by the offline QC script.

    Geometry:
    - x2 is inclusive.
    - height is x2 - x1.
    - B is constructed with the same top/bottom copy rule as the legacy pipeline.

    Notes:
    - `normal_max_grade` defaults to 0, matching the stated label semantics:
      0=normal, 1..3=fracture.
    - If you must reproduce an older experiment that used <=1 as "normal",
      set `opt.normal_max_grade = 1` before dataset construction.
    """

    _MIN_PIXELS_IN_SLICE = 50
    _MIN_COMPONENT_SIZE = 50
    _MAX_ATTEMPTS = 100
    _MAXHEIGHT = 40

    def __init__(self, opt):
        super().__init__(opt)

        grade_json = getattr(opt, "grade_json", None)
        if not grade_json:
            raise ValueError("opt.grade_json must point to a cleaned split JSON file.")
        if not os.path.exists(grade_json):
            raise FileNotFoundError(f"grade_json not found: {grade_json}")

        self.normal_min_grade = int(getattr(opt, "normal_min_grade", 0))
        self.normal_max_grade = int(getattr(opt, "normal_max_grade", 0))
        self.grade_json = grade_json

        with open(self.grade_json, "r", encoding="utf-8") as f:
            vertebra_set = json.load(f)

        if opt.phase not in vertebra_set:
            if len(vertebra_set) == 1:
                fallback_phase = list(vertebra_set.keys())[0]
                logger.warning(f"Phase '{opt.phase}' not found in split JSON. Falling back to available phase: '{fallback_phase}'")
                opt.phase = fallback_phase
            else:
                raise KeyError(f"Phase '{opt.phase}' not found in {self.grade_json}. "
                               f"Available keys: {list(vertebra_set.keys())}")

        self.normal_vert_list: List[str] = []
        self.abnormal_vert_list: List[str] = []
        self.normal_vert_dict: Dict[str, List[str]] = {}
        self.abnormal_vert_dict: Dict[str, List[str]] = {}

        for patient_vert_id, grade in vertebra_set[opt.phase].items():
            patient_id, vert_id = patient_vert_id.rsplit("_", 1)
            grade_int = int(grade)
            if self.normal_min_grade <= grade_int <= self.normal_max_grade:
                self.normal_vert_list.append(patient_vert_id)
                self.normal_vert_dict.setdefault(patient_id, []).append(vert_id)
            else:
                self.abnormal_vert_list.append(patient_vert_id)
                self.abnormal_vert_dict.setdefault(patient_id, []).append(vert_id)

        self.normal_vert_int_dict: Dict[str, List[int]] = {
            pid: [int(v) for v in verts] for pid, verts in self.normal_vert_dict.items()
        }

        if opt.vert_class == "normal":
            self.vertebra_id = np.array(self.normal_vert_list)
        elif opt.vert_class == "abnormal":
            self.vertebra_id = np.array(self.abnormal_vert_list)
        else:
            raise ValueError("opt.vert_class must be 'normal' or 'abnormal'.")

        self.dir_AB = opt.dataroot
        self._validated_slice_hw: Optional[Tuple[int, int]] = None

        if self.opt.load_size < self.opt.crop_size:
            raise ValueError("load_size must be >= crop_size")

        self.input_nc = self.opt.output_nc if self.opt.direction == "BtoA" else self.opt.input_nc
        self.output_nc = self.opt.input_nc if self.opt.direction == "BtoA" else self.opt.output_nc

        self._A_transform = transforms.Compose(
            [
                transforms.Grayscale(1),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        self._mask_transform = transforms.Compose([transforms.ToTensor()])

        self._zrange_cache: Dict[str, Tuple[int, int]] = {}
        self._z_window_keep_ratio = float(getattr(opt, "z_window_keep_ratio", 0.8))
        if not (0.0 < self._z_window_keep_ratio <= 1.0):
            raise ValueError(
                f"z_window_keep_ratio must be in (0, 1], got {self._z_window_keep_ratio}"
            )
        self._z_window_min_range_for_trim = int(getattr(opt, "z_window_min_range_for_trim", 5))
        if self._z_window_min_range_for_trim < 1:
            raise ValueError(
                f"z_window_min_range_for_trim must be >= 1, got {self._z_window_min_range_for_trim}"
            )
        ct_window_min = getattr(opt, "ct_window_min", None)
        ct_window_max = getattr(opt, "ct_window_max", None)
        if (ct_window_min is None) != (ct_window_max is None):
            raise ValueError("ct_window_min and ct_window_max must be set together.")
        if (ct_window_min is not None) and (float(ct_window_max) <= float(ct_window_min)):
            raise ValueError("ct_window_max must be greater than ct_window_min.")
        self._ct_window: Optional[Tuple[float, float]] = (
            (float(ct_window_min), float(ct_window_max))
            if (ct_window_min is not None and ct_window_max is not None)
            else None
        )
        self._ct_intensity_mode = str(getattr(opt, "ct_intensity_mode", "uint8"))
        if self._ct_intensity_mode not in {"uint8", "hu_window_float"}:
            raise ValueError(
                "ct_intensity_mode must be 'uint8' or 'hu_window_float', "
                f"got {self._ct_intensity_mode!r}"
            )
        if self._ct_intensity_mode == "hu_window_float" and self._ct_window is None:
            raise ValueError("ct_intensity_mode='hu_window_float' requires ct_window_min and ct_window_max.")

        if getattr(opt, "validate_shapes", True):
            self._validate_selected_sample_shapes()
        else:
            logger.warning(
                "Shape validation is disabled (--no_validate_shapes). "
                "Mismatched CT/label geometry may fail later during loading/training."
            )

        logger.info(
            "AlignedDataset initialized: phase=%s vert_class=%s samples=%d normal_max_grade=%d grade_json=%s slice_hw=%s",
            opt.phase,
            opt.vert_class,
            len(self.vertebra_id),
            self.normal_max_grade,
            self.grade_json,
            self._validated_slice_hw,
        )
        logger.info(
            "z-window policy: keep_ratio=%.3f min_range_for_trim=%d",
            self._z_window_keep_ratio,
            self._z_window_min_range_for_trim,
        )
        if self._ct_intensity_mode == "hu_window_float":
            logger.info(
                "CT intensity policy: fixed window [%.1f, %.1f] -> float32 normalized to [-1, 1] without uint8 quantization.",
                self._ct_window[0],
                self._ct_window[1],
            )
        elif self._ct_window is None:
            logger.info("CT intensity policy: clip to [0, 255] before uint8 conversion.")
        else:
            logger.info(
                "CT intensity policy: fixed window [%.1f, %.1f] -> mapped to [0, 255].",
                self._ct_window[0],
                self._ct_window[1],
            )

    @staticmethod
    def numpy_to_pil(img_np: np.ndarray) -> Image.Image:
        if img_np.dtype != np.uint8:
            raise ValueError(f"NumPy array should have uint8 dtype, got {img_np.dtype}")
        return Image.fromarray(img_np)

    def _resolve_nifti_path(self, folder: str, stem: str) -> str:
        """Prefer .nii and fall back to .nii.gz."""
        p_nii = os.path.join(folder, stem + ".nii")
        if os.path.exists(p_nii):
            return p_nii
        p_gz = os.path.join(folder, stem + ".nii.gz")
        if os.path.exists(p_gz):
            return p_gz
        raise FileNotFoundError(f"Could not find NIfTI for {stem} in {folder} (.nii or .nii.gz).")

    @staticmethod
    def _slice2d(img: nib.Nifti1Image, k: int) -> np.ndarray:
        return np.asanyarray(img.dataobj[:, :, k])

    def _ct_to_u8(self, img: np.ndarray) -> np.ndarray:
        """Convert CT intensities to uint8 with explicit clipping."""
        x = np.asarray(img, dtype=np.float32)
        if self._ct_window is not None:
            wmin, wmax = self._ct_window
            x = np.clip(x, wmin, wmax)
            x = (x - wmin) / max(wmax - wmin, 1e-6) * 255.0
        else:
            x = np.clip(x, 0.0, 255.0)
        return x.astype(np.uint8, copy=False)

    def _ct_to_float_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert raw HU to 1xHxW float32 tensor normalized to [-1, 1]."""
        if self._ct_window is None:
            raise ValueError("Float HU mode requires a fixed CT window.")
        wmin, wmax = self._ct_window
        x = np.asarray(img, dtype=np.float32)
        x = np.clip(x, wmin, wmax)
        x = (x - wmin) / max(wmax - wmin, 1e-6)
        x = x * 2.0 - 1.0
        return torch.from_numpy(x[None, ...]).float()

    def _validate_selected_sample_shapes(self) -> None:
        expected_hw: Optional[Tuple[int, int]] = None

        for sample_id in map(str, self.vertebra_id):
            ct_path = self._resolve_nifti_path(os.path.join(self.dir_AB, "CT"), sample_id)
            label_path = self._resolve_nifti_path(os.path.join(self.dir_AB, "label"), sample_id)

            ct_img = nib.load(ct_path)
            label_img = nib.load(label_path)

            ct_shape = tuple(int(v) for v in ct_img.shape)
            label_shape = tuple(int(v) for v in label_img.shape)

            if len(ct_shape) != 3 or len(label_shape) != 3:
                raise ValueError(
                    f"Expected 3D NIfTI volumes for sample {sample_id}, got CT {ct_shape} and label {label_shape}."
                )
            if ct_shape != label_shape:
                raise ValueError(
                    f"CT/label shape mismatch for sample {sample_id}: CT {ct_shape} vs label {label_shape}."
                )

            current_hw = (ct_shape[0], ct_shape[1])
            if expected_hw is None:
                expected_hw = current_hw
            elif current_hw != expected_hw:
                raise ValueError(
                    "All training samples must share the same sagittal slice HxW for native-size training. "
                    f"Expected {expected_hw}, found {current_hw} in sample {sample_id}."
                )

        self._validated_slice_hw = expected_hw

    def _find_z_range_for_label(self, label_img: nib.Nifti1Image, vert_id: int) -> Tuple[int, int]:
        depth = int(label_img.shape[2])
        z0 = None
        z1 = None

        for k in range(depth):
            sl = self._slice2d(label_img, k)
            if np.any(sl == vert_id):
                if z0 is None:
                    z0 = k
                z1 = k

        if z0 is None or z1 is None:
            raise ValueError(f"Target vertebra label {vert_id} not found in any sagittal slice.")

        return int(z0), int(z1)

    def _get_cached_z_range(self, sample_id: str, label_img: nib.Nifti1Image, vert_id: int) -> Tuple[int, int]:
        cached = self._zrange_cache.get(sample_id)
        if cached is not None:
            return cached
        z0, z1 = self._find_z_range_for_label(label_img, vert_id)
        self._zrange_cache[sample_id] = (z0, z1)
        return z0, z1

    def _focused_z_window(self, z0: int, z1: int) -> Tuple[int, int]:
        """Return a robust center-focused z-window.

        Legacy behavior keeps the central 80% of slices. For short ranges, keep
        the full range to avoid collapsing to an unstable single-point window.
        """
        if z1 < z0:
            raise ValueError(f"Invalid z-range: z0={z0}, z1={z1}")

        range_length = z1 - z0 + 1
        if range_length < self._z_window_min_range_for_trim:
            return int(z0), int(z1)

        new_range_length = max(1, int(range_length * self._z_window_keep_ratio))
        new_z0 = int(z0 + (range_length - new_range_length) // 2)
        new_z1 = int(new_z0 + new_range_length - 1)
        return max(z0, new_z0), min(z1, new_z1)

    def get_weighted_random_slice(self, z0: int, z1: int) -> Tuple[int, float]:
        if z1 < z0:
            raise ValueError(f"Invalid z-range: z0={z0}, z1={z1}")
        range_length = z1 - z0 + 1
        new_z0, new_z1 = self._focused_z_window(z0, z1)

        center_index = (new_z0 + new_z1) // 2

        # Preserve legacy behavior.
        span = max(1, new_z1 - new_z0)
        weights = [1 - abs(i - center_index) / span for i in range(new_z0, new_z1 + 1)]
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]

        random_index = np.random.choice(range(new_z0, new_z1 + 1), p=normalized_weights)
        index_ratio = abs(random_index - center_index) / max(1, range_length) * 2
        return int(random_index), float(index_ratio)

    def get_valid_slice(
        self,
        label_img: nib.Nifti1Image,
        vert_id: int,
        z0: int,
        z1: int,
        maxheight: int,
    ) -> Tuple[int, float, int, int, np.ndarray]:
        """Find a valid slice using the same acceptance rule as the legacy code."""
        attempts = 0
        while attempts < self._MAX_ATTEMPTS:
            slice_index, index_ratio = self.get_weighted_random_slice(z0, z1)

            label_slice = self._slice2d(label_img, slice_index)
            raw_slice = (label_slice == vert_id).astype(np.float64, copy=False)

            if np.sum(raw_slice) <= self._MIN_PIXELS_IN_SLICE:
                attempts += 1
                continue

            cleaned_slice = remove_small_connected_components(raw_slice.copy(), self._MIN_COMPONENT_SIZE)

            if np.sum(cleaned_slice) > self._MIN_PIXELS_IN_SLICE:
                coords = np.argwhere(cleaned_slice)
                x1, x2 = int(coords[:, 0].min()), int(coords[:, 0].max())
                if x2 - x1 < maxheight:
                    return slice_index, index_ratio, x1, x2, cleaned_slice

            attempts += 1

        raise ValueError(
            f"Failed to find a valid slice after {self._MAX_ATTEMPTS} attempts "
            f"(vert_id={vert_id}, z0={z0}, z1={z1}, maxheight={maxheight})."
        )

    def __getitem__(self, index: int):
        sample_id = str(self.vertebra_id[index])
        patient_id, vert_id_str = sample_id.rsplit("_", 1)
        vert_id = int(vert_id_str)

        normal_ids = self.normal_vert_int_dict.get(patient_id, [])

        ct_path = self._resolve_nifti_path(os.path.join(self.dir_AB, "CT"), sample_id)
        label_path = self._resolve_nifti_path(os.path.join(self.dir_AB, "label"), sample_id)

        ct_img = nib.load(ct_path)
        label_img = nib.load(label_path)

        z0, z1 = self._get_cached_z_range(sample_id, label_img, vert_id)

        maxheight = self._MAXHEIGHT
        slice_idx, slice_ratio, x1, x2, cleaned_slice = self.get_valid_slice(label_img, vert_id, z0, z1, maxheight)

        ct_slice = self._slice2d(ct_img, slice_idx).astype(np.float64, copy=False)
        label_slice = self._slice2d(label_img, slice_idx)

        width, _length = cleaned_slice.shape
        height = x2 - x1

        mask_x = (x1 + x2) // 2
        h2 = maxheight

        if mask_x <= h2 // 2:
            min_x = 0
            max_x = min_x + h2
        elif width - mask_x <= h2 / 2:
            max_x = width
            min_x = max_x - h2
        else:
            min_x = mask_x - h2 // 2
            max_x = min_x + h2

        mask_slice = np.zeros_like(cleaned_slice, dtype=np.float64)
        mask_slice[min_x:max_x] = 255.0

        # Legacy-consistent B construction:
        # - top: rows [x1-min_x : x1)
        # - bottom: rows [x2 : x2 + width-max_x)
        ct_data_slice = np.zeros_like(mask_slice, dtype=np.float64)
        ct_data_slice[:min_x, :] = ct_slice[(x1 - min_x): x1, :]
        ct_data_slice[max_x:, :] = ct_slice[x2: x2 + (width - max_x), :]

        normal_source_slice = np.zeros_like(mask_slice, dtype=np.float64)
        if normal_ids:
            normal_source_slice[np.isin(label_slice, normal_ids)] = 255.0

        normal_vert_label_slice = np.zeros_like(mask_slice, dtype=np.float64)
        normal_vert_label_slice[:min_x, :] = normal_source_slice[(x1 - min_x): x1, :]
        normal_vert_label_slice[max_x:, :] = normal_source_slice[x2: x2 + (width - max_x), :]

        # Dummy CAM, legacy-consistent.
        CAM_slice = np.zeros_like(mask_slice, dtype=np.float64)
        CAM_slice[:min_x, :] = 255.0
        CAM_slice[max_x:, :] = 255.0

        A_mask = (cleaned_slice * 255.0).astype(np.uint8)
        mask = mask_slice.astype(np.uint8)
        normal_vert = normal_vert_label_slice.astype(np.uint8)
        CAM = CAM_slice.astype(np.uint8)

        A_mask_pil = self.numpy_to_pil(A_mask)
        mask_pil = self.numpy_to_pil(mask)
        normal_vert_pil = self.numpy_to_pil(normal_vert)
        CAM_pil = self.numpy_to_pil(CAM)

        if self._ct_intensity_mode == "hu_window_float":
            A_t = self._ct_to_float_tensor(ct_slice)
            B_t = self._ct_to_float_tensor(ct_data_slice)
        else:
            A = self._ct_to_u8(ct_slice)
            B = self._ct_to_u8(ct_data_slice)
            A_pil = self.numpy_to_pil(A)
            B_pil = self.numpy_to_pil(B)
            A_t = self._A_transform(A_pil)
            B_t = self._A_transform(B_pil)

        A_mask_t = self._mask_transform(A_mask_pil)
        mask_t = self._mask_transform(mask_pil)
        normal_vert_t = self._mask_transform(normal_vert_pil)
        CAM_t = self._mask_transform(CAM_pil)

        return {
            "A": A_t,
            "A_mask": A_mask_t,
            "mask": mask_t,
            "B": B_t,
            "height": height,
            "x1": x1,
            "x2": x2,
            "h2": h2,
            "slice_ratio": slice_ratio,
            "normal_vert": normal_vert_t,
            "CAM": CAM_t,
            "vertebra_id": vert_id,
            "A_paths": ct_path,
            "B_paths": ct_path,
        }

    def __len__(self):
        return len(self.vertebra_id)
