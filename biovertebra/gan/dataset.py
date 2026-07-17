from __future__ import annotations

import logging
from types import SimpleNamespace
from torch.utils.data import DataLoader
from biovertebra.gan.aligned_dataset import AlignedDataset

logger = logging.getLogger(__name__)


class VertebraInpaintingDataset(AlignedDataset):
    """
    Type-hinted, programmatic dataset class for Vertebra CT inpainting GAN.
    Wraps AlignedDataset to decouple it from legacy CLI argparse options.
    """

    def __init__(
        self,
        dataroot: str,
        grade_json: str,
        phase: str = "train",
        vert_class: str = "normal",
        normal_min_grade: int = 0,
        normal_max_grade: int = 0,
        ct_intensity_mode: str = "uint8",
        preprocess: str = "none",
        no_flip: bool = False,
        validate_shapes: bool = True,
        direction: str = "BtoA",
        segcam_mode: str | None = None,
        axis0_spacing_mm: float = 1.0,
        segcam_height_threshold_mm: float = 17.0,
        ct_window_min: float | None = None,
        ct_window_max: float | None = None,
    ):
        opt = SimpleNamespace(
            dataroot=dataroot,
            grade_json=grade_json,
            phase=phase,
            vert_class=vert_class,
            normal_min_grade=normal_min_grade,
            normal_max_grade=normal_max_grade,
            ct_intensity_mode=ct_intensity_mode,
            preprocess=preprocess,
            no_flip=no_flip,
            validate_shapes=validate_shapes,
            direction=direction,
            isTrain=(phase == "train"),
            segcam_mode=segcam_mode,
            axis0_spacing_mm=axis0_spacing_mm,
            segcam_height_threshold_mm=segcam_height_threshold_mm,
            load_size=256,
            crop_size=256,
            input_nc=1,
            output_nc=1,
            ct_window_min=ct_window_min,
            ct_window_max=ct_window_max,
        )
        super().__init__(opt)


def create_gan_dataloader(
    dataroot: str,
    grade_json: str,
    phase: str = "train",
    vert_class: str = "normal",
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    normal_min_grade: int = 0,
    normal_max_grade: int = 0,
    ct_intensity_mode: str = "uint8",
    preprocess: str = "none",
    no_flip: bool = False,
    validate_shapes: bool = True,
    direction: str = "BtoA",
    segcam_mode: str | None = None,
    axis0_spacing_mm: float = 1.0,
    segcam_height_threshold_mm: float = 17.0,
    ct_window_min: float | None = None,
    ct_window_max: float | None = None,
) -> DataLoader:
    """
    Creates a PyTorch DataLoader for the vertebra GAN dataset.
    """
    if segcam_mode:
        raise NotImplementedError("Segcam mode is excluded from this public release.")

    dataset = VertebraInpaintingDataset(
        dataroot=dataroot,
        grade_json=grade_json,
        phase=phase,
        vert_class=vert_class,
        normal_min_grade=normal_min_grade,
        normal_max_grade=normal_max_grade,
        ct_intensity_mode=ct_intensity_mode,
        preprocess=preprocess,
        no_flip=no_flip,
        validate_shapes=validate_shapes,
        direction=direction,
        ct_window_min=ct_window_min,
        ct_window_max=ct_window_max,
        )

    def _safe_collate(batch):
        from torch.utils.data.dataloader import default_collate
        filtered = [b for b in batch if b is not None]
        if not filtered:
            return None
        return default_collate(filtered)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if phase == "train" else False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=_safe_collate,
    )
    return dataloader
