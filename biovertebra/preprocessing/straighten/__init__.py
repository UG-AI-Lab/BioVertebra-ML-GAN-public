"""
biovertebra.preprocessing.straighten
--------------------------------------
Spine-straightening sub-package.

Public API
----------
process_mask3d
    Main entry point: straighten a CT + segmentation volume along the spine
    centerline, depedicle, crop per vertebra, and save NIfTI outputs.

Curve interpolation primitives (from curve.py)
    Interpolator, frenet_serret, gpu_available,
    pixel_to_spatial, spatial_to_pixel,
    resolve_interp_backend, resolve_interp_batch_size
"""

from .curve import (
    Interpolator,
    frenet_serret,
    gpu_available,
    pixel_to_spatial,
    resolve_interp_batch_size,
    resolve_interp_backend,
    spatial_to_pixel,
)
from .pipeline import process_mask3d

__all__ = [
    # main pipeline
    "process_mask3d",
    # curve interpolation
    "Interpolator",
    "frenet_serret",
    "gpu_available",
    "pixel_to_spatial",
    "resolve_interp_batch_size",
    "resolve_interp_backend",
    "spatial_to_pixel",
]
