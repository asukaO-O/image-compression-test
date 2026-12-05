"""PSNR according to the fixed protocol: RGB uint8, data range 255."""

import math

import numpy as np

from .image_utils import require_same_shape


def calculate_psnr(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    data_range: float = 255.0,
) -> float:
    """Compute full-resolution PSNR for one image pair.

    The arrays must both be HxWx3 uint8 RGB. PSNR is computed over every
    pixel and channel without resizing, cropping, or color conversion.
    """
    reference = np.asarray(reference)
    reconstruction = np.asarray(reconstruction)
    require_same_shape(reference, reconstruction)

    if reference.dtype != np.uint8 or reconstruction.dtype != np.uint8:
        raise ValueError("PSNR protocol requires uint8 images.")

    difference = reference.astype(np.float64) - reconstruction.astype(np.float64)
    mse = float(np.mean(difference * difference))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((data_range * data_range) / mse))
