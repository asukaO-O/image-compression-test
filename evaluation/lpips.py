"""LPIPS with fixed backbone, weights, and input normalization."""

import numpy as np

from .image_utils import require_same_shape
from .torch_utils import resolve_device, to_chw_tensor

_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _get_model(backbone: str, device: str):
    key = (backbone, device)
    if key not in _MODEL_CACHE:
        import lpips

        model = lpips.LPIPS(net=backbone, verbose=False).to(device).eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def calculate_lpips(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    device: str = "cpu",
    backbone: str = "alex",
) -> float:
    """Compute LPIPS for one RGB uint8 image pair.

    Inputs are mapped from [0, 255] to [-1, 1], matching the official LPIPS
    implementation. The model is cached after the first call.
    """
    reference = np.asarray(reference)
    reconstruction = np.asarray(reconstruction)
    require_same_shape(reference, reconstruction)

    device = resolve_device(device)
    model = _get_model(backbone, device)
    reference_tensor = to_chw_tensor(reference, device, "minus_one_one")
    reconstruction_tensor = to_chw_tensor(reconstruction, device, "minus_one_one")

    import torch

    with torch.no_grad():
        value = model(reference_tensor, reconstruction_tensor)
    return float(value.item())
