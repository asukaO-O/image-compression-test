"""DISTS with fixed VGG16 features and input normalization."""

import numpy as np

from .image_utils import require_same_shape
from .torch_utils import resolve_device, to_chw_tensor

_MODEL_CACHE: dict[str, object] = {}


def _get_model(device: str):
    if device not in _MODEL_CACHE:
        from DISTS_pytorch import DISTS

        model = DISTS().to(device).eval()
        _MODEL_CACHE[device] = model
    return _MODEL_CACHE[device]


def calculate_dists(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    device: str = "cpu",
) -> float:
    """Compute DISTS for one RGB uint8 image pair.

    The official DISTS implementation expects inputs in [0, 1]. The model is
    cached after the first call.
    """
    reference = np.asarray(reference)
    reconstruction = np.asarray(reconstruction)
    require_same_shape(reference, reconstruction)

    device = resolve_device(device)
    model = _get_model(device)
    reference_tensor = to_chw_tensor(reference, device, "zero_one")
    reconstruction_tensor = to_chw_tensor(reconstruction, device, "zero_one")

    import torch

    with torch.no_grad():
        value = model(reference_tensor, reconstruction_tensor)
    return float(value.item())
