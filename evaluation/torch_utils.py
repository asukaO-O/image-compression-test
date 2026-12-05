"""Device and tensor helpers for PyTorch-based metrics."""

import numpy as np


def resolve_device(name: str = "cpu") -> str:
    """Resolve 'auto' and validate CUDA requests."""
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{name}' but torch.cuda.is_available() is False."
        )
    return name


def to_chw_tensor(array: np.ndarray, device: str, value_range: str):
    """Convert an HxWx3 uint8 RGB array to a 1x3xHxW float tensor.

    value_range:
      - "minus_one_one": linearly map [0, 255] to [-1, 1] (LPIPS)
      - "zero_one": map [0, 255] to [0, 1] (DISTS and FID-style input)
    """
    import torch

    array = np.asarray(array)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 image, got {array.dtype} {array.shape}")

    tensor = (
        torch.from_numpy(np.ascontiguousarray(array))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(device)
    )
    if value_range == "minus_one_one":
        return tensor / 127.5 - 1.0
    if value_range == "zero_one":
        return tensor / 255.0
    raise ValueError(f"Unknown value range: {value_range}")
