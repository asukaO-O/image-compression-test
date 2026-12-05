"""Set-level FID using the fixed pytorch-fid InceptionV3 implementation."""

from pathlib import Path

import numpy as np

from .image_utils import list_images
from .torch_utils import resolve_device

_MODEL_CACHE: dict[tuple[str, int], object] = {}


def _image_sizes(files: list[Path]) -> set[tuple[int, int]]:
    from PIL import Image

    sizes = set()
    for path in files:
        with Image.open(path) as image:
            sizes.add(image.size)
    return sizes


def _get_activations(
    files: list[Path],
    model,
    batch_size: int,
    dims: int,
    device: str,
    num_workers: int,
):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as TF
    from pytorch_fid.fid_score import ImagePathDataset

    # pytorch-fid's dataset feeds original-size images to Inception, which
    # resizes them to 299x299 internally. Different Kodak/CLIC image sizes
    # cannot be stacked in one batch, so use batch size 1 in that case.
    effective_batch_size = 1 if len(_image_sizes(files)) > 1 else min(batch_size, len(files))
    dataset = ImagePathDataset([str(path) for path in files], transforms=TF.ToTensor())
    dataloader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    activations = np.empty((len(files), dims), dtype=np.float64)
    start = 0
    for batch in dataloader:
        batch = batch.to(device)
        with torch.no_grad():
            prediction = model(batch)[0]
        if prediction.size(2) != 1 or prediction.size(3) != 1:
            prediction = torch.nn.functional.adaptive_avg_pool2d(prediction, (1, 1))
        prediction = prediction.squeeze(3).squeeze(2).cpu().numpy()
        activations[start : start + prediction.shape[0]] = prediction
        start += prediction.shape[0]
    return activations, effective_batch_size


def _get_model(device: str, dims: int):
    key = (device, dims)
    if key not in _MODEL_CACHE:
        from pytorch_fid.inception import InceptionV3

        if dims not in InceptionV3.BLOCK_INDEX_BY_DIM:
            raise ValueError(f"Unsupported FID feature dimension: {dims}")
        model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device).eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def calculate_fid(
    reference_directory: str | Path,
    reconstruction_directory: str | Path,
    device: str = "cpu",
    batch_size: int = 8,
    dims: int = 2048,
    num_workers: int = 0,
) -> float:
    """Compute FID between two image directories.

    FID is a distribution-level metric, not a per-image metric. Feature
    extraction uses the TensorFlow-port InceptionV3 weights from
    pytorch-fid 0.3.0 and 2048-dimensional pool3 features. Images are resized
    to 299x299 bilinearly inside the Inception wrapper. When image sizes are
    mixed, the data loader uses batch size 1 to avoid stacking errors.

    FID is biased for very small sets. Kodak has only 24 images, so report it
    as a sanity check rather than a robust conclusion.
    """
    reference_directory = Path(reference_directory)
    reconstruction_directory = Path(reconstruction_directory)
    reference_files = list_images(reference_directory)
    reconstruction_files = list_images(reconstruction_directory)
    if len(reference_files) < 2 or len(reconstruction_files) < 2:
        raise ValueError(
            "FID requires at least two images per set; got "
            f"{len(reference_files)} reference and {len(reconstruction_files)} reconstruction images."
        )

    import torch
    from pytorch_fid.fid_score import calculate_frechet_distance

    device = resolve_device(device)
    model = _get_model(device, dims)
    reference_activations, _ = _get_activations(
        reference_files, model, batch_size, dims, device, num_workers
    )
    reconstruction_activations, _ = _get_activations(
        reconstruction_files, model, batch_size, dims, device, num_workers
    )

    mu_reference = np.mean(reference_activations, axis=0)
    sigma_reference = np.cov(reference_activations, rowvar=False)
    mu_reconstruction = np.mean(reconstruction_activations, axis=0)
    sigma_reconstruction = np.cov(reconstruction_activations, rowvar=False)

    value = calculate_frechet_distance(
        mu_reference,
        sigma_reference,
        mu_reconstruction,
        sigma_reconstruction,
    )
    return float(value)
