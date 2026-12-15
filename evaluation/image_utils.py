"""Image loading and pair validation shared by all metrics."""

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an HxWx3 uint8 RGB array without resizing or cropping."""
    path = Path(path)
    with Image.open(path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        array = np.asarray(image, dtype=np.uint8).copy()

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 RGB image, got shape {array.shape}: {path}")
    return np.ascontiguousarray(array)


def save_image_png(path: str | Path, array: np.ndarray) -> None:
    """Save an HxWx3 uint8 RGB array as PNG with deterministic settings."""
    array = np.asarray(array)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 image, got {array.dtype} {array.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path, format="PNG", compress_level=6)


def list_images(
    directory: str | Path,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> list[Path]:
    """Return image files under a directory in a deterministic order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    suffixes = {suffix.lower() for suffix in extensions}
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    return sorted(files, key=lambda path: path.relative_to(directory).as_posix())


def index_images_by_stem(directory: str | Path) -> dict[str, Path]:
    """Map filename stems to paths, rejecting duplicate stems."""
    index: dict[str, Path] = {}
    for path in list_images(directory):
        if path.stem in index:
            raise ValueError(
                f"Duplicate image stem '{path.stem}' in {directory}: "
                f"{index[path.stem]} and {path}"
            )
        index[path.stem] = path
    return index


def require_same_shape(reference: np.ndarray, reconstruction: np.ndarray) -> None:
    """Fail instead of silently resizing when image dimensions differ."""
    if reference.shape != reconstruction.shape:
        raise ValueError(
            "Reference and reconstruction shapes differ: "
            f"{reference.shape} vs {reconstruction.shape}. "
            "The evaluation protocol forbids silent resize or crop."
        )


def image_info(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return image.width, image.height
