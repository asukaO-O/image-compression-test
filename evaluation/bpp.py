"""Bits-per-pixel computed from the actual bitstream file size."""

from pathlib import Path


def bitstream_size_bytes(bitstream_path: str | Path) -> int:
    path = Path(bitstream_path)
    if not path.is_file():
        raise FileNotFoundError(f"Bitstream not found: {path}")
    return path.stat().st_size


def calculate_bpp(
    bitstream_path: str | Path,
    width: int,
    height: int,
) -> float:
    """Compute bpp = 8 * bitstream_bytes / (width * height).

    The numerator is the size of the complete file on disk. For learned
    codecs this includes the container header and every entropy-coded stream
    required for decoding. Entropy-model estimates are not accepted.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    return 8.0 * bitstream_size_bytes(bitstream_path) / (width * height)
