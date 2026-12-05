"""Common interface for image codecs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CompressedImage:
    """Output of one encode/decode operation."""

    bitstream: bytes
    reconstruction: np.ndarray
    metadata: dict = field(default_factory=dict)


class BaseCodec(ABC):
    """A codec must produce a real self-contained bitstream and a reconstruction."""

    name = "base"

    def __init__(
        self,
        quality: int,
        options: dict | None = None,
        device: str = "cpu",
    ) -> None:
        self.quality = int(quality)
        self.options = options or {}
        self.device = device

    @abstractmethod
    def compress(self, image_path: str | Path) -> CompressedImage:
        """Encode and decode one image, returning the actual bitstream."""

    def close(self) -> None:
        """Release resources if needed."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
