"""Adapter for CompressAI pretrained learned compression models."""

import time
from pathlib import Path

import numpy as np

from evaluation.image_utils import load_image_rgb
from evaluation.torch_utils import resolve_device

from .base import BaseCodec, CompressedImage
from .bitstream import (
    CODEC_COMPRESSAI,
    deserialize_learned_bitstream,
    serialize_learned_bitstream,
)

# model_id is stored in the bitstream so the decoder can select the same model.
MODEL_REGISTRY: dict[str, tuple[int, str]] = {
    "bmshj2018-factorized": (1, "bmshj2018_factorized"),
    "bmshj2018-hyperprior": (2, "bmshj2018_hyperprior"),
    "mbt2018-mean": (3, "mbt2018_mean"),
    "mbt2018": (4, "mbt2018"),
    "cheng2020-attn": (5, "cheng2020_attn"),
    "cheng2020-anchor": (6, "cheng2020_anchor"),
}


def _as_bytes(value) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().tobytes()
    return bytes(value)


def _normalize_strings(raw) -> list[list[bytes]]:
    """Normalize CompressAI's nested stream representation to List[List[bytes]]."""
    if not raw:
        raise ValueError("CompressAI returned no entropy-coded streams.")
    if isinstance(raw[0], (bytes, bytearray)):
        raw = [[stream] for stream in raw]
    return [[_as_bytes(chunk) for chunk in group] for group in raw]


class CompressAICodec(BaseCodec):
    name = "compressai"

    def __init__(self, quality: int, options: dict | None = None, device: str = "cpu"):
        super().__init__(quality, options, device)
        import compressai
        import torch

        options = options or {}
        self.architecture = str(options.get("architecture", "bmshj2018-hyperprior"))
        if self.architecture not in MODEL_REGISTRY:
            available = ", ".join(sorted(MODEL_REGISTRY))
            raise ValueError(
                f"Unknown CompressAI architecture '{self.architecture}'. "
                f"Available: {available}"
            )
        self.model_id, function_name = MODEL_REGISTRY[self.architecture]
        self.pretrained = bool(options.get("pretrained", True))
        self.progress = bool(options.get("progress", True))
        self.pad_multiple = int(options.get("pad_multiple", 64))
        if self.pad_multiple <= 0:
            raise ValueError("pad_multiple must be positive.")

        self.device = resolve_device(device)
        self.torch = torch
        self.compressai_version = compressai.__version__

        from compressai import zoo

        model_function = getattr(zoo, function_name)
        try:
            network = model_function(
                quality=self.quality,
                pretrained=self.pretrained,
                progress=self.progress,
            )
        except TypeError:
            network = model_function(quality=self.quality, pretrained=self.pretrained)

        self.network = network.to(self.device).eval()
        with torch.no_grad():
            self.network.update(force=True)

    def pad(self, tensor):
        import torch.nn.functional as F

        height, width = tensor.shape[-2:]
        bottom, right = -height % self.pad_multiple, -width % self.pad_multiple
        if bottom or right:
            return F.pad(tensor, (0, right, 0, bottom), mode="replicate")
        return tensor

    def encode_padded(self, tensor, original_size):
        encoded = self.network.compress(tensor)
        return serialize_learned_bitstream(
            strings=_normalize_strings(encoded["strings"]),
            shape=encoded["shape"],
            original_size=original_size,
            padded_size=tuple(tensor.shape[-2:]),
            model_id=self.model_id,
            quality=self.quality,
            codec_id=CODEC_COMPRESSAI,
        )

    def encode(self, tensor):
        return self.encode_padded(self.pad(tensor), tuple(tensor.shape[-2:]))

    def decode_with_metadata(self, bitstream):
        parsed = deserialize_learned_bitstream(bitstream)
        if parsed["codec_id"] != CODEC_COMPRESSAI:
            raise ValueError(f"Unexpected codec id: {parsed['codec_id']}")
        if parsed["model_id"] != self.model_id:
            raise ValueError(
                f"Bitstream model id {parsed['model_id']} does not match "
                f"loaded model id {self.model_id}."
            )
        decoded = self.network.decompress(parsed["strings"], parsed["shape"])
        return decoded["x_hat"], parsed

    def decode(self, bitstream):
        tensor, info = self.decode_with_metadata(bitstream)
        return tensor[:, :, :info["original_height"], :info["original_width"]]

    def compress(self, image_path: str | Path) -> CompressedImage:
        import torch

        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")

        image = load_image_rgb(image_path)
        height, width = image.shape[:2]
        tensor = (
            torch.from_numpy(image)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div(255.0)
            .to(self.device)
        )
        tensor = self.pad(tensor)
        padded_height, padded_width = tensor.shape[-2:]
        start = time.perf_counter()
        with torch.no_grad():
            bitstream = self.encode_padded(tensor, (height, width))
        encode_seconds = time.perf_counter() - start

        start = time.perf_counter()
        with torch.no_grad():
            decoded, parsed = self.decode_with_metadata(bitstream)
            reconstruction = decoded.clamp(0.0, 1.0).mul(255.0).round()
            reconstruction = reconstruction.to(torch.uint8)
            reconstruction = (
                reconstruction.squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        decode_seconds = time.perf_counter() - start

        reconstruction = np.ascontiguousarray(reconstruction[:height, :width])

        metadata = {
            "codec": self.name,
            "codec_version": self.compressai_version,
            "architecture": self.architecture,
            "model_id": self.model_id,
            "quality": self.quality,
            "pretrained": self.pretrained,
            "device": self.device,
            "torch_version": torch.__version__,
            "pad_multiple": self.pad_multiple,
            "padded_width": padded_width,
            "padded_height": padded_height,
            "num_streams": parsed["num_streams"],
            "num_chunks": parsed["num_chunks"],
            "stream_bytes": [
                len(chunk)
                for group in parsed["strings"]
                for chunk in group
            ],
            "latent_shape": parsed["shape"],
            "container_header_bytes": parsed["container_header_bytes"],
            "bitstream_format": "GIC1",
            "bitstream_bytes": len(bitstream),
            "encode_seconds": encode_seconds,
            "decode_seconds": decode_seconds,
        }
        return CompressedImage(
            bitstream=bitstream,
            reconstruction=reconstruction,
            metadata=metadata,
        )

    def close(self) -> None:
        self.network = None
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()
