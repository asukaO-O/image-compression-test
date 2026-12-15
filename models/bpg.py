"""Adapter for the BPG reference codec (bpgenc / bpgdec)."""

import subprocess
import tempfile
import time
from pathlib import Path

from evaluation.environment import probe_encoder, resolve_binary
from evaluation.image_utils import load_image_rgb

from .base import BaseCodec, CompressedImage


class BPGCodec(BaseCodec):
    name = "bpg"

    def __init__(self, quality: int, options: dict | None = None, device: str = "cpu"):
        super().__init__(quality, options, device)
        options = options or {}
        self.encoder = resolve_binary(options.get("encoder"), "bpgenc")
        self.decoder = resolve_binary(options.get("decoder"), "bpgdec")
        self.chroma_format = str(options.get("chroma_format", "444"))
        self.extra_args = [str(value) for value in options.get("extra_args", [])]
        _, _, self.version = probe_encoder(self.encoder)

    def compress(self, image_path: str | Path) -> CompressedImage:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")

        with tempfile.TemporaryDirectory(prefix="gic_bpg_") as tmp:
            tmp = Path(tmp)
            bitstream_path = tmp / "image.bpg"
            reconstruction_path = tmp / "reconstruction.png"

            encode_command = [
                self.encoder,
                "-q",
                str(self.quality),
                "-f",
                self.chroma_format,
                *self.extra_args,
                "-o",
                str(bitstream_path),
                str(image_path),
            ]
            decode_command = [
                self.decoder,
                "-b",
                "8",
                "-o",
                str(reconstruction_path),
                str(bitstream_path),
            ]

            start = time.perf_counter()
            encoded = subprocess.run(
                encode_command,
                capture_output=True,
                text=True,
                check=False,
            )
            encode_seconds = time.perf_counter() - start
            if encoded.returncode != 0:
                raise RuntimeError(
                    "BPG encoding failed with exit code "
                    f"{encoded.returncode}:\n{encoded.stdout}\n{encoded.stderr}"
                )
            if not bitstream_path.is_file() or bitstream_path.stat().st_size == 0:
                raise RuntimeError("BPG produced an empty bitstream.")

            start = time.perf_counter()
            decoded = subprocess.run(
                decode_command,
                capture_output=True,
                text=True,
                check=False,
            )
            decode_seconds = time.perf_counter() - start
            if decoded.returncode != 0:
                raise RuntimeError(
                    "BPG decoding failed with exit code "
                    f"{decoded.returncode}:\n{decoded.stdout}\n{decoded.stderr}"
                )

            bitstream = bitstream_path.read_bytes()
            reconstruction = load_image_rgb(reconstruction_path)

        metadata = {
            "codec": self.name,
            "codec_version": self.version,
            "quality": self.quality,
            "chroma_format": self.chroma_format,
            "encoder": self.encoder,
            "decoder": self.decoder,
            "encode_command": encode_command,
            "decode_command": decode_command,
            "bitstream_bytes": len(bitstream),
            "encode_seconds": encode_seconds,
            "decode_seconds": decode_seconds,
        }
        return CompressedImage(
            bitstream=bitstream,
            reconstruction=reconstruction,
            metadata=metadata,
        )
