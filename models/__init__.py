"""Codec factory used by the command-line scripts."""

from .base import BaseCodec, CompressedImage

AVAILABLE_CODECS = ("bpg", "compressai")


def create_codec(
    name: str,
    quality: int,
    options: dict | None = None,
    device: str = "cpu",
) -> BaseCodec:
    if name == "bpg":
        from .bpg import BPGCodec

        return BPGCodec(quality=quality, options=options, device=device)
    if name == "compressai":
        from .compressai_codec import CompressAICodec

        return CompressAICodec(quality=quality, options=options, device=device)
    raise ValueError(f"Unknown codec '{name}'. Available: {', '.join(AVAILABLE_CODECS)}")


__all__ = ["AVAILABLE_CODECS", "BaseCodec", "CompressedImage", "create_codec"]
