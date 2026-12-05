"""Self-contained container for CompressAI entropy-coded streams.

CompressAI 1.2.x represents a bitstream as ``List[List[bytes]]`` (one list of
chunks per latent group) and a shape that can be a tuple or a dict. The
container preserves that structure with a small JSON metadata header.

Layout (little-endian):

    magic              4 bytes   b"GIC1"
    version            uint8
    codec_id           uint8     1 = CompressAI
    model_id           uint8     see models/compressai_codec.py
    quality            uint8
    original_height    uint32
    original_width     uint32
    padded_height      uint32
    padded_width       uint32
    metadata_length    uint32
    metadata           UTF-8 JSON: chunk lengths and latent shape
    payload            concatenated entropy-coded chunks

Every byte of this file, including the header and JSON metadata, is counted
in bpp. Model weights are not transmitted; model_id and quality tell the
decoder which shared model to load.
"""

import json
import struct

MAGIC = b"GIC1"
VERSION = 1
CODEC_COMPRESSAI = 1

_HEADER = struct.Struct("<4sBBBBIIIII")


def _normalize_strings(strings) -> list[list[bytes]]:
    if not strings:
        raise ValueError("A learned bitstream must contain at least one stream.")
    normalized = []
    for group in strings:
        if isinstance(group, (bytes, bytearray)):
            group = [group]
        chunks = [bytes(chunk) for chunk in group]
        if not chunks:
            raise ValueError("A stream group cannot be empty.")
        normalized.append(chunks)
    return normalized


def _normalize_shape(shape) -> list[int] | dict[str, list[int]]:
    if isinstance(shape, dict):
        normalized = {
            str(key): [int(value) for value in values]
            for key, values in shape.items()
        }
        if not normalized:
            raise ValueError("Latent shape dictionary cannot be empty.")
        return normalized
    values = [int(value) for value in shape]
    if not values:
        raise ValueError("Latent shape cannot be empty.")
    return values


def _shape_from_json(value):
    if isinstance(value, dict):
        return {key: tuple(int(item) for item in items) for key, items in value.items()}
    return tuple(int(item) for item in value)


def serialize_learned_bitstream(
    strings,
    shape,
    original_size: tuple[int, int],
    padded_size: tuple[int, int],
    model_id: int,
    quality: int,
    codec_id: int = CODEC_COMPRESSAI,
) -> bytes:
    """Pack entropy-coded streams and the metadata needed to decode them."""
    strings = _normalize_strings(strings)
    shape_json = _normalize_shape(shape)

    original_height, original_width = (int(value) for value in original_size)
    padded_height, padded_width = (int(value) for value in padded_size)
    if min(original_height, original_width, padded_height, padded_width) <= 0:
        raise ValueError("Image dimensions must be positive.")
    if padded_height < original_height or padded_width < original_width:
        raise ValueError("Padded dimensions cannot be smaller than the original image.")
    if not 0 <= model_id <= 255:
        raise ValueError(f"model_id out of range: {model_id}")
    if not 0 <= quality <= 255:
        raise ValueError(f"quality out of range: {quality}")

    metadata = {
        "strings": [[len(chunk) for chunk in group] for group in strings],
        "shape": shape_json,
    }
    metadata_bytes = json.dumps(
        metadata,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(metadata_bytes) > 2**32 - 1:
        raise ValueError("Bitstream metadata is too large.")

    header = _HEADER.pack(
        MAGIC,
        VERSION,
        codec_id,
        model_id,
        quality,
        original_height,
        original_width,
        padded_height,
        padded_width,
        len(metadata_bytes),
    )
    payload = b"".join(chunk for group in strings for chunk in group)
    return header + metadata_bytes + payload


def deserialize_learned_bitstream(data: bytes) -> dict:
    """Parse a GIC1 container and validate all lengths before decoding."""
    data = bytes(data)
    if len(data) < _HEADER.size:
        raise ValueError("Bitstream is shorter than the GIC1 header.")
    if not data.startswith(MAGIC):
        raise ValueError("Not a GIC1 bitstream: bad magic.")

    (
        _magic,
        version,
        codec_id,
        model_id,
        quality,
        original_height,
        original_width,
        padded_height,
        padded_width,
        metadata_length,
    ) = _HEADER.unpack_from(data, 0)
    if version != VERSION:
        raise ValueError(f"Unsupported GIC1 version: {version}")

    metadata_start = _HEADER.size
    metadata_end = metadata_start + metadata_length
    if metadata_end > len(data):
        raise ValueError("Truncated GIC1 metadata header.")

    try:
        metadata = json.loads(data[metadata_start:metadata_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid GIC1 metadata: {exc}") from exc

    group_lengths = metadata.get("strings")
    if not isinstance(group_lengths, list) or not group_lengths:
        raise ValueError("GIC1 metadata has no stream groups.")
    shape_json = metadata.get("shape")
    if shape_json is None:
        raise ValueError("GIC1 metadata has no latent shape.")

    payload = data[metadata_end:]
    offset = 0
    strings: list[list[bytes]] = []
    total_payload = 0
    for group in group_lengths:
        if not isinstance(group, list) or not group:
            raise ValueError("GIC1 metadata contains an empty stream group.")
        chunks = []
        for length in group:
            if not isinstance(length, int) or length < 0:
                raise ValueError(f"Invalid chunk length: {length}")
            end = offset + length
            if end > len(payload):
                raise ValueError("GIC1 payload is truncated.")
            chunks.append(payload[offset:end])
            offset = end
            total_payload += length
        strings.append(chunks)

    if offset != len(payload):
        raise ValueError(
            "GIC1 payload length mismatch: "
            f"metadata describes {total_payload} bytes, file has {len(payload)}."
        )

    return {
        "codec_id": codec_id,
        "model_id": model_id,
        "quality": quality,
        "original_height": original_height,
        "original_width": original_width,
        "padded_height": padded_height,
        "padded_width": padded_width,
        "shape": _shape_from_json(shape_json),
        "strings": strings,
        "num_streams": len(strings),
        "num_chunks": sum(len(group) for group in strings),
        "container_header_bytes": metadata_end,
        "payload_bytes": total_payload,
    }
