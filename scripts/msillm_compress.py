"""Compress a dataset with the official MS-ILLM (ICML 2023) checkpoints.

This script runs in the separate Python 3.10 environment `.venv-msillm`,
because MS-ILLM's official dependencies (torch 2.0.1, compressai 1.2.8,
neuralcompression 0.3.0) are intentionally isolated from the main evaluation
environment.

It writes the same standard layout used by the rest of the repository:
    <output>/quality_<q>/bitstreams/<stem>.bin
    <output>/quality_<q>/reconstructions/<stem>.png
    <output>/quality_<q>/metadata/<stem>.json

The bitstream is an MSI1 container that requires the matching model checkpoint:
    magic, version, original H/W, padded H/W, pickle length, payload
The payload is the official model's entropy-coded latent/hyper latent strings
plus the small Python metadata needed by its decompressor. Every byte of the
container is counted in bpp. Deserialize only streams produced locally by this
script. The MSI1 payload uses pickle.
"""

import argparse
import json
import pickle
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import ToTensor

MAGIC = b"MSI1"
VERSION = 1
_HEADER = struct.Struct("<4sBIIIII")
PROTOCOL_VERSION = "2026-12-05.1"

MODEL_URLS = {
    1: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.035bpp.ckpt",
    2: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.07bpp.ckpt",
    3: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.14bpp.ckpt",
    4: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.3bpp.ckpt",
    5: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.45bpp.ckpt",
    6: "https://dl.fbaipublicfiles.com/NeuralCompression/2023-muckley-msillm/msillm_target_0.9bpp.ckpt",
}
CHECKPOINT_BYTES = {3: 725978689, 4: 725978524, 5: 725978689, 6: 725978524}


def serialize(compressed) -> bytes:
    payload = pickle.dumps(compressed, protocol=4)
    original_h, original_w = (int(v) for v in compressed.image_size)
    padded_h, padded_w = (int(v) for v in compressed.padded_size)
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        original_h,
        original_w,
        padded_h,
        padded_w,
        len(payload),
    )
    return header + payload


def deserialize(data: bytes):
    if len(data) < _HEADER.size or not data.startswith(MAGIC):
        raise ValueError("Not an MSI1 bitstream.")
    _, version, original_h, original_w, padded_h, padded_w, payload_len = _HEADER.unpack_from(data, 0)
    if version != VERSION:
        raise ValueError(f"Unsupported MSI1 version: {version}")
    payload = data[_HEADER.size : _HEADER.size + payload_len]
    if len(data) != _HEADER.size + payload_len:
        raise ValueError("MSI1 payload length does not match the header.")
    compressed = pickle.loads(payload)
    if tuple(compressed.image_size) != (original_h, original_w) or tuple(
        compressed.padded_size
    ) != (padded_h, padded_w):
        raise ValueError("MSI1 image sizes do not match the header.")
    return compressed


def image_paths(directory: Path) -> list[Path]:
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in suffixes
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/kodak")
    parser.add_argument("--output", default="experiments/msillm_kodak")
    parser.add_argument("--qualities", default="3,4,5,6")
    parser.add_argument(
        "--torch-hub-dir", help="Torch Hub directory containing the checkpoints/ cache."
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda (4 GB VRAM may be tight).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.torch_hub_dir:
        torch.hub.set_dir(str(Path(args.torch_hub_dir).expanduser().resolve()))

    from neuralcompression import __version__ as nc_version
    from neuralcompression.zoo import (
        msillm_quality_1,
        msillm_quality_2,
        msillm_quality_3,
        msillm_quality_4,
        msillm_quality_5,
        msillm_quality_6,
    )

    model_functions = {
        1: msillm_quality_1,
        2: msillm_quality_2,
        3: msillm_quality_3,
        4: msillm_quality_4,
        5: msillm_quality_5,
        6: msillm_quality_6,
    }

    dataset_dir = Path(args.dataset)
    images = image_paths(dataset_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {dataset_dir}")
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        images = images[: args.limit]

    qualities = list(dict.fromkeys(int(value) for value in args.qualities.split(",") if value.strip()))
    if not qualities:
        parser.error("--qualities must contain at least one quality.")
    for quality in qualities:
        if quality not in model_functions:
            raise ValueError(f"Unsupported MS-ILLM quality: {quality}")

    output_root = Path(args.output)
    dataset_name = dataset_dir.resolve().name
    experiment_name = f"msillm_{dataset_name}"
    print(
        f"MS-ILLM | dataset={dataset_dir} ({len(images)} images) | "
        f"qualities={qualities} | device={args.device}"
    )

    for quality in qualities:
        run_name = f"{experiment_name}_q{quality}"
        quality_dir = output_root / f"quality_{quality}"
        bitstream_dir = quality_dir / "bitstreams"
        reconstruction_dir = quality_dir / "reconstructions"
        metadata_dir = quality_dir / "metadata"
        bitstream_dir.mkdir(parents=True, exist_ok=True)
        reconstruction_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / MODEL_URLS[quality].rsplit("/", 1)[1]
        expected_bytes = CHECKPOINT_BYTES.get(quality)
        if expected_bytes is not None and checkpoint.is_file():
            actual_bytes = checkpoint.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Incomplete MS-ILLM checkpoint: {checkpoint} "
                    f"({actual_bytes} of {expected_bytes} bytes). Resume the official download."
                )

        print(f"\nLoading msillm_quality_{quality} (first use downloads ~726 MB)...")
        start = time.perf_counter()
        model = model_functions[quality](pretrained=True)
        model = model.to(args.device).eval()
        model.update()
        if args.device != "cpu":
            model.update_tensor_devices("compress")
        print(f"Model ready in {time.perf_counter() - start:.1f}s")

        completed = 0
        skipped = 0
        bpp_values = []
        for index, image_path in enumerate(images, start=1):
            stem = image_path.stem
            bitstream_path = bitstream_dir / f"{stem}.bin"
            reconstruction_path = reconstruction_dir / f"{stem}.png"
            metadata_path = metadata_dir / f"{stem}.json"
            if (
                not args.overwrite
                and bitstream_path.is_file()
                and reconstruction_path.is_file()
                and metadata_path.is_file()
            ):
                with Image.open(image_path) as image:
                    width, height = image.size
                bpp_values.append(8.0 * bitstream_path.stat().st_size / (width * height))
                skipped += 1
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                width, height = image.size
                tensor = ToTensor()(image).unsqueeze(0).to(args.device)

            force_cpu = args.device == "cpu"
            start = time.perf_counter()
            with torch.no_grad():
                compressed = model.compress(tensor, force_cpu=force_cpu)
                bitstream = serialize(compressed)
            encode_seconds = time.perf_counter() - start

            start = time.perf_counter()
            with torch.no_grad():
                reconstruction = model.decompress(deserialize(bitstream), force_cpu=force_cpu)
            decode_seconds = time.perf_counter() - start

            reconstruction = (
                reconstruction.clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            if reconstruction.shape != (height, width, 3):
                raise RuntimeError(
                    f"Reconstruction shape {reconstruction.shape} does not match "
                    f"{height}x{width}x3 for {image_path}"
                )

            bitstream_path.write_bytes(bitstream)
            Image.fromarray(reconstruction, mode="RGB").save(
                reconstruction_path, format="PNG", compress_level=6
            )
            bpp = 8.0 * len(bitstream) / (width * height)
            bpp_values.append(bpp)
            metadata = {
                "experiment": experiment_name,
                "run_name": run_name,
                "dataset": dataset_name,
                "codec": "msillm",
                "codec_version": f"NeuralCompression {nc_version}",
                "quality": quality,
                "model_name": f"msillm_quality_{quality}",
                "model_url": MODEL_URLS[quality],
                "image": image_path.name,
                "width": width,
                "height": height,
                "bitstream_file": bitstream_path.as_posix(),
                "reconstruction_file": reconstruction_path.as_posix(),
                "bitstream_bytes": len(bitstream),
                "bpp": bpp,
                "container": "MSI1",
                "container_header_bytes": _HEADER.size,
                "protocol_version": PROTOCOL_VERSION,
                "device": args.device,
                "encode_seconds": encode_seconds,
                "decode_seconds": decode_seconds,
            }
            _write_json(metadata_path, metadata)
            completed += 1
            print(
                f"  [{index}/{len(images)}] {stem}: {len(bitstream)} bytes, "
                f"bpp={bpp:.4f}, enc={encode_seconds:.2f}s dec={decode_seconds:.2f}s"
            )

        experiment_record = {
            "experiment": experiment_name,
            "run_name": run_name,
            "dataset": dataset_name,
            "codec": "msillm",
            "model_name": f"msillm_quality_{quality}",
            "model_url": MODEL_URLS[quality],
            "quality": quality,
            "device": args.device,
            "images": len(images),
            "completed": completed,
            "skipped": skipped,
            "mean_bpp": sum(bpp_values) / len(bpp_values) if bpp_values else None,
            "protocol_version": PROTOCOL_VERSION,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "neuralcompression": nc_version,
            },
        }
        _write_json(quality_dir / "experiment.json", experiment_record)
        print(
            f"{run_name}: completed={completed}, skipped={skipped}, "
            f"mean_bpp={experiment_record['mean_bpp']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
