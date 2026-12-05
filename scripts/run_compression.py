"""Compress one dataset with a configured codec and save real bitstreams."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import PROTOCOL_VERSION  # noqa: E402
from evaluation.bpp import calculate_bpp  # noqa: E402
from evaluation.environment import get_environment_info  # noqa: E402
from evaluation.image_utils import (  # noqa: E402
    index_images_by_stem,
    save_image_png,
)
from models import create_codec  # noqa: E402


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML file.")
    parser.add_argument("--limit", type=int, default=None, help="Process only N images.")
    parser.add_argument("--overwrite", action="store_true", help="Recompress existing outputs.")
    parser.add_argument("--device", default=None, help="Override experiment device.")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars.")
    args = parser.parse_args()

    config_path = _resolve(args.config)
    config = _read_yaml(config_path)
    experiment = config["experiment"]
    experiment_name = str(experiment["name"])
    dataset_name = str(experiment["dataset"])
    codec_name = str(experiment["codec"])

    dataset_config = _read_yaml(PROJECT_ROOT / "configs" / "dataset.yaml")
    if dataset_name not in dataset_config["datasets"]:
        raise ValueError(f"Unknown dataset in configs/dataset.yaml: {dataset_name}")
    dataset = dataset_config["datasets"][dataset_name]
    input_dir = _resolve(dataset["root"])
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {input_dir}. "
            "Run scripts/prepare_dataset.py first."
        )

    dataset_index = index_images_by_stem(input_dir)
    images = sorted(
        dataset_index.values(),
        key=lambda path: path.relative_to(input_dir).as_posix(),
    )
    if not images:
        raise RuntimeError(f"No images found in {input_dir}")
    expected_count = dataset.get("expected_count")
    if expected_count is not None and len(images) != int(expected_count):
        print(
            f"Warning: dataset config expects {expected_count} images, "
            f"found {len(images)} in {input_dir}."
        )
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        images = images[: args.limit]

    qualities = experiment.get("qualities", [experiment.get("quality", 30)])
    if isinstance(qualities, (int, str)):
        qualities = [qualities]
    qualities = [int(value) for value in qualities]

    device = args.device or str(experiment.get("device", "cpu"))
    codec_options = dict(config.get("codec", {}).get(codec_name, {}))
    if codec_name == "bpg":
        for key in ("encoder", "decoder"):
            if key in codec_options:
                codec_options[key] = str(_resolve(codec_options[key]))

    output_root = _resolve(config.get("paths", {}).get("output_root", "experiments"))
    experiment_root = output_root / experiment_name

    print(
        f"Dataset: {dataset_name} ({len(images)} images)\n"
        f"Codec: {codec_name}\n"
        f"Qualities: {qualities}\n"
        f"Output: {experiment_root}"
    )

    for quality in qualities:
        run_name = f"{experiment_name}_q{quality}"
        quality_dir = experiment_root / f"quality_{quality}"
        bitstream_dir = quality_dir / "bitstreams"
        reconstruction_dir = quality_dir / "reconstructions"
        metadata_dir = quality_dir / "metadata"
        bitstream_dir.mkdir(parents=True, exist_ok=True)
        reconstruction_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()
        completed = 0
        skipped = 0
        codec = None

        try:
            codec = create_codec(
                codec_name,
                quality=quality,
                options=codec_options,
                device=device,
            )
            progress = tqdm(
                images,
                desc=run_name,
                unit="image",
                disable=args.no_progress,
            )
            for image_path in progress:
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
                    skipped += 1
                    continue

                result = codec.compress(image_path)
                bitstream_path.write_bytes(result.bitstream)
                save_image_png(reconstruction_path, result.reconstruction)

                with Image.open(image_path) as image:
                    width, height = image.size
                if result.reconstruction.shape != (height, width, 3):
                    raise RuntimeError(
                        f"Reconstruction shape {result.reconstruction.shape} does not "
                        f"match original {height}x{width}x3 for {image_path}"
                    )

                bpp = calculate_bpp(bitstream_path, width, height)
                metadata = dict(result.metadata)
                metadata.update(
                    {
                        "experiment": experiment_name,
                        "run_name": run_name,
                        "dataset": dataset_name,
                        "image": image_path.name,
                        "image_relative_path": image_path.relative_to(input_dir).as_posix(),
                        "width": width,
                        "height": height,
                        "bitstream_file": _relative(bitstream_path),
                        "reconstruction_file": _relative(reconstruction_path),
                        "bitstream_bytes": bitstream_path.stat().st_size,
                        "bpp": bpp,
                        "protocol_version": PROTOCOL_VERSION,
                    }
                )
                _write_json(metadata_path, metadata)
                completed += 1
        finally:
            if codec is not None:
                codec.close()

        metadata_files = sorted(metadata_dir.glob("*.json"))
        bpp_values = []
        for metadata_path in metadata_files:
            try:
                bpp_values.append(float(json.loads(metadata_path.read_text(encoding="utf-8"))["bpp"]))
            except (KeyError, json.JSONDecodeError, TypeError):
                continue
        mean_bpp = sum(bpp_values) / len(bpp_values) if bpp_values else None

        experiment_record = {
            "experiment": experiment_name,
            "run_name": run_name,
            "quality": quality,
            "dataset": dataset_name,
            "dataset_root": str(input_dir),
            "codec": codec_name,
            "codec_options": codec_options,
            "config_path": _relative(config_path),
            "config": config,
            "protocol_version": PROTOCOL_VERSION,
            "limit": args.limit,
            "images_available": len(images),
            "images_compressed_this_run": completed,
            "images_skipped_this_run": skipped,
            "images_with_metadata": len(metadata_files),
            "mean_bpp": mean_bpp,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - start_time,
            "environment": get_environment_info(PROJECT_ROOT),
        }
        _write_json(quality_dir / "experiment.json", experiment_record)

        if mean_bpp is not None:
            print(
                f"{run_name}: compressed {completed}, skipped {skipped}, "
                f"mean bpp={mean_bpp:.4f}"
            )
        else:
            print(f"{run_name}: compressed {completed}, skipped {skipped}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
