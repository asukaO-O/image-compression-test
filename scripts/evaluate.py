"""Evaluate one experiment directory and update results/metrics.{csv,json}."""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import PROTOCOL_VERSION  # noqa: E402
from evaluation.bpp import calculate_bpp  # noqa: E402
from evaluation.dists import calculate_dists  # noqa: E402
from evaluation.environment import get_environment_info  # noqa: E402
from evaluation.fid import calculate_fid  # noqa: E402
from evaluation.image_utils import (  # noqa: E402
    index_images_by_stem,
    load_image_rgb,
    require_same_shape,
)
from evaluation.lpips import calculate_lpips  # noqa: E402
from evaluation.psnr import calculate_psnr  # noqa: E402


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _resolve_dataset(value: str) -> Path:
    candidate = _resolve(value)
    if candidate.is_dir():
        return candidate.resolve()
    config_path = PROJECT_ROOT / "configs" / "dataset.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        datasets = yaml.safe_load(handle)["datasets"]
    if value in datasets:
        return _resolve(datasets[value]["root"]).resolve()
    raise FileNotFoundError(f"Dataset not found as path or config key: {value}")


def _mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    if any(isinstance(value, float) and math.isnan(value) for value in values):
        values = [value for value in values if not (isinstance(value, float) and math.isnan(value))]
    return float(sum(values) / len(values)) if values else None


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
    parser.add_argument("--experiment", required=True, help="Experiment directory.")
    parser.add_argument("--dataset", default=None, help="Dataset name or directory.")
    parser.add_argument(
        "--metrics",
        default="psnr,lpips,dists,fid",
        help="Comma-separated per-image metrics plus optional fid.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or auto.")
    parser.add_argument("--output-dir", default="results", help="Results root directory.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only N images.")
    parser.add_argument("--fid-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    metrics = {value.strip().lower() for value in args.metrics.split(",") if value.strip()}
    unknown = metrics - {"psnr", "lpips", "dists", "fid"}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")

    experiment_dir = _resolve(args.experiment)
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

    experiment_json_path = experiment_dir / "experiment.json"
    experiment_info = {}
    if experiment_json_path.is_file():
        experiment_info = json.loads(experiment_json_path.read_text(encoding="utf-8"))

    metadata_dir = experiment_dir / "metadata"
    metadata_files = sorted(metadata_dir.glob("*.json"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata JSON files found in {metadata_dir}")
    first_metadata = json.loads(metadata_files[0].read_text(encoding="utf-8"))

    codec = first_metadata.get("codec") or experiment_info.get("codec") or "unknown"
    quality = first_metadata.get("quality", experiment_info.get("quality"))
    run_name = (
        first_metadata.get("run_name")
        or experiment_info.get("run_name")
        or f"{experiment_dir.parent.name}_{experiment_dir.name}"
    )

    dataset_value = args.dataset or experiment_info.get("dataset_root") or experiment_info.get("dataset")
    if not dataset_value:
        raise ValueError("Dataset not specified. Pass --dataset or create experiment.json.")
    dataset_dir = _resolve_dataset(str(dataset_value))
    dataset_name = experiment_info.get("dataset") or dataset_dir.name

    reconstruction_dir = experiment_dir / "reconstructions"
    bitstream_dir = experiment_dir / "bitstreams"
    if not reconstruction_dir.is_dir():
        raise FileNotFoundError(f"Reconstruction directory not found: {reconstruction_dir}")
    if not bitstream_dir.is_dir():
        raise FileNotFoundError(f"Bitstream directory not found: {bitstream_dir}")

    originals = index_images_by_stem(dataset_dir)
    reconstructions = index_images_by_stem(reconstruction_dir)
    stems = sorted(originals)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        stems = stems[: args.limit]

    missing = [stem for stem in stems if stem not in reconstructions]
    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"Missing reconstructions for {len(missing)} images: {preview}"
        )
    extras = sorted(set(reconstructions) - set(originals))
    warnings = []
    if extras:
        warnings.append(
            f"Reconstruction directory contains {len(extras)} images not in the dataset; "
            "FID will be skipped."
        )

    rows = []
    progress = tqdm(stems, desc=run_name, unit="image", disable=args.no_progress)
    for stem in progress:
        reference = load_image_rgb(originals[stem])
        reconstruction = load_image_rgb(reconstructions[stem])
        require_same_shape(reference, reconstruction)
        height, width = reference.shape[:2]

        bitstream_path = bitstream_dir / f"{stem}.bin"
        bpp = calculate_bpp(bitstream_path, width, height)
        row = {
            "experiment": run_name,
            "codec": codec,
            "quality": quality,
            "dataset": dataset_name,
            "image": stem,
            "width": width,
            "height": height,
            "bitstream_bytes": bitstream_path.stat().st_size,
            "bpp": bpp,
            "psnr": None,
            "lpips": None,
            "dists": None,
        }
        if "psnr" in metrics:
            row["psnr"] = calculate_psnr(reference, reconstruction)
        if "lpips" in metrics:
            row["lpips"] = calculate_lpips(reference, reconstruction, device=args.device)
        if "dists" in metrics:
            row["dists"] = calculate_dists(reference, reconstruction, device=args.device)
        rows.append(row)

    fid_value = None
    fid_samples = None
    if "fid" in metrics:
        if args.limit is not None:
            warnings.append("FID skipped because --limit evaluates only a subset.")
        elif extras:
            warnings.append("FID skipped because reconstruction and dataset sets differ.")
        else:
            print("Computing FID...")
            fid_value = calculate_fid(
                dataset_dir,
                reconstruction_dir,
                device=args.device,
                batch_size=args.fid_batch_size,
                num_workers=args.num_workers,
            )
            fid_samples = len(originals)
            if fid_samples < 50:
                warnings.append(
                    f"FID uses only {fid_samples} images; treat it as a sanity check, "
                    "not a robust set-level conclusion."
                )

    frame = pd.DataFrame(rows)
    output_root = _resolve(args.output_dir)
    result_dir = output_root / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = result_dir / "per_image.csv"
    frame.to_csv(per_image_csv, index=False)

    summary = {
        "experiment": run_name,
        "experiment_path": _relative(experiment_dir),
        "codec": codec,
        "quality": quality,
        "dataset": dataset_name,
        "dataset_root": str(dataset_dir),
        "images": len(rows),
        "fid_sample_count": fid_samples,
        "protocol_version": PROTOCOL_VERSION,
        "metrics": {
            "bpp_mean": _mean(frame["bpp"].tolist()),
            "psnr_mean": _mean(frame["psnr"].tolist()),
            "lpips_mean": _mean(frame["lpips"].tolist()),
            "dists_mean": _mean(frame["dists"].tolist()),
            "fid": fid_value,
        },
        "warnings": warnings,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": get_environment_info(PROJECT_ROOT),
    }
    _write_json(result_dir / "summary.json", summary)

    summary_row = {
        "experiment": run_name,
        "codec": codec,
        "quality": quality,
        "dataset": dataset_name,
        "images": len(rows),
        "bpp_mean": summary["metrics"]["bpp_mean"],
        "psnr_mean": summary["metrics"]["psnr_mean"],
        "lpips_mean": summary["metrics"]["lpips_mean"],
        "dists_mean": summary["metrics"]["dists_mean"],
        "fid": fid_value,
        "fid_sample_count": fid_samples,
        "protocol_version": PROTOCOL_VERSION,
        "created_at": summary["created_at"],
    }

    global_csv = output_root / "metrics.csv"
    if global_csv.is_file():
        global_frame = pd.read_csv(global_csv)
        global_frame = global_frame[global_frame["experiment"] != run_name]
        global_frame = pd.concat([global_frame, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        global_frame = pd.DataFrame([summary_row])
    global_frame = global_frame.sort_values(
        by=["codec", "quality"],
        kind="stable",
    ).reset_index(drop=True)
    global_frame.to_csv(global_csv, index=False)

    global_json = output_root / "metrics.json"
    all_summaries = {}
    if global_json.is_file():
        all_summaries = json.loads(global_json.read_text(encoding="utf-8"))
    all_summaries[run_name] = summary
    _write_json(global_json, all_summaries)

    print(
        f"{run_name}: images={len(rows)} "
        f"bpp={summary['metrics']['bpp_mean']:.4f} "
        f"psnr={summary['metrics']['psnr_mean']} "
        f"lpips={summary['metrics']['lpips_mean']} "
        f"dists={summary['metrics']['dists_mean']} "
        f"fid={fid_value}"
    )
    print(f"Per-image CSV: {per_image_csv}")
    print(f"Summary: {result_dir / 'summary.json'}")
    for warning in warnings:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
