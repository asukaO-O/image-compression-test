"""Evaluate reconstructions and optional real bitstreams from any external codec.

This is the quickest entry point after running a paper's code in its own
environment. It does not require the experiment to have metadata JSON files.

Examples:
    python scripts/evaluate_external.py \
        --name mycodec_kodak_q1 \
        --dataset kodak \
        --reconstructions D:/paper/outputs/kodak/recon \
        --bitstreams D:/paper/outputs/kodak/bitstreams \
        --codec mycodec \
        --quality 1

If --bitstreams is omitted, PSNR/LPIPS/DISTS/FID are still computed, but bpp
is left empty because the protocol requires actual bitstream bytes.
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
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
from evaluation.io_utils import dataset_path, relative_path, resolve_path, write_json  # noqa: E402
from evaluation.lpips import calculate_lpips  # noqa: E402
from evaluation.psnr import calculate_psnr  # noqa: E402


def _index_files_by_stem(directory: Path) -> dict[str, Path]:
    index = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if path.stem in index:
            raise ValueError(
                f"Duplicate bitstream stem '{path.stem}' in {directory}: "
                f"{index[path.stem]} and {path}"
            )
        index[path.stem] = path
    return index


def _mean(values):
    values = [
        value
        for value in values
        if value is not None and not (isinstance(value, float) and math.isnan(value))
    ]
    return float(sum(values) / len(values)) if values else None


def add_evaluation_options(parser):
    parser.add_argument(
        "--metrics",
        default="psnr,lpips,dists,fid",
        help="Comma-separated metrics; bpp is automatic when --bitstreams is given.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fid-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-progress", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Experiment/run name.")
    parser.add_argument("--dataset", required=True, help="Dataset name or directory.")
    parser.add_argument("--reconstructions", required=True, help="Reconstruction PNG directory.")
    parser.add_argument("--bitstreams", default=None, help="Directory of real bitstream files.")
    parser.add_argument("--codec", default="external", help="Codec label.")
    parser.add_argument("--quality", default="1", help="Quality parameter label.")
    add_evaluation_options(parser)
    summary, _ = evaluate_run(**vars(parser.parse_args()))
    update_index(summary)
    return 0


def evaluate_run(*, name, dataset, reconstructions, output_dir, codec, quality,
                 bitstreams=None, limit=None, metrics="psnr,lpips,dists,fid",
                 device="cpu", fid_batch_size=8, num_workers=0, no_progress=False,
                 experiment_dir=None, dataset_name=None):
    """Write one point. The caller owns the aggregate index."""
    standard = experiment_dir is not None

    metrics = {value.strip().lower() for value in metrics.split(",") if value.strip()}
    unknown = metrics - {"psnr", "lpips", "dists", "fid"}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")

    dataset_dir = dataset_path(dataset)
    dataset_name = dataset_name or dataset_dir.name
    reconstruction_dir = resolve_path(reconstructions)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if not reconstruction_dir.is_dir():
        raise FileNotFoundError(f"Reconstruction directory not found: {reconstruction_dir}")

    originals = index_images_by_stem(dataset_dir)
    reconstructions = index_images_by_stem(reconstruction_dir)
    stems = sorted(originals)
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive.")
        stems = stems[: limit]

    missing = sorted(set(stems) - set(reconstructions))
    if missing:
        raise FileNotFoundError(
            f"Missing reconstructions for {len(missing)} images: {', '.join(missing[:10])}"
        )
    extras = sorted(set(reconstructions) - set(originals))
    if extras and limit is None and not standard:
        raise ValueError(
            f"Reconstruction directory has {len(extras)} images not in the dataset: "
            f"{', '.join(extras[:10])}"
        )

    bitstream_dir = resolve_path(bitstreams) if bitstreams else None
    bitstreams = None
    if bitstream_dir is not None:
        if not bitstream_dir.is_dir():
            raise FileNotFoundError(f"Bitstream directory not found: {bitstream_dir}")
        if standard:
            bitstreams = {stem: bitstream_dir / f"{stem}.bin" for stem in stems}
        else:
            bitstreams = _index_files_by_stem(bitstream_dir)
        missing_bitstreams = sorted(set(stems) - set(bitstreams))
        if missing_bitstreams:
            raise FileNotFoundError(
                f"Missing bitstreams for {len(missing_bitstreams)} images: "
                f"{', '.join(missing_bitstreams[:10])}"
            )

    warnings = []
    if standard and extras:
        warnings.append(f"Reconstruction directory contains {len(extras)} images not in the dataset; FID will be skipped.")
    if bitstreams is None:
        warnings.append(
            "No --bitstreams directory given: bpp is left empty. "
            "The protocol requires actual bitstream bytes for bpp."
        )

    run_name = name
    if not standard and str(quality).isdigit():
        quality = int(quality)
    rows = []
    for stem in tqdm(stems, desc=run_name, unit="image", disable=no_progress):
        reference = load_image_rgb(originals[stem])
        reconstruction = load_image_rgb(reconstructions[stem])
        require_same_shape(reference, reconstruction)
        height, width = reference.shape[:2]

        row = {
            "experiment": run_name,
            "codec": codec,
            "quality": quality,
            "dataset": dataset_name,
            "image": stem,
            "width": width,
            "height": height,
            "bitstream_bytes": None,
            "bpp": None,
            "psnr": None,
            "lpips": None,
            "dists": None,
        }
        if bitstreams is not None:
            bitstream_path = bitstreams[stem]
            row["bitstream_bytes"] = bitstream_path.stat().st_size
            row["bpp"] = calculate_bpp(bitstream_path, width, height)
        if "psnr" in metrics:
            row["psnr"] = calculate_psnr(reference, reconstruction)
        if "lpips" in metrics:
            row["lpips"] = calculate_lpips(reference, reconstruction, device=device)
        if "dists" in metrics:
            row["dists"] = calculate_dists(reference, reconstruction, device=device)
        rows.append(row)

    fid_value = None
    fid_samples = None
    if "fid" in metrics:
        if limit is not None:
            warnings.append("FID skipped because --limit evaluates only a subset.")
        elif extras:
            warnings.append("FID skipped because reconstruction and dataset sets differ.")
        else:
            print("Computing FID...")
            fid_value = calculate_fid(
                dataset_dir,
                reconstruction_dir,
                device=device,
                batch_size=fid_batch_size,
                num_workers=num_workers,
            )
            fid_samples = len(originals)
            if fid_samples < 50:
                warnings.append(
                    f"FID uses only {fid_samples} images; treat it as a sanity check."
                )

    frame = pd.DataFrame(rows)
    output_root = resolve_path(output_dir)
    result_dir = output_root / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = result_dir / "per_image.csv"
    frame.to_csv(per_image_csv, index=False)

    summary = {
        "experiment": run_name,
        "experiment_path": relative_path(experiment_dir or result_dir),
        "codec": codec,
        "quality": quality,
        "dataset": dataset_name,
        "dataset_root": str(dataset_dir) if standard else relative_path(dataset_dir),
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
    if not standard:
        summary["bitstreams_provided"] = bitstreams is not None
    write_json(result_dir / "summary.json", summary)

    print(
        f"{run_name}: images={len(rows)} "
        f"bpp={summary['metrics']['bpp_mean']} "
        f"psnr={summary['metrics']['psnr_mean']} "
        f"lpips={summary['metrics']['lpips_mean']} "
        f"dists={summary['metrics']['dists_mean']} "
        f"fid={fid_value}"
    )
    print(f"Per-image CSV: {per_image_csv}")
    for warning in warnings:
        print(f"Warning: {warning}")
    return summary, frame


def update_index(summary, *, output_root=None):
    standard = "bitstreams_provided" not in summary
    if output_root is None:
        output_root = resolve_path(summary["experiment_path"]).parent
    run_name = summary["experiment"]
    summary_row = {key: summary[key] for key in ("experiment", "codec", "quality", "dataset", "images")}
    summary_row.update(summary["metrics"])
    for key in ("fid_sample_count", "protocol_version", "created_at"):
        summary_row[key] = summary[key]

    global_csv = output_root / "metrics.csv"
    if global_csv.is_file():
        global_frame = pd.read_csv(global_csv)
        global_frame = global_frame[global_frame["experiment"] != run_name]
        global_frame = pd.concat([global_frame, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        global_frame = pd.DataFrame([summary_row])
    sort_columns = ["codec", "quality"] if standard else ["codec"]
    global_frame = global_frame.sort_values(by=sort_columns, kind="stable").reset_index(drop=True)
    global_frame.to_csv(global_csv, index=False)

    global_json = output_root / "metrics.json"
    all_summaries = {}
    if global_json.is_file():
        all_summaries = json.loads(global_json.read_text(encoding="utf-8"))
    all_summaries[run_name] = summary
    write_json(global_json, all_summaries)


if __name__ == "__main__":
    raise SystemExit(main())
