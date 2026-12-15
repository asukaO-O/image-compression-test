"""Evaluate one experiment directory and update results/metrics.{csv,json}."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.io_utils import resolve_path
from scripts.evaluate_external import add_evaluation_options, evaluate_run, update_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, help="Experiment directory.")
    parser.add_argument("--dataset", default=None, help="Dataset name or directory.")
    add_evaluation_options(parser)
    args = vars(parser.parse_args())
    experiment_dir = resolve_path(args.pop("experiment"))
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

    dataset_value = args.pop("dataset") or experiment_info.get("dataset_root") or experiment_info.get("dataset")
    if not dataset_value:
        raise ValueError("Dataset not specified. Pass --dataset or create experiment.json.")
    summary, _ = evaluate_run(
        name=run_name,
        codec=codec,
        quality=quality,
        dataset=str(dataset_value),
        dataset_name=experiment_info.get("dataset"),
        experiment_dir=experiment_dir,
        reconstructions=experiment_dir / "reconstructions",
        bitstreams=experiment_dir / "bitstreams",
        **args,
    )
    output = resolve_path(args["output_dir"])
    update_index(summary, output_root=output)
    print(f"Summary: {output / run_name / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
