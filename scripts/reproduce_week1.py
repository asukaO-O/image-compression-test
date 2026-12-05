"""Run the complete Week 1 Kodak pipeline with one command."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    PROJECT_ROOT / "configs" / "experiments" / "bpg.yaml",
    PROJECT_ROOT / "configs" / "experiments" / "compressai_hyperprior.yaml",
]


def _run(arguments: list[str], label: str) -> None:
    print(f"\n=== {label} ===")
    subprocess.run(
        [sys.executable, *arguments],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _experiment_info(config_path: Path) -> tuple[str, list[int]]:
    with config_path.open("r", encoding="utf-8") as handle:
        experiment = yaml.safe_load(handle)["experiment"]
    qualities = experiment.get("qualities", [experiment.get("quality", 30)])
    if isinstance(qualities, (int, str)):
        qualities = [qualities]
    return str(experiment["name"]), [int(value) for value in qualities]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test with N images.")
    parser.add_argument("--overwrite", action="store_true", help="Recompress existing outputs.")
    parser.add_argument("--skip-bpg", action="store_true")
    parser.add_argument("--skip-learned", action="store_true")
    parser.add_argument("--prepare-clic", action="store_true", help="Also prepare CLIC2020 test.")
    parser.add_argument("--download-clic", action="store_true", help="Download CLIC2020 archives.")
    parser.add_argument("--skip-environment-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_environment_check:
        _run(["scripts/check_environment.py"], "Environment check")

    _run(["scripts/prepare_dataset.py", "--dataset", "kodak"], "Prepare Kodak")
    if args.prepare_clic:
        clic_args = ["scripts/prepare_dataset.py", "--dataset", "clic2020"]
        if args.download_clic:
            clic_args.append("--download-clic")
        _run(clic_args, "Prepare CLIC2020 test")

    selected_configs = []
    if not args.skip_bpg:
        selected_configs.append(CONFIGS[0])
    if not args.skip_learned:
        selected_configs.append(CONFIGS[1])
    if not selected_configs:
        raise ValueError("Both --skip-bpg and --skip-learned were given; nothing to run.")

    if not args.skip_bpg:
        _run(["scripts/install_bpg.py"], "Install BPG")

    for config_path in selected_configs:
        name, qualities = _experiment_info(config_path)
        compression_args = ["scripts/run_compression.py", "--config", str(config_path)]
        if args.limit is not None:
            compression_args.extend(["--limit", str(args.limit)])
        if args.overwrite:
            compression_args.append("--overwrite")
        _run(compression_args, f"Compress with {config_path.name}")

        for quality in qualities:
            experiment_dir = PROJECT_ROOT / "experiments" / name / f"quality_{quality}"
            evaluate_args = [
                "scripts/evaluate.py",
                "--experiment",
                str(experiment_dir),
                "--dataset",
                "data/kodak",
                "--output-dir",
                "results",
            ]
            if args.limit is not None:
                evaluate_args.extend(["--limit", str(args.limit)])
            _run(evaluate_args, f"Evaluate {name} quality {quality}")

    _run(
        ["scripts/plot_rd_curve.py", "--results", "results/metrics.csv"],
        "Plot RD curves",
    )
    print("\nWeek 1 Kodak pipeline finished. See results/metrics.csv and results/rd_curves/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
