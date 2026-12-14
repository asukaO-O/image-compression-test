"""Plot rate-distortion and rate-perception curves from results/metrics.csv."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


METRICS = [
    ("psnr_mean", "PSNR (dB)"),
    ("lpips_mean", "LPIPS"),
    ("dists_mean", "DISTS"),
    ("fid", "FID"),
]


def _plot_metric(axis, frame: pd.DataFrame, column: str, label: str, annotate: bool) -> None:
    plotted = False
    for codec, group in frame.groupby("codec", sort=True):
        group = group.dropna(subset=["bpp_mean", column]).sort_values("bpp_mean")
        if group.empty:
            continue
        axis.plot(
            group["bpp_mean"],
            group[column],
            marker="o",
            linewidth=1.5,
            label=str(codec),
        )
        if annotate:
            for _, row in group.iterrows():
                axis.annotate(
                    str(row.get("quality", "")),
                    (row["bpp_mean"], row[column]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7,
                    alpha=0.75,
                )
        plotted = True

    axis.set_xlabel("bpp")
    axis.set_ylabel(label)
    axis.grid(True, alpha=0.3)
    if plotted:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "no data", ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/metrics.csv")
    parser.add_argument("--output-dir", default="results/rd_curves")
    parser.add_argument("--dataset", default=None, help="Filter by dataset name.")
    parser.add_argument("--no-annotate", action="store_true", help="Hide quality labels.")
    args = parser.parse_args()

    results_path = _resolve(args.results)
    if not results_path.is_file():
        raise FileNotFoundError(f"Results CSV not found: {results_path}")
    frame = pd.read_csv(results_path)
    required = {"codec", "quality", "bpp_mean", "psnr_mean", "lpips_mean", "dists_mean"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Results CSV is missing columns: {sorted(missing)}")
    if args.dataset:
        if "dataset" not in frame.columns:
            raise ValueError("Results CSV has no dataset column.")
        frame = frame[frame["dataset"] == args.dataset]
    if frame.empty:
        raise RuntimeError("No rows to plot.")

    plot_curves(frame, _resolve(args.output_dir), annotate=not args.no_annotate)
    return 0


def plot_curves(frame, output_dir, annotate=True):
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, (column, label) in zip(axes.flat, METRICS):
        _plot_metric(axis, frame, column, label, annotate)
    figure.suptitle("Rate-distortion / rate-perception curves")
    figure.tight_layout()
    combined_path = output_dir / "rd_curves.png"
    figure.savefig(combined_path, dpi=160)
    plt.close(figure)

    for column, label in METRICS:
        figure, axis = plt.subplots(figsize=(6.4, 4.8))
        _plot_metric(axis, frame, column, label, annotate)
        axis.set_title(label)
        figure.tight_layout()
        figure.savefig(output_dir / f"rd_{column.replace('_mean', '')}.png", dpi=160)
        plt.close(figure)

    print(f"Saved combined RD figure: {combined_path}")
    print(f"Individual figures: {output_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
