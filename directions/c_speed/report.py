"""C: evaluate quality and plot latency for runs with benchmark.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study_report import evaluate, series_parser, series_points


def timings(path, frame, codec, quality):
    info = json.loads(path.read_text(encoding="utf-8"))
    records = pd.DataFrame(info.pop("records")).set_index("image", verify_integrity=True)
    if set(records.index) != set(frame.index) or info["quality"] != quality:
        raise ValueError(f"Inconsistent benchmark cohort: {path}")
    records = records.loc[frame.index]
    for dim in ("height", "width"):
        if not records[dim].equals(frame[dim]):
            raise ValueError(f"Resolution mismatch: {path}")
    rows = []
    for (height, width), group in records.groupby(["height", "width"]):
        images = frame.loc[group.index]
        rows.append(dict(**info, codec=codec, height=height, width=width, images=len(group),
                         encode_ms=group.encode_ms.mean(), decode_ms=group.decode_ms.mean(),
                         peak_bytes=group.peak_bytes.max(), bpp=images.bpp.mean(),
                         psnr=images.psnr.mean(), lpips=images.lpips.mean(), dists=images.dists.mean()))
    return rows


def scatter(rows, out):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "speed.csv", index=False)
    keys = ["device", "hardware", "height", "width", "warmup", "repeat"]
    for number, (key, group) in enumerate(frame.groupby(keys, dropna=False)):
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in group.itertuples():
            ax.scatter(row.decode_ms, row.psnr, label=f"{row.codec} q{row.quality} ({row.bpp:.3f} bpp)")
        ax.set(xlabel="Decode latency (ms)", ylabel="PSNR (dB)",
               title=f"{key[1]} | {key[3]} x {key[2]} | {key[0]}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"speed_{number}.png", dpi=150)
        plt.close(fig)


def main():
    args = series_parser(__doc__).parse_args()
    _, points = evaluate(args, series_points(args.series))
    if args.quality_only:
        return
    rows = []
    for (codec, quality), point in points.items():
        path = point.directory / "benchmark.json"
        if path.is_file():
            rows.extend(timings(path, point.metrics, codec, quality))
    if rows:
        scatter(rows, args.output)


if __name__ == "__main__":
    main()
