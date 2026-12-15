"""Evaluate real-stream experiments and compare matched cohorts."""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import PROTOCOL_VERSION
from evaluation.image_utils import index_images_by_stem
from scripts.evaluate_external import _index_files_by_stem, evaluate_run
from evaluation.io_utils import dataset_path

BASELINES = {"bpg": ("bpg", [22, 27, 32, 37]),
             "compressai": ("compressai_bmshj2018_hyperprior", [1, 2, 3, 4]),
             "msillm": ("msillm", [3, 4, 5, 6])}


@dataclass
class Point:
    directory: Path
    metrics: pd.DataFrame
    images: dict[str, Path]


def montage(paths, output):
    with Image.open(paths[0][1]) as original:
        width, height = original.size
    canvas = Image.new("RGB", (width * len(paths), height + 38), "#152538")
    draw = ImageDraw.Draw(canvas)
    for i, (label, path) in enumerate(paths):
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Size mismatch: {path}")
            canvas.paste(image.convert("RGB"), (i * width, 38))
        draw.text((i * width + 12, 8), label, fill="white", font_size=18)
    canvas.save(output)


def compare(originals, points, out, target, tolerance, count):
    matches = []
    for stem in originals:
        anchor = points[target].metrics.at[stem, "bpp"]
        best = {}
        for (codec, q), point in points.items():
            if codec == target[0]:
                continue
            rate = point.metrics.at[stem, "bpp"]
            gap = abs(rate / anchor - 1)
            if gap <= tolerance and (codec not in best or gap < best[codec][0]):
                best[codec] = (gap, q, rate, point.images[stem])
        if best:
            matches.append((-len(best), max(v[0] for v in best.values()), stem, best))
    rows = []
    for _, _, stem, best in sorted(matches)[:count]:
        rate = points[target].metrics.at[stem, "bpp"]
        panels = [("Original", originals[stem]),
                  (f"{target[0]} q{target[1]}  {rate:.4f} bpp", points[target].images[stem])]
        for codec, (gap, q, actual, path) in best.items():
            panels.append((f"{codec} q{q}  {actual:.4f} bpp", path))
            rows.append(dict(image=stem, target=target[0], target_q=target[1], target_bpp=rate,
                             codec=codec, quality=q, bpp=actual, relative_gap=gap))
        montage(panels, out / f"match_{stem}.png")
    if not rows:
        raise ValueError("No matches within the requested per-image bpp tolerance")
    pd.DataFrame(rows).to_csv(out / "matches.csv", index=False)


def report_parser(description):
    """Common options for a single dataset and measurement protocol."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=["kodak", "clic2020_test"], default="kodak")
    parser.add_argument("--baselines", action="store_true", help="Include cached full Kodak baselines")
    parser.add_argument("--quality-only", action="store_true", help="Evaluate reconstructions without bitrate")
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--target", nargs=2, metavar=("CODEC", "Q"), help="Match individual images by bpp")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=.1)
    parser.add_argument("--paper", type=Path)
    return parser


def series_parser(description):
    parser = report_parser(description)
    parser.add_argument("--series", action="append", nargs=3, metavar=("CODEC", "POINTS", "ROOT"), default=[])
    return parser


def series_points(series):
    for codec, values, directory in series:
        if not codec.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"Invalid codec label: {codec}")
        for q in map(int, values.split(",")):
            yield codec, q, Path(directory).resolve() / str(q)


def evaluate(args, experiments):
    """Evaluate (codec, quality, directory) tuples and return aligned image data."""
    if args.quality_only and (args.baselines or args.target or args.paper):
        raise ValueError("Quality-only runs cannot be used for rate comparisons")
    if args.count < 1 or not 0 <= args.tolerance < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Invalid count, tolerance or limit")
    if args.baselines and (args.dataset != "kodak" or args.limit is not None):
        raise ValueError("Cached baselines cover full Kodak only")
    source = dataset_path(args.dataset)
    files = index_images_by_stem(source)
    if len(files) != {"kodak": 24, "clic2020_test": 428}[args.dataset]:
        raise ValueError(f"Unexpected dataset size: {len(files)}")
    originals = {stem: files[stem] for stem in sorted(files)[:args.limit]}
    runs = []
    if args.baselines:
        for codec, (prefix, values) in BASELINES.items():
            for q in values:
                runs.append((codec, q, ROOT / f"experiments/{prefix}_kodak/quality_{q}",
                             ROOT / f"results/{prefix}_kodak_q{q}"))
    runs.extend((codec, q, directory, None) for codec, q, directory in experiments)
    keys = {(codec, q) for codec, q, _, _ in runs}
    if not runs or len(keys) != len(runs):
        raise ValueError("Supply distinct codec/quality points")
    if args.target:
        target = args.target[0], int(args.target[1])
        if target not in keys or not any(codec != target[0] for codec, _ in keys):
            raise ValueError("Matching needs a target point and at least one other codec")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    points, summaries = {}, []
    for codec, q, directory, cached in runs:
        name = f"{codec}_{args.dataset}_q{q}"
        paths = index_images_by_stem(directory / "reconstructions")
        streams = {} if args.quality_only else _index_files_by_stem(directory / "bitstreams")
        if set(paths) != set(originals) or (not args.quality_only and set(streams) != set(originals)):
            raise ValueError(f"Expected an exact set of images and streams in {directory}")
        if any(path.stat().st_size == 0 for path in streams.values()):
            raise ValueError(f"Empty bitstream in {directory}")
        if cached is None:
            summary, frame = evaluate_run(
                name=name, dataset=args.dataset, codec=codec, quality=q,
                reconstructions=directory / "reconstructions",
                bitstreams=None if args.quality_only else directory / "bitstreams",
                output_dir=out / "evaluations", limit=args.limit,
            )
        else:
            summary = json.loads((cached / "summary.json").read_text(encoding="utf-8"))
            frame = pd.read_csv(cached / "per_image.csv", dtype={"image": str})
        frame = frame.set_index("image", verify_integrity=True)
        if (set(frame.index) != set(originals) or summary["protocol_version"] != PROTOCOL_VERSION
                or summary["images"] != len(originals) or summary["codec"] != codec or int(summary["quality"]) != q):
            raise ValueError(f"Inconsistent evaluation: {cached}")
        for stem, stream in streams.items():
            if frame.at[stem, "bitstream_bytes"] != stream.stat().st_size:
                raise ValueError(f"Stream changed since evaluation: {stream}")
        points[codec, q] = Point(directory, frame, paths)
        summaries.append(dict(experiment=name, codec=codec, quality=q, dataset=args.dataset,
                              images=len(frame), protocol_version=PROTOCOL_VERSION, **summary["metrics"]))
    table = pd.DataFrame(summaries)
    table.to_csv(out / "metrics.csv", index=False)
    if not args.quality_only:
        from scripts.plot_rd_curve import plot_curves
        plot_curves(table, out / "curves")
    if args.target:
        compare(originals, points, out, target, args.tolerance, args.count)
    if args.paper:
        paper = pd.read_csv(args.paper)
        keys = ["dataset", "codec", "quality"]
        merged = table.merge(paper, on=keys, suffixes=("", "_paper"), validate="one_to_one")
        if len(merged) != len(paper) or merged.empty or args.limit:
            raise ValueError("Paper comparisons require matching full-dataset points")
        for metric in ("bpp_mean", "psnr_mean", "lpips_mean", "dists_mean", "fid"):
            if metric in paper:
                merged[f"delta_{metric}"] = merged[metric] - merged[metric + "_paper"]
        merged.to_csv(out / "paper_delta.csv", index=False)
    return originals, points


def main():
    args = series_parser(__doc__).parse_args()
    evaluate(args, series_points(args.series))


if __name__ == "__main__":
    main()
