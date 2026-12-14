"""D: evaluate exported ARPC stages and render them in transmission order."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study_report import evaluate, montage, report_parser


def render_stages(originals, points, output, count, quality_only):
    stages = sorted(q for codec, q in points if codec == "arpc")
    for stem in list(originals)[:count]:
        panels = [("Original", originals[stem])]
        for stage in stages:
            point = points["arpc", stage]
            label = f"Stage {stage}"
            if not quality_only:
                label += f"  {point.metrics.at[stem, 'bpp']:.4f} bpp"
            panels.append((label, point.images[stem]))
        montage(panels, output / f"stages_{stem}.png")


def main():
    parser = report_parser(__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Root of exported cumulative stages")
    parser.add_argument("--stages", nargs="+", type=int, required=True, help="Numbers of transmitted scales")
    args = parser.parse_args()
    if len(set(args.stages)) < 2 or len(set(args.stages)) != len(args.stages) or min(args.stages) < 1:
        parser.error("Supply at least two distinct positive stage numbers")
    runs = [("arpc", stage, args.input.resolve() / str(stage)) for stage in sorted(args.stages)]
    originals, points = evaluate(args, runs)
    render_stages(originals, points, args.output, args.count, args.quality_only)


if __name__ == "__main__":
    main()
