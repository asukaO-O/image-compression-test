"""A: evaluate one-step CoD outputs and optionally match real rates against Kodak baselines."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study_report import evaluate, report_parser


def main():
    parser = report_parser(__doc__)
    parser.add_argument("--input", type=Path, help="Root containing one directory per point")
    parser.add_argument("--points", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    directory = args.input or ROOT / "experiments/papers" / args.dataset / "cod"
    points = [("cod_one_step", q, directory.resolve() / str(q)) for q in args.points]
    evaluate(args, points)


if __name__ == "__main__":
    main()
