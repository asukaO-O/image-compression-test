"""A: run the one-step CoD checkpoints from GenCodec."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper_job import dataset_path, run_job

RATES = {1: "0039", 2: "0312", 3: "1250"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="GenCodec checkout")
    parser.add_argument("--python", default=sys.executable, help="Absolute path to CoD Python")
    parser.add_argument("--dataset", choices=["kodak", "clic2020_test"], default="kodak")
    parser.add_argument("--points", type=int, nargs="+", choices=RATES, default=list(RATES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.points)) != len(args.points):
        parser.error("Duplicate point")
    repo = args.repo.resolve() / "CoD"
    source = dataset_path(args.dataset)
    out = args.output.resolve() if args.output else ROOT / "experiments/papers" / args.dataset / "cod"
    for point in args.points:
        base = repo / "pretrained/CoD/finetuned_one_step_cod" / f"bpp_0_{RATES[point]}"
        checkpoint, config = base.with_suffix(".pt"), base.with_suffix(".yaml")
        target = out / str(point)
        images = target / "reconstructions"
        command = [args.python, "-m", "downstream.finetuned_one_step_cod", "evaluate",
                   "--ckpt", str(checkpoint), "--config", str(config),
                   "--input", str(source), "--output", str(images)]
        run_job(repo, command, target / "evaluate.log", dry_run=args.dry_run,
                required=(checkpoint, config, source), destinations=(images,))


if __name__ == "__main__":
    main()
