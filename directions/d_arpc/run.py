"""D: run ARPC's demo using the input and checkpoints configured in demo.py."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper_job import run_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="ARPC checkout")
    parser.add_argument("--python", default=sys.executable, help="Absolute path to ARPC Python")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/papers/arpc",
                        help="Log root. ARPC manages its own exports.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    run_job(repo, [args.python, "demo.py"], args.output.resolve() / "demo/run.log",
            dry_run=args.dry_run, required=(repo / "demo.py",))


if __name__ == "__main__":
    main()
