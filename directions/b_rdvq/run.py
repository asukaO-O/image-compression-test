"""B: run RDVQ real-stream inference with different transmitted slice counts."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper_job import dataset_path, run_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="RDVQ checkout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["kodak", "clic2020_test"], default="kodak")
    parser.add_argument("--slices", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--output", type=Path, help="Log root. RDVQ manages its own exports.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.slices) < 1 or len(set(args.slices)) != len(args.slices):
        parser.error("Supply distinct positive slice counts")
    repo = args.repo.resolve()
    source = dataset_path(args.dataset)
    checkpoint = args.checkpoint.resolve()
    out = args.output.resolve() if args.output else ROOT / "experiments/papers" / args.dataset / "rdvq"
    for level in args.slices:
        env = {
            "TEST_CKPT_PATH": str(checkpoint),
            "TEST_IMAGE_DIR": str(source),
            "TEST_DATASET": "kodak" if args.dataset == "kodak" else "clic",
            "TEST_TRANSFER_SLICES": str(level),
            "SAVE_IMAGES": "1",
            "DISABLE_FID": "1",
        }
        run_job(repo, ["bash", "test_real.sh"], out / str(level) / "run.log",
                environment=env, dry_run=args.dry_run, required=(repo / "test_real.sh", checkpoint, source))


if __name__ == "__main__":
    main()
