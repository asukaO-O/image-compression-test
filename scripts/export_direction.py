"""Export the shared benchmark and one research direction into a fresh directory."""
import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tracks = {path.parent.name: path.parent for path in (ROOT / "directions").glob("*/run.py")}
    parser.add_argument("direction", choices=sorted(tracks))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(ROOT):
        parser.error("Choose a new directory outside this checkout.")

    files = [ROOT / name for name in (
        ".gitignore", "README.md", "requirements.txt", "requirements.lock.txt", "environment.yml",
    )]
    for folder in ("scripts", "tests", "models", "evaluation", "configs", "docs"):
        files.extend((ROOT / folder).glob("*"))
    files.extend((ROOT / "configs/experiments").glob("*.yaml"))
    files.extend(tracks[args.direction].glob("*"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        project = Path(staging) / "project"
        for source in files:
            if source == Path(__file__).resolve() or not source.is_file() or source.is_symlink():
                continue
            if source.name != ".gitignore" and source.suffix not in {
                ".py", ".md", ".yaml", ".yml", ".json", ".bat", ".txt"
            }:
                continue
            target = project / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        project.rename(destination)
    print(f"Exported {args.direction} to {destination}")


if __name__ == "__main__":
    main()
