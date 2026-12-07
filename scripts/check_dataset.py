"""Check dataset directories for readability, counts, and duplicate stems."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.image_utils import list_images  # noqa: E402


def inspect_dir(label: str, directory: Path, expected_count: int | None = None) -> bool:
    print(f"\n=== {label}: {directory} ===")
    if not directory.exists():
        print("MISSING: directory does not exist")
        return False

    files = list_images(directory)
    if not files:
        print("EMPTY: no supported images found")
        return False

    stems = Counter(path.stem for path in files)
    duplicates = sorted(stem for stem, count in stems.items() if count > 1)
    unreadable = []
    resolutions = Counter()

    for path in files:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                resolutions[(image.width, image.height)] += 1
        except Exception as exc:
            unreadable.append((path, str(exc)))

    print("Image files:", len(files))
    print("Unreadable files:", len(unreadable))
    for path, error in unreadable[:10]:
        print(" -", path, "=>", error)
    print("Duplicate stems:", len(duplicates))
    for stem in duplicates[:10]:
        print(" -", stem, "=>", stems[stem], "files")
    print("Resolutions:")
    for (width, height), count in sorted(resolutions.items()):
        print(f" - {width}x{height}: {count}")

    if expected_count is not None and len(files) != expected_count:
        print(f"WARNING: expected {expected_count} images, found {len(files)}")

    return len(unreadable) == 0 and not duplicates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kodak", type=Path, default=PROJECT_ROOT / "data" / "kodak")
    parser.add_argument(
        "--clic",
        type=Path,
        default=PROJECT_ROOT / "data" / "clic2020" / "test",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Pass if at least one dataset is usable (useful before CLIC download).",
    )
    args = parser.parse_args()

    ok_kodak = inspect_dir("Kodak", args.kodak, expected_count=24)
    ok_clic = inspect_dir("CLIC2020 test", args.clic, expected_count=428)

    if args.allow_missing:
        if ok_kodak or ok_clic:
            print("\nPartial dataset check passed (--allow-missing).")
            return 0
        raise SystemExit("\nNo usable dataset found.")

    if not (ok_kodak and ok_clic):
        raise SystemExit(
            "\nDataset check incomplete. Confirm paths and place the datasets locally. "
            "Use --allow-missing if you only need Kodak right now."
        )
    print("\nBoth dataset directories passed basic image checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
