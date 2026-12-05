import argparse
from pathlib import Path
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def inspect_dir(label: str, directory: Path):
    print(f"\n=== {label}: {directory} ===")
    if not directory.exists():
        print("MISSING: directory does not exist")
        return False

    files = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        print("EMPTY: no supported images found")
        return False

    bad = []
    for path in files:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            bad.append((path, str(exc)))

    print("Image files:", len(files))
    print("Unreadable files:", len(bad))
    for path, error in bad[:10]:
        print(" -", path, "=>", error)

    return len(bad) == 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    parser.add_argument("--clic", type=Path, default=Path("data/clic2020/test"))
    args = parser.parse_args()

    ok_kodak = inspect_dir("Kodak", args.kodak)
    ok_clic = inspect_dir("CLIC2020 test", args.clic)

    if not (ok_kodak and ok_clic):
        raise SystemExit(
            "\nDataset check incomplete. Confirm paths and place the datasets locally."
        )
    print("\nBoth dataset directories passed basic image checks.")

if __name__ == "__main__":
    main()
