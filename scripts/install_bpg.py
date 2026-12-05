"""Download the official BPG 0.9.8 Windows binaries into tools/bpg."""

import argparse
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BPG_VERSION = "0.9.8"
BPG_URL = f"https://bellard.org/bpg/bpg-{BPG_VERSION}-win64.zip"
TOOLS_DIR = PROJECT_ROOT / "tools"
TARGET_DIR = TOOLS_DIR / "bpg"


def _valid_bpg() -> bool:
    encoder = TARGET_DIR / "bpgenc.exe"
    decoder = TARGET_DIR / "bpgdec.exe"
    if not encoder.is_file() or not decoder.is_file():
        return False
    result = subprocess.run(
        [str(encoder), "-h"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and "BPG Image Encoder" in (result.stdout + result.stderr)


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.infolist():
        member_path = (destination / member.filename).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise ValueError(f"Unsafe path in BPG archive: {member.filename}")
    archive.extractall(destination)


def install(force: bool = False) -> int:
    system = platform.system()
    if system != "Windows":
        found = shutil.which("bpgenc")
        if found:
            print(f"Found bpgenc on PATH: {found}")
            print("Non-Windows systems must install bpgenc/bpgdec separately.")
            return 0
        print("Automatic BPG installation is implemented for Windows only.")
        print("Install bpgenc/bpgdec with your package manager and put them on PATH.")
        return 1

    if _valid_bpg() and not force:
        print(f"BPG {BPG_VERSION} already installed at {TARGET_DIR}")
        return 0

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gic_bpg_install_") as tmp:
        tmp = Path(tmp)
        archive_path = tmp / f"bpg-{BPG_VERSION}-win64.zip"
        print(f"Downloading {BPG_URL}")
        request = urllib.request.Request(
            BPG_URL,
            headers={"User-Agent": "generative-image-compression-week1/1.0"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            archive_path.write_bytes(response.read())
        if archive_path.stat().st_size < 5_000_000:
            raise RuntimeError("Downloaded BPG archive is unexpectedly small.")

        extract_dir = tmp / "extract"
        extract_dir.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            _safe_extract(archive, extract_dir)

        if not (extract_dir / "bpgenc.exe").is_file():
            raise RuntimeError("BPG archive does not contain bpgenc.exe.")

        staging = tmp / "staging"
        staging.mkdir()
        for item in extract_dir.iterdir():
            shutil.move(str(item), str(staging / item.name))

        if TARGET_DIR.exists():
            shutil.rmtree(TARGET_DIR)
        shutil.move(str(staging), str(TARGET_DIR))

    if not _valid_bpg():
        raise RuntimeError("BPG binaries were extracted but the version check failed.")
    print(f"Installed BPG {BPG_VERSION} at {TARGET_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Reinstall even if present.")
    args = parser.parse_args()
    return install(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
