"""Prepare Kodak and CLIC2020 test images under data/ (not committed to Git)."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.image_utils import IMAGE_EXTENSIONS, list_images  # noqa: E402

KODAK_COUNT = 24
KODAK_URL = "https://r0k.us/graphics/kodak/kodak/kodim{index:02d}.png"
KODAK_DIR = PROJECT_ROOT / "data" / "kodak"

CLIC_ARCHIVES = {
    "mobile": "https://data.vision.ee.ethz.ch/cvl/clic/test/CLIC2020Mobile_test.zip",
    "professional": "https://data.vision.ee.ethz.ch/cvl/clic/test/CLIC2020Professional_test.zip",
}
CLIC_DIR = PROJECT_ROOT / "data" / "clic2020" / "test"
CLIC_DOWNLOAD_DIR = PROJECT_ROOT / "data" / "clic2020" / "_downloads"
CLIC_EXPECTED_COUNT = 428
MANIFEST_PATH = PROJECT_ROOT / "configs" / "dataset_manifest.json"

PARALLEL_THRESHOLD = 50 * 1024 * 1024
REQUEST_HEADERS = {"User-Agent": "generative-image-compression-week1/1.0"}

MIN_BYTES = {
    "mobile": 700_000_000,
    "professional": 850_000_000,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_info(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return image.width, image.height


def _remote_size(url: str) -> tuple[int | None, bool]:
    """Return (total_bytes, supports_ranges) using a one-byte range request."""
    request = urllib.request.Request(
        url,
        headers={**REQUEST_HEADERS, "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status == 206:
            content_range = response.headers.get("Content-Range", "")
            if "/" in content_range:
                total = content_range.rsplit("/", 1)[1].strip()
                if total.isdigit():
                    return int(total), True
        content_length = response.headers.get("Content-Length")
        if content_length and content_length.isdigit():
            return int(content_length), False
    return None, False


def _download_chunk(
    url: str,
    start: int,
    end: int,
    path: Path,
    bar: tqdm,
    lock: threading.Lock,
) -> None:
    expected = end - start + 1
    if path.is_file() and path.stat().st_size == expected:
        return

    last_error = None
    for attempt in range(4):
        if path.exists():
            path.unlink()
        try:
            request = urllib.request.Request(
                url,
                headers={**REQUEST_HEADERS, "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"Range request returned HTTP {response.status}, not 206."
                    )
                written = 0
                with path.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        written += len(chunk)
            if written != expected:
                raise RuntimeError(
                    f"Chunk {start}-{end} has {written} bytes, expected {expected}."
                )
            with lock:
                bar.update(expected)
            return
        except Exception as exc:  # retry transient network errors
            last_error = exc
            if path.exists():
                path.unlink()
            time.sleep(min(2**attempt, 8))

    raise RuntimeError(f"Failed to download bytes {start}-{end}: {last_error}")


def _download_parallel(
    url: str,
    destination: Path,
    total: int,
    connections: int,
    progress: bool,
) -> None:
    connections = max(1, int(connections))
    chunk_size = max(
        16 * 1024 * 1024,
        math.ceil(total / max(connections * 4, 1)),
    )
    chunk_dir = destination.with_name(destination.name + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)

    ranges = []
    start = 0
    index = 0
    while start < total:
        end = min(start + chunk_size - 1, total - 1)
        ranges.append((index, start, end, chunk_dir / f"{index:05d}.part"))
        start = end + 1
        index += 1

    completed = 0
    for _, start, end, path in ranges:
        expected = end - start + 1
        if path.is_file() and path.stat().st_size == expected:
            completed += expected

    lock = threading.Lock()
    bar = tqdm(
        total=total,
        initial=completed,
        unit="B",
        unit_scale=True,
        desc=destination.name,
        disable=not progress,
    )
    with bar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as executor:
            futures = [
                executor.submit(_download_chunk, url, start, end, path, bar, lock)
                for _, start, end, path in ranges
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()

    for _, start, end, path in ranges:
        expected = end - start + 1
        if not path.is_file() or path.stat().st_size != expected:
            raise RuntimeError(f"Chunk is incomplete: {path}")

    part_path = destination.with_name(destination.name + ".part")
    with part_path.open("wb") as output:
        for _, _, _, path in ranges:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    if part_path.stat().st_size != total:
        raise RuntimeError(
            f"Assembled file has {part_path.stat().st_size} bytes, expected {total}."
        )
    part_path.replace(destination)
    shutil.rmtree(chunk_dir, ignore_errors=True)


def _download_file(
    url: str,
    destination: Path,
    min_bytes: int = 1024,
    progress: bool = True,
    connections: int = 8,
) -> None:
    """Download with parallel byte ranges for large files and resume support."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size >= min_bytes:
        return

    if min_bytes >= PARALLEL_THRESHOLD and connections > 1:
        try:
            total, supports_ranges = _remote_size(url)
            if total and supports_ranges:
                print(
                    f"Parallel download: {connections} connections, "
                    f"{total / 1e6:.0f} MB"
                )
                _download_parallel(url, destination, total, connections, progress)
                if destination.stat().st_size >= min_bytes:
                    return
        except Exception as exc:
            print(f"Parallel download failed ({exc}); falling back to single stream.")
            shutil.rmtree(
                destination.with_name(destination.name + ".chunks"),
                ignore_errors=True,
            )

    temporary = destination.with_name(destination.name + ".part")
    existing = temporary.stat().st_size if temporary.is_file() else 0
    headers = dict(REQUEST_HEADERS)
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            append = existing > 0 and response.status == 206
            if not append:
                existing = 0
            content_length = response.headers.get("Content-Length")
            total = int(content_length) + existing if content_length else None
            mode = "ab" if append else "wb"
            with temporary.open(mode) as handle:
                bar = tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    desc=destination.name,
                    disable=not progress,
                )
                with bar:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        bar.update(len(chunk))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc

    if not temporary.is_file() or temporary.stat().st_size < min_bytes:
        raise RuntimeError(
            f"Downloaded file is too small: {temporary} "
            f"({temporary.stat().st_size if temporary.exists() else 0} bytes)"
        )
    temporary.replace(destination)


def prepare_kodak(force: bool = False) -> dict:
    KODAK_DIR.mkdir(parents=True, exist_ok=True)
    images: dict[str, dict] = {}
    total_bytes = 0

    for index in range(1, KODAK_COUNT + 1):
        name = f"kodim{index:02d}.png"
        path = KODAK_DIR / name
        try:
            width, height = _image_info(path)
        except Exception:
            width = height = 0

        if force or width == 0 or path.stat().st_size < 100_000:
            print(f"Downloading {name}")
            _download_file(
                KODAK_URL.format(index=index),
                path,
                min_bytes=100_000,
                progress=False,
            )
            width, height = _image_info(path)
        else:
            print(f"Kodak image present: {name} ({width}x{height})")

        if (width, height) not in {(768, 512), (512, 768)}:
            print(f"  Warning: unexpected Kodak resolution {width}x{height} for {name}")

        size = path.stat().st_size
        images[name] = {
            "width": width,
            "height": height,
            "bytes": size,
            "sha256": _sha256(path),
        }
        total_bytes += size

    return {
        "source": KODAK_URL.replace("{index:02d}", "NN"),
        "count": len(images),
        "expected_count": KODAK_COUNT,
        "total_bytes": total_bytes,
        "images": images,
    }


def _download_clic_archives(force: bool = False, connections: int = 8) -> list[Path]:
    CLIC_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in CLIC_ARCHIVES.items():
        filename = Path(url).name
        destination = CLIC_DOWNLOAD_DIR / filename
        if force:
            destination.unlink(missing_ok=True)
            shutil.rmtree(
                destination.with_name(destination.name + ".chunks"),
                ignore_errors=True,
            )
        print(f"CLIC2020 {name} test archive:")
        _download_file(
            url,
            destination,
            min_bytes=MIN_BYTES[name],
            progress=True,
            connections=connections,
        )
        paths.append(destination)
    return paths


def _extract_clic_images(archives: list[Path], target: Path, force: bool) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    existing = list_images(target) if target.exists() else []
    if existing and not force:
        total_bytes = sum(path.stat().st_size for path in existing)
        print(
            f"CLIC2020 images already present: {len(existing)} files. "
            "Use --force to re-extract."
        )
        if len(existing) != CLIC_EXPECTED_COUNT:
            print(
                f"  Warning: expected {CLIC_EXPECTED_COUNT} images, found {len(existing)}."
            )
        return {"count": len(existing), "total_bytes": total_bytes}

    if force:
        for path in existing:
            path.unlink()

    staging = PROJECT_ROOT / "data" / "clic2020" / "_extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    used_names: set[str] = set()
    for archive_path in archives:
        with zipfile.ZipFile(archive_path) as archive:
            image_members = [
                member
                for member in archive.infolist()
                if not member.is_dir()
                and Path(member.filename).suffix.lower() in IMAGE_EXTENSIONS
            ]
            for member in tqdm(
                image_members,
                desc=f"Extracting {archive_path.name}",
                unit="image",
            ):
                name = Path(member.filename).name
                if not name or name.startswith("."):
                    continue
                if name in used_names:
                    prefix = archive_path.stem.replace("CLIC2020", "").replace("_test", "")
                    name = f"{prefix}__{name}"
                if name in used_names:
                    raise ValueError(f"Duplicate image name after prefixing: {name}")
                used_names.add(name)
                destination = staging / name
                with archive.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

    staged = list_images(staging)
    if len(staged) != len(used_names):
        raise RuntimeError("Extracted image count does not match staged filenames.")
    for path in staged:
        _image_info(path)
    for path in staged:
        shutil.move(str(path), str(target / path.name))
    shutil.rmtree(staging)

    images = list_images(target)
    total_bytes = sum(path.stat().st_size for path in images)
    print(f"CLIC2020 test images prepared: {len(images)} files, {total_bytes / 1e9:.2f} GB")
    if len(images) != CLIC_EXPECTED_COUNT:
        print(
            f"  Warning: expected {CLIC_EXPECTED_COUNT} images for the full CLIC2020 "
            f"test split, found {len(images)}."
        )
    return {"count": len(images), "total_bytes": total_bytes}


def prepare_clic(
    archives: list[Path] | None = None,
    download: bool = False,
    force: bool = False,
    connections: int = 8,
) -> dict:
    if not archives:
        if download:
            archives = _download_clic_archives(force=force, connections=connections)
        else:
            candidates = sorted(CLIC_DOWNLOAD_DIR.glob("CLIC2020*_test.zip"))
            if candidates:
                archives = candidates
            else:
                raise FileNotFoundError(
                    "CLIC2020 archives are not available. Download the two official "
                    "test archives with --download-clic, or pass --archive for each zip."
                )

    for archive in archives:
        if not archive.is_file():
            raise FileNotFoundError(f"CLIC archive not found: {archive}")

    records = _extract_clic_images(archives, CLIC_DIR, force=force)
    records["source"] = list(CLIC_ARCHIVES.values())
    records["expected_count"] = CLIC_EXPECTED_COUNT
    records["archives"] = [
        {
            "file": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": _sha256(archive),
        }
        for archive in archives
    ]
    return records


def _write_manifest(new_entries: dict) -> None:
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    if MANIFEST_PATH.exists():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    manifest.setdefault("datasets", {}).update(new_entries)
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["kodak", "clic2020", "all"],
        default="all",
        help="Which dataset to prepare.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download or re-extract.")
    parser.add_argument(
        "--download-clic",
        action="store_true",
        help="Download the two official CLIC2020 test archives (about 1.6 GB).",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        action="append",
        default=None,
        help="Local CLIC2020 test zip; pass once per archive.",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=8,
        help="Parallel HTTP range connections for large CLIC archives.",
    )
    args = parser.parse_args()

    entries = {}
    kodak_ok = True
    clic_ok = True

    if args.dataset in {"kodak", "all"}:
        entry = prepare_kodak(force=args.force)
        entries["kodak"] = entry
        print(f"Kodak ready: {entry['count']} images in {KODAK_DIR}")

    if args.dataset in {"clic2020", "all"}:
        try:
            entry = prepare_clic(
                archives=args.archive,
                download=args.download_clic,
                force=args.force,
                connections=args.connections,
            )
            entries["clic2020_test"] = entry
            print(
                f"CLIC2020 test ready: {entry['count']} images in {CLIC_DIR}"
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            clic_ok = False
            print(f"\nCLIC2020 not prepared: {exc}")
            print("Official archives:")
            for name, url in CLIC_ARCHIVES.items():
                print(f"  {name}: {url}")
            print(
                "Run `python scripts/prepare_dataset.py --dataset clic2020 "
                "--download-clic`, or pass local zips with --archive."
            )

    if entries:
        _write_manifest(entries)
        print(f"\nDataset manifest: {MANIFEST_PATH}")

    if args.dataset == "clic2020":
        return 0 if clic_ok else 1
    if args.dataset == "kodak":
        return 0 if kodak_ok else 1
    return 0 if (kodak_ok or clic_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
