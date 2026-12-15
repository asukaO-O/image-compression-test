"""Reproducibility metadata recorded with every experiment and evaluation."""

import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import PROTOCOL_VERSION
from .io_utils import PROJECT_ROOT

PACKAGE_NAMES = [
    "numpy",
    "Pillow",
    "PyYAML",
    "pandas",
    "matplotlib",
    "tqdm",
    "scipy",
    "torch",
    "torchvision",
    "compressai",
    "lpips",
    "DISTS-pytorch",
    "pytorch-fid",
]


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_output(project_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def get_environment_info(project_root: str | Path | None = None) -> dict:
    """Collect software and hardware versions relevant to reproducibility."""
    info = {
        "protocol_version": PROTOCOL_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: package_version(name) for name in PACKAGE_NAMES},
    }

    try:
        import torch

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()),
        }
        if torch.cuda.is_available():
            info["torch"]["device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - diagnostic path
        info["torch"] = {"error": f"{type(exc).__name__}: {exc}"}

    if project_root is not None:
        project_root = Path(project_root)
        info["git_commit"] = _git_output(project_root, "rev-parse", "HEAD")
        info["git_branch"] = _git_output(project_root, "rev-parse", "--abbrev-ref", "HEAD")
        status = _git_output(project_root, "status", "--porcelain")
        info["git_dirty"] = bool(status) if status is not None else None

    return info


def resolve_binary(configured: str | None, program: str) -> str:
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        found = shutil.which(configured)
        if found:
            return found
        raise FileNotFoundError(f"BPG binary not found: {configured}")

    found = shutil.which(program)
    if found:
        return found

    local_dir = PROJECT_ROOT / "tools" / "bpg"
    for name in (f"{program}.exe", program):
        candidate = local_dir / name
        if candidate.is_file():
            return str(candidate.resolve())

    raise FileNotFoundError(
        f"{program} not found. Run `python scripts/install_bpg.py` "
        "or put bpgenc/bpgdec on PATH."
    )


def probe_encoder(encoder: str) -> tuple[bool, str, str | None]:
    try:
        result = subprocess.run(
            [encoder, "-h"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return False, str(exc), None
    match = re.search(r"version\s+([0-9.]+)", result.stdout + result.stderr)
    banner = (result.stdout + result.stderr).strip()
    valid = result.returncode == 0 and "BPG Image Encoder" in banner
    return valid, banner.partition("\n")[0], match.group(1) if match else None


def check_bpg() -> tuple[bool, str]:
    try:
        encoder = resolve_binary(None, "bpgenc")
        resolve_binary(None, "bpgdec")
    except FileNotFoundError as exc:
        return False, str(exc)
    valid, message, _ = probe_encoder(encoder)
    return valid, message
