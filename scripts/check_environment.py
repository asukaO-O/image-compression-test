"""Verify the Python environment required by the Week 1 evaluation platform."""

import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PACKAGES = [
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

IMPORTS = [
    ("yaml", "PyYAML"),
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("compressai", "compressai"),
    ("lpips", "lpips"),
    ("DISTS_pytorch", "DISTS-pytorch"),
    ("pytorch_fid", "pytorch-fid"),
]


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def _check_bpg() -> tuple[bool, str]:
    candidates = [
        PROJECT_ROOT / "tools" / "bpg" / "bpgenc.exe",
        PROJECT_ROOT / "tools" / "bpg" / "bpgenc",
    ]
    encoder = next((path for path in candidates if path.is_file()), None)
    if encoder is None:
        found = shutil.which("bpgenc")
        encoder = Path(found) if found else None
    if encoder is None:
        return False, "bpgenc not found (run scripts/install_bpg.py)"

    result = subprocess.run(
        [str(encoder), "-h"],
        capture_output=True,
        text=True,
        check=False,
    )
    text = result.stdout + result.stderr
    first_line = text.strip().splitlines()[0] if text.strip() else "unknown version"
    return result.returncode == 0, first_line


def main() -> int:
    print("=== Runtime ===")
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())

    if not sys.version.startswith("3.12"):
        print("Warning: the pinned environment uses Python 3.12.x.")

    print("\n=== Packages ===")
    failed = False
    for name in PACKAGES:
        version = _version(name)
        print(f"{name}: {version}")
        if version == "NOT INSTALLED":
            failed = True

    print("\n=== Imports ===")
    for module_name, package_name in IMPORTS:
        try:
            __import__(module_name)
            print(f"{package_name}: OK")
        except Exception as exc:
            print(f"{package_name}: FAILED ({type(exc).__name__}: {exc})")
            failed = True

    print("\n=== CompressAI entropy coder ===")
    try:
        import compressai
        import compressai.ans  # noqa: F401

        print("compressai.ans: OK")
        print("available coders:", compressai.available_entropy_coders())
    except Exception as exc:
        print(f"compressai entropy coder: FAILED ({type(exc).__name__}: {exc})")
        failed = True

    print("\n=== PyTorch / CUDA ===")
    try:
        import torch

        print("torch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("CUDA version:", torch.version.cuda)
        print("CUDA device count:", torch.cuda.device_count())
        if torch.cuda.is_available():
            print("CUDA device 0:", torch.cuda.get_device_name(0))
    except Exception as exc:
        print(f"torch: FAILED ({type(exc).__name__}: {exc})")
        failed = True

    print("\n=== BPG ===")
    bpg_ok, bpg_message = _check_bpg()
    print(bpg_message)
    if not bpg_ok:
        print("Warning: BPG is optional for environment setup but required for the BPG baseline.")

    if failed:
        raise SystemExit("\nEnvironment check failed. Install requirements and retry.")

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
