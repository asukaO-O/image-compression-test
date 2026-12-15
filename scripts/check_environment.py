"""Verify the Python environment required by the Week 1 evaluation platform."""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.environment import check_bpg, get_environment_info

# Most packages use their distribution name as the import name.
IMPORT_NAMES = {
    "PyYAML": "yaml",
    "Pillow": "PIL",
    "DISTS-pytorch": "DISTS_pytorch",
    "pytorch-fid": "pytorch_fid",
}


def main() -> int:
    print("=== Runtime ===")
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())

    if not sys.version.startswith("3.12"):
        print("Warning: the pinned environment uses Python 3.12.x.")

    print("\n=== Packages ===")
    failed = False
    info = get_environment_info()
    for name, installed in info["packages"].items():
        version = installed or "NOT INSTALLED"
        print(f"{name}: {version}")
        if version == "NOT INSTALLED":
            failed = True

    print("\n=== Imports ===")
    for package_name in info["packages"]:
        module_name = IMPORT_NAMES.get(package_name, package_name)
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
    for key, value in info["torch"].items():
        print(f"{key}: {value}")
    if "error" in info["torch"]:
        failed = True

    print("\n=== BPG ===")
    bpg_ok, bpg_message = check_bpg()
    print(bpg_message)
    if not bpg_ok:
        print("Warning: BPG is optional for environment setup but required for the BPG baseline.")

    if failed:
        raise SystemExit("\nEnvironment check failed. Install requirements and retry.")

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
