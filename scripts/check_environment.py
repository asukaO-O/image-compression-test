import platform
import sys
from importlib import metadata

PACKAGES = ["numpy", "Pillow", "PyYAML", "pandas", "tqdm", "matplotlib"]

print("=== Runtime ===")
print("Python:", sys.version.replace("\n", " "))
print("Executable:", sys.executable)
print("Platform:", platform.platform())

print("\n=== Required packages ===")
failed = False
for package in PACKAGES:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")
        failed = True

try:
    import yaml
    print("\nPyYAML import: OK")
except Exception as exc:
    print("\nPyYAML import: FAILED:", exc)
    failed = True

if failed:
    raise SystemExit("\nEnvironment check failed. Install requirements.txt and retry.")

print("\nEnvironment check passed.")
