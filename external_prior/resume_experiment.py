"""Resume first-stage v1 with the same frozen inputs, from project root."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image
from prepare_dataset import OUT

src = Path(__file__).resolve().parent
full = OUT / "full"
os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="2")


def log(message):
    with (OUT / "resume.log").open("a", encoding="utf8") as f:
        print(message, file=f)
    print(message, flush=True)


def step(tool, mode):
    exe = (
        ".venv-msillm/Scripts/python.exe"
        if tool == "generate_previews"
        else sys.executable
    )
    cmd = [exe, "-u", str(src / (tool + ".py")), mode]
    log(f"{time.ctime()} {cmd}")
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf8",
        errors="replace",
    ) as p:
        for line in p.stdout:
            log(line.rstrip())
    if p.returncode:
        raise SystemExit(p.returncode)


def verify(folder):
    count = 0
    for png in sorted(folder.glob("*.png")):
        with Image.open(png) as im:
            im.verify()
        if folder.name == "references":
            b = png.with_suffix(".bin").read_bytes()
            if (
                b[:4] != b"MSI1"
                or len(b) != struct.unpack_from("<4sBIIIII", b)[-1] + 25
            ):
                raise ValueError(png)
        count += 1
    log(f"{folder.name} {count} verified")
    return count


if __name__ == "__main__":
    if (full / "per_image.csv").exists() and not (
        full / "metrics_inputs.sha256"
    ).exists():
        raise ValueError("Legacy results: start a fresh run with PRIOR_RUN_NAME.")
    for stage, folder, count in [("refs", "references", 72), ("decode", "base", 24)]:
        if verify(OUT / folder) < count:
            for b in (OUT / folder).glob("*.bin"):
                if not b.with_suffix(".png").exists():
                    saved = OUT / (b.stem + "_interrupted.bin")
                    if not saved.exists():
                        saved.write_bytes(b.read_bytes())
            step("generate_previews", stage)
            if verify(OUT / folder) != count:
                raise ValueError(folder)
    replay = full / "decoder.log"
    if not replay.exists() or len(replay.read_text().splitlines()) != 216:
        step("run_experiment", "full")
    for tool in (
        "evaluate_metrics",
        "analyze_results",
        "verify_results",
        "compare_rates",
        "analyze_retrieval",
    ):
        step(tool, "full")
    log("Completed formal evaluation")
