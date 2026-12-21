"""Replay with a new working directory containing no originals or encoder decisions."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
from prepare_dataset import BASE, OUT

src = Path(__file__).resolve().parent
base = BASE / "bitstreams"
full = OUT / "full"
env = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="2",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUTF8="1",
    PYTHONPATH="",
    PRIOR_REPLAY_ROOT="1",
)
cfg = json.loads((OUT / "config.json").read_text())
weight = Path(cfg["weights"])
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    receive = root / OUT / "full"
    shutil.copytree(base, root / base)
    shutil.copytree(full / "streams", receive / "streams")
    (receive / "bank").mkdir()
    for name in ["keys.npy", "values.npy"]:
        shutil.copyfile(full / "bank" / name, receive / "bank" / name)
    (root / weight).parent.mkdir(parents=True)
    shutil.copyfile(weight, root / weight)
    (root / OUT / "config.json").write_text(
        json.dumps({key: cfg[key] for key in ["sha256", "weights"]})
    )
    # Source and model imports live in the existing installation. Only the received files
    # are staged here. No project-relative original data or preview PNGs are available.
    for exe, script, arg in [
        (".venv-msillm/Scripts/python.exe", "generate_previews.py", "decode"),
        (sys.executable, "texture_retrieval.py", "full"),
    ]:
        with (full / ("recheck_" + script + ".log")).open("w") as out:
            subprocess.run(
                [str(Path(exe).resolve()), str(src / script), arg],
                cwd=root,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    # Only the parent inspects sender records after the two child processes have exited.
    logs = {
        line.split()[0]: line.split()[1:4]
        for line in (full / "recheck_texture_retrieval.py.log").read_text().splitlines()
    }
    results = []
    for path in sorted((root / OUT / "base").glob("*.png")):
        with Image.open(path) as a, Image.open(OUT / "base" / path.name) as b:
            assert a.size == b.size and a.tobytes() == b.tobytes()
    assert len(list((root / OUT / "base").glob("*.png"))) == 24
    for r in csv.DictReader((full / "encoder.csv").open()):
        name = r["name"]
        assert logs[name] == [r[k] for k in ("candidates", "ids", "pixels")]
        path = receive / "decoded" / (name + ".png")
        with Image.open(path) as a, Image.open(full / "decoded" / path.name) as b:
            assert a.size == b.size and a.tobytes() == b.tobytes()
            results.append([name, hashlib.sha256(a.tobytes()).hexdigest()])
    assert len(results) == len(logs) == 216
    with (full / "replay.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["name", "verified_rgb_sha256"])
        w.writerows(results)
    print("24 base and 216 side decodes passed in fresh working directory")
