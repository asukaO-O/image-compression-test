"""Check hashes, byte accounting and full-library decisions with a second implementation."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import csv, json, platform, sys, subprocess
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from texture_retrieval import OUT, bank, rgb, blocks, unpack
from prepare_dataset import sha, BASE

folder = OUT / sys.argv[1]
k, v, ident = bank(folder)
records = pd.read_csv(folder / "per_image.csv")
meta = json.loads((OUT / "config.json").read_text())
assert meta["sha256"] == sha(Path(meta["weights"]))
rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf8")))
refs = sorted([r for r in rows if r["order"]], key=lambda r: int(r["order"]))
count = 2 if folder.name == "smoke" else 72
for r in refs[:count]:
    assert sha(Path(r["file"])) == r["sha256"]
if folder.name == "full":
    pairs = []
    for i, r in enumerate(refs):
        stream = OUT / "references" / f"r{i:02}.bin"
        preview = stream.with_suffix(".png")
        with Image.open(preview) as im:
            assert im.size == (int(r["w"]), int(r["h"]))
            im.verify()
        pairs.append(
            [i, r["file"], r["split"], stream.stat().st_size, sha(stream), sha(preview)]
        )
    with (OUT / "reference_pairs.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["order", "file", "split", "bytes", "msi_sha256", "decoded_sha256"]
        )
        writer.writerows(pairs)
for r in rows:
    if r["split"] == "test":
        assert sha(Path(r["file"])) == r["sha256"]
        stem = Path(r["file"]).stem
        assert sha(BASE / "bitstreams" / (stem + ".bin")) == r["base_sha"]
        assert sha(BASE / "reconstructions" / (stem + ".png")) == r["preview_sha"]
for r in records.itertuples():
    assert (
        sum([r.header_bits, r.flag_bits, r.index_bits, r.alpha_bits, r.pad_bits])
        == r.side_bytes * 8
    )
    if r.group != "B0":
        mode, idx, a = unpack(
            (folder / "streams" / f"{r.image}_{r.group}.txp").read_bytes(), 384, ident
        )
        assert (a > 0).sum() == r.active
        assert mode == (
            255
            if r.group == "B2"
            else 0 if r.group in ["B3", "B4"] else int(r.group.split("s")[1])
        )
assert len(records) == len(records[["image", "group"]].drop_duplicates())
assert (records.gain >= 0).all()
assert len(k) == len(v) == (128 if count == 2 else 4096)
assert (pd.read_csv(folder / "bank/entries.csv").groupby("file").size() == 64).all()
# Scalar definition vectorized over all IDs for one predetermined block per image.
checks = []
for i, stem in enumerate(sorted(records.image.unique())):
    j = (17 + 137 * i) % 384
    p = blocks(rgb(OUT / "base" / (stem + ".png")))[j].astype(float)
    x = blocks(rgb("data/kodak/" + stem + ".png"))[j].astype(float)
    errors = []
    for sub in np.array_split(v, len(v) // 64):
        y = np.floor(
            0.5
            + p
            + sub[:, None, :, :, None].astype(float)
            * np.arange(1, 5)[None, :, None, None, None]
            / 4
        ).clip(0, 255)
        errors.append(((y - x) ** 2).sum((2, 3, 4)))
    error = np.concatenate(errors)
    best = np.unravel_index(error.argmin(), error.shape)
    expected = max(0, int(((p - x) ** 2).sum() - error.min()))
    chosen, _, t, gain = np.load(folder / (stem + ".npz"))["B2"][j]
    assert expected == gain and (not gain or best == (chosen, t - 1))
    checks.append([stem, j, int(chosen), int(t), expected])
info = dict(
    python=platform.python_version(),
    packages={
        p: version(p)
        for p in [
            "numpy",
            "scipy",
            "pandas",
            "Pillow",
            "torch",
            "torchvision",
            "lpips",
            "DISTS-pytorch",
            "matplotlib",
        ]
    },
    codec=subprocess.check_output(
        [
            ".venv-msillm/Scripts/python.exe",
            "-c",
            "import sys,importlib.metadata as m;print(sys.version,{p:m.version(p) for p in ['torch','torchvision','compressai','neuralcompression','numpy','Pillow']})",
        ],
        text=True,
    ),
    gcc=subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip(),
    weights={
        p.name: sha(p)
        for p in (Path.home() / ".cache/torch/hub/checkpoints").glob("*.pth")
        if p.name.startswith(("alexnet", "vgg16"))
    },
    library=ident.hex(),
    exact_checks=checks,
    original_files="unchanged",
)
(folder / "audit.json").write_text(json.dumps(info, indent=2))
print(
    "Verified",
    len(checks),
    "independent full searches, hashes, stream fields and rates",
)
