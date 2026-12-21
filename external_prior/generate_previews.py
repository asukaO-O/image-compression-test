"""Use only trusted, local MSI1 streams. This runs in .venv-msillm."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import sys, csv, json, time
from pathlib import Path
from prepare_dataset import OUT as out, BASE as base, sha
import torch
from PIL import Image
from torchvision.transforms import ToTensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.msillm_compress import load_codec

torch.set_num_threads(8)
torch.hub.set_dir(str(Path(".cache/torch/hub").resolve()))
cfg = json.loads((out / "config.json").read_text())
assert sha(Path(cfg["weights"])) == cfg["sha256"]
model, encode, decode = load_codec(3, "cpu")


@torch.no_grad()
def process(path, name, ref):
    start = time.perf_counter()
    folder = out / ("references" if ref else "base")
    folder.mkdir(exist_ok=True)
    image = folder / (name + ".png")
    stream = (folder if ref else base / "bitstreams") / (name + ".bin")
    if image.exists() and stream.exists():
        return
    if ref:
        x = ToTensor()(Image.open(path).convert("RGB"))[None]
        stream.write_bytes(encode(x))
        del x
    y = (
        decode(stream.read_bytes())
        .clamp(0, 1)
        .mul(255)
        .round()
        .byte()[0]
        .permute(1, 2, 0)
        .numpy()
    )
    Image.fromarray(y).save(image)
    print(
        name,
        y.shape,
        stream.stat().st_size,
        round(time.perf_counter() - start, 2),
        flush=True,
    )


mode = sys.argv[1]
if mode.startswith("decode"):
    for path in sorted((base / "bitstreams").glob("*.bin"))[
        : 2 if mode == "decode2" else 24
    ]:
        process(None, path.stem, False)
else:
    rows = list(csv.DictReader((out / "manifest.csv").open(encoding="utf8")))
    rows = sorted([r for r in rows if r["order"]], key=lambda r: int(r["order"]))
    for i, r in enumerate(rows[: 2 if mode == "refs2" else 72]):
        process(r["file"], f"r{i:02}", True)
