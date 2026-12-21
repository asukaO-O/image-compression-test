"""Freeze inputs before inspecting any texture experiment outcomes."""

import csv, hashlib, json, random, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

import os

run_name = os.environ.get("PRIOR_RUN_NAME", "external_prior_v1")
if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
    raise ValueError("Expected a single experiment directory name")
OUT = Path("experiments") / run_name
BASE = Path("experiments/msillm_kodak/quality_3")


def enter_project():
    if not os.environ.get("PRIOR_REPLAY_ROOT"):
        os.chdir(Path(__file__).resolve().parents[1])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect(path):
    from scipy.fft import dctn

    im = Image.open(path).convert("RGB")
    small = np.array(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float)
    coeff = dctn(small, norm="ortho")[:8, :8].flatten()[1:]
    return dict(
        file=path.as_posix(),
        w=im.width,
        h=im.height,
        sha256=sha(path),
        pixels=hashlib.sha256(im.tobytes()).hexdigest(),
        phash="".join(map(str, (coeff > np.median(coeff)).astype(int))),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    tests = [inspect(p) for p in sorted(Path("data/kodak").glob("*.png"))]
    refs = [inspect(p) for p in sorted(Path("data/clic2020/test").rglob("*.png"))]
    assert len(tests) == 24 and len(refs) == 428
    for r in tests:
        stem = Path(r["file"]).stem
        b = BASE / "bitstreams" / f"{stem}.bin"
        p = BASE / "reconstructions" / f"{stem}.png"
        r.update(
            split="test",
            base_bytes=b.stat().st_size,
            base_sha=sha(b),
            preview_sha=sha(p),
        )
    eligible = []
    for r in refs:
        distances = [
            (sum(a != b for a, b in zip(r["phash"], t["phash"])), t["file"])
            for t in tests
        ]
        d, nearest = min(distances)
        r.update(distance=d, nearest=nearest, split="excluded")
        if d > 8 and not any(t["pixels"] == r["pixels"] for t in tests + eligible):
            r.update(split="unused")
            eligible.append(r)
    selected = random.Random(42).sample(eligible, 72)
    for i, r in enumerate(selected):
        r.update(split="bank" if i < 64 else "val", order=i)
    rows = tests + refs
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)
    weights = Path(".cache/torch/hub/checkpoints/msillm_target_0.14bpp.ckpt")
    cfg = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        weights=str(weights),
        sha256=sha(weights),
        split_seed=42,
        phash_threshold=8,
        block=32,
        bank_per_image=64,
        bank_seed=42,
        sigma=1.2,
        radius=5,
        gradient="Sobel reflect101",
        K=4,
        seeds=[17, 43, 91],
        alpha=[0, 0.25, 0.5, 0.75, 1],
        lambda_grid=[0, 64, 128, 256, 512, 1024, 2048, 4096],
        selection="maximize pooled validation SSE gain under 0.002 auxiliary bpp including header and padding, tie smaller lambda, fallback lowest rate",
        protocol=1,
        quality=3,
    )
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))
    print(len(eligible), min(r["distance"] for r in refs), tests[0], flush=True)


if __name__ == "__main__":
    enter_project()
    main()
