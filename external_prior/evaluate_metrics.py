"""Evaluate outputs only after independent replay. Safe to resume a frozen run."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import sys, csv, time
from pathlib import Path
import torch
from texture_retrieval import OUT, rgb, digest, HEADER

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.dists import calculate_dists
from evaluation.lpips import calculate_lpips
from evaluation.psnr import calculate_psnr
from evaluation.bpp import calculate_bpp
from run_experiment import BASE, save_csv, sse

torch.set_num_threads(6)
folder = OUT / sys.argv[1]
read = lambda path: list(csv.DictReader(path.open(encoding="utf8")))
records = read(folder / "encoder.csv")
logs = {
    s.split()[0]: s.split()[1:]
    for s in (folder / "decoder.log").read_text().splitlines()
}
assert len(records) == len(logs)
for row in records:
    assert logs[row["name"]][:3] == [row[t] for t in ("candidates", "ids", "pixels")]
points = []
for quality in range(3, 7):
    for row in read(Path(f"results/msillm_kodak_q{quality}/per_image.csv")):
        stem = row["image"]
        stream = Path(
            f"experiments/msillm_kodak/quality_{quality}/bitstreams/{stem}.bin"
        )
        assert stream.stat().st_size == int(row["bitstream_bytes"])
        points.append(
            dict(
                quality=quality,
                **{
                    metric: row[metric]
                    for metric in ("image", "bpp", "psnr", "lpips", "dists")
                },
            )
        )

out = folder / "per_image.csv"
import hashlib

signature_file = folder / "metrics_inputs.sha256"
fingerprint = hashlib.sha256()
sources = [
    folder / "encoder.csv",
    OUT / "config.json",
    OUT / "manifest.csv",
    Path(__file__),
    Path(__file__).with_name("texture_retrieval.py"),
]
for image_name in sorted({record["name"].split("_")[0] for record in records}):
    sources.extend(
        [
            Path("data/kodak") / (image_name + ".png"),
            OUT / "base" / (image_name + ".png"),
            BASE / "bitstreams" / (image_name + ".bin"),
        ]
    )
for record in records:
    for subdir, suffix in [("decoded", ".png"), ("streams", ".txp")]:
        sources.append(folder / subdir / (record["name"] + suffix))
for source in sources:
    fingerprint.update(hashlib.sha256(source.read_bytes()).digest())
signature = fingerprint.hexdigest()
if out.exists() and (
    not signature_file.exists() or signature_file.read_text() != signature
):
    raise ValueError(
        "Missing or changed input fingerprint. Start a fresh run with PRIOR_RUN_NAME."
    )
signature_file.write_text(signature)
save_csv(folder / "base_points.csv", points)
done = read(out) if out.exists() else []
seen = {(r["image"], r["group"]) for r in done}
for stem in sorted(set(r["name"].split("_")[0] for r in records)):
    original_rgb = rgb(Path("data/kodak") / (stem + ".png"))
    preview_rgb = rgb(OUT / "base" / (stem + ".png"))
    base = sse(original_rgb, preview_rgb)
    h, w = original_rgb.shape[:2]
    b = BASE / "bitstreams" / f"{stem}.bin"
    bpp = calculate_bpp(b, w, h)
    start = time.perf_counter()
    for r in [None] + [r for r in records if r["name"].startswith(stem + "_")]:
        group = r["name"].split("_")[1] if r else "B0"
        if (stem, group) in seen:
            continue
        if r:
            reconstructed_rgb = rgb(folder / "decoded" / (r["name"] + ".png"))
            assert digest(reconstructed_rgb) == r["pixels"]
            size = (folder / "streams" / (r["name"] + ".txp")).stat().st_size
            assert size == int(r["side"])
        else:
            reconstructed_rgb = preview_rgb
            size = 0
        active = int(r["active"]) if r else 0
        bits = 384 + (14 if group == "B2" else 4) * active if r else 0
        assert (h * w) == 384 * 1024
        delta = int(base - sse(original_rgb, reconstructed_rgb))
        assert delta == (int(r["gain"]) if r else 0)
        result = dict(
            image=stem,
            group=group,
            base_bytes=b.stat().st_size,
            base_bpp=bpp,
            side_bytes=size,
            bpp=bpp + 8 * size / (w * h),
            header_bits=HEADER.size * 8 if r else 0,
            flag_bits=384 if r else 0,
            index_bits=active * (12 if group == "B2" else 2),
            alpha_bits=active * 2,
            pad_bits=(-bits) % 8,
            active=active,
            ratio=active / 384,
            lam=int(r["lam"]) if r else 0,
            sse=int(base) - delta,
            gain=delta,
            psnr=calculate_psnr(original_rgb, reconstructed_rgb),
            lpips=calculate_lpips(original_rgb, reconstructed_rgb),
            dists=calculate_dists(original_rgb, reconstructed_rgb),
            query_ms=float(r["query_ms"]) if r else 0,
            decoder_query_ms=float(logs[r["name"]][3]) if r else 0,
            verified=1,
            zero_keys=int(r["zero"]) if r else 0,
        )
        if not r:
            old = next(z for z in points if z["quality"] == 3 and z["image"] == stem)
            for col in ("psnr", "lpips", "dists", "bpp"):
                if abs(result[col] - float(old[col])) > 1e-5:
                    print("metric drift", stem, col, result[col], old[col])
        done.append(result)
        temporary = out.with_suffix(".csv.tmp")
        save_csv(temporary, done)
        temporary.replace(out)
    print(stem, len(done), round(time.perf_counter() - start, 2), flush=True)
