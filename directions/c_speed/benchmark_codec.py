"""Benchmark a resident codec on a fixed-size cohort and save real streams."""
import argparse
import importlib
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def measure(operation, value, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = operation(value)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000


def load_codec(factory, quality, device):
    if factory == "hyperprior":
        from models.compressai_codec import CompressAICodec
        from models.bitstream import serialize_learned_bitstream, deserialize_learned_bitstream, CODEC_COMPRESSAI

        adapter = CompressAICodec(quality=quality, device=str(device))
        model = adapter.network

        def encode(x):
            height, width = x.shape[-2:]
            padded = torch.nn.functional.pad(x, (0, -width % 64, 0, -height % 64), mode="replicate")
            data = model.compress(padded)
            return serialize_learned_bitstream(
                strings=data["strings"], shape=data["shape"], original_size=(height, width),
                padded_size=tuple(padded.shape[-2:]), model_id=adapter.model_id,
                quality=quality, codec_id=CODEC_COMPRESSAI,
            )

        def decode(stream):
            data = deserialize_learned_bitstream(stream)
            height, width = data["original_height"], data["original_width"]
            return model.decompress(data["strings"], data["shape"])["x_hat"][:, :, :height, :width]

        return model, encode, decode
    if factory == "msillm":
        from neuralcompression import zoo
        from scripts.msillm_compress import serialize, deserialize

        torch.hub.set_dir(str(ROOT / ".cache/torch/hub"))
        model = getattr(zoo, f"msillm_quality_{quality}")(pretrained=True).to(device).eval()
        model.update()
        cpu = device.type == "cpu"
        if not cpu:
            model.update_tensor_devices("compress")

        def encode(x):
            return serialize(model.compress(x, force_cpu=cpu))

        def decode(stream):
            return model.decompress(deserialize(stream), force_cpu=cpu)

        return model, encode, decode
    module, function = factory.split(":")
    return getattr(importlib.import_module(module), function)(quality, device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", default="hyperprior")
    parser.add_argument("--quality", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, default=ROOT / "data/kodak")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.repeat, args.warmup) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("warmup, repeat and limit must be positive")
    images = sorted(args.input.glob("*.png"))[:args.limit]
    if not images or len({p.stem for p in images}) != len(images):
        parser.error("expected unique PNG inputs")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda")
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device.index or 0)
    model, encode, decode = load_codec(args.factory, args.quality, device)
    model.eval()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for directory in ("reconstructions", "bitstreams"):
        (out / directory).mkdir()
    records = []
    warmed = set()
    for path in images:
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255).to(device)
        shape = tuple(x.shape[-2:])
        if shape not in warmed:
            for _ in range(args.warmup):
                decode(encode(x))
            warmed.add(shape)
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        enc, dec = [], []
        for _ in range(args.repeat):
            stream, elapsed = measure(encode, x, device)
            enc.append(elapsed)
            if not isinstance(stream, bytes) or not stream:
                raise ValueError("encode must return nonempty bytes")
            restored, elapsed = measure(decode, stream, device)
            dec.append(elapsed)
            if restored.shape != x.shape or not torch.isfinite(restored).all():
                raise ValueError(f"Invalid reconstruction for {path}")
            array = restored.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
            del restored
        (out / "bitstreams" / (path.stem + ".bin")).write_bytes(stream)
        Image.fromarray(array).save(out / "reconstructions" / path.name)
        records.append(dict(image=path.stem, height=shape[0], width=shape[1],
                            encode_ms=median(enc), decode_ms=median(dec),
                            peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else None))
    report = dict(factory=args.factory, quality=args.quality, device=str(device),
                  hardware=torch.cuda.get_device_name(device) if gpu else platform.processor(),
                  torch=torch.__version__, parameters=sum(p.numel() for p in model.parameters()),
                  warmup=args.warmup, repeat=args.repeat, records=records)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
