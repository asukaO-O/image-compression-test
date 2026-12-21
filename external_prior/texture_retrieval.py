"""Shared deterministic retrieval and v1 side-channel. No source image I/O."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import hashlib, struct, time
from prepare_dataset import OUT
import numpy as np
from PIL import Image
from scipy import ndimage as nd

HEADER = struct.Struct(">4s8sB")
SEEDS = (17, 43, 91)


def rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def blocks(array):
    h, w = array.shape[:2]
    array = np.pad(
        array,
        [(0, -h % 32), (0, -w % 32)] + [(0, 0)] * (array.ndim - 2),
        mode="reflect",
    )
    return (
        array.reshape(
            array.shape[0] // 32, 32, array.shape[1] // 32, 32, *array.shape[2:]
        )
        .swapaxes(1, 2)
        .reshape(-1, 32, 32, *array.shape[2:])
    )


def merge(array, h, w):
    return (
        array.reshape(-1, (w + 31) // 32, 32, 32, *array.shape[3:])
        .swapaxes(1, 2)
        .reshape(-1, 32 * ((w + 31) // 32), *array.shape[3:])[:h, :w]
    )


def luma(original_rgb):
    return (
        0.299 * original_rgb[:, :, 0]
        + 0.587 * original_rgb[:, :, 1]
        + 0.114 * original_rgb[:, :, 2]
    )


def high(original_rgb):
    y = luma(original_rgb)
    return y - nd.gaussian_filter(y, 1.2, mode="mirror", radius=5)


def keys(preview_rgb):
    y = luma(preview_rgb)
    dx, dy = [nd.sobel(y, axis=i, mode="mirror") for i in (1, 0)]
    bins = blocks((np.floor(np.arctan2(dy, dx) * 8 / np.pi).astype(int) % 8))
    cell = np.arange(32) // 8
    idx = (
        np.arange(len(bins))[:, None, None] * 128
        + (4 * cell[:, None] + cell) * 8
        + bins
    )
    hist = np.bincount(
        idx.ravel(), weights=blocks(np.hypot(dx, dy)).ravel(), minlength=len(bins) * 128
    ).reshape(-1, 128)
    norm = np.linalg.norm(hist, axis=1, keepdims=True)
    return (hist / np.where(norm == 0, 1, norm)).astype(np.float32)


def top(query_keys, bank_keys):
    # float64 accumulation, fixed 1e-10 score precision and stable ID ties.
    scores = np.round(query_keys.astype(float) @ bank_keys.astype(float).T, 10)
    return np.argsort(-scores, axis=1, kind="stable")[:, :4].astype(np.int32)


def random_table(n, m, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(m, 4, replace=False) for _ in range(n)], np.int32)


def bank(folder):
    bank_keys, residual_bank = [
        np.load(folder / "bank" / f"{s}.npy") for s in ("keys", "values")
    ]
    bank_id = hashlib.sha256(bank_keys.tobytes() + residual_bank.tobytes()).digest()[:8]
    return bank_keys, residual_bank, bank_id


def increments(residual_bank):
    return np.floor(
        residual_bank[:, None].astype(float) * np.arange(1, 5)[None, :, None, None] / 4
        + 0.5
    ).astype(np.int16)


def pack(ids, strength_codes, bank_id, seed):
    bits = "".join(
        "0" if t == 0 else f"1{int(i):0{12 if seed==255 else 2}b}{t-1:02b}"
        for i, t in zip(ids, strength_codes)
    )
    return (
        HEADER.pack(b"TXP1", bank_id, seed)
        + np.packbits(np.fromiter(map(int, bits), np.uint8)).tobytes()
    )


def unpack(data, n, bank_id):
    tag, key, seed = HEADER.unpack_from(data)
    if tag != b"TXP1" or key != bank_id or seed not in (0, 255, *SEEDS):
        raise ValueError("bad library, mode or version")
    bits = "".join(f"{b:08b}" for b in data[HEADER.size :])
    ids = np.zeros(n, int)
    strength_codes = np.zeros(n, int)
    width = 12 if seed == 255 else 2
    i = 0
    for j in range(n):
        if i >= len(bits):
            raise ValueError("truncated")
        i += 1
        if bits[i - 1] == "1":
            if i + width + 2 > len(bits):
                raise ValueError("truncated")
            ids[j] = int(bits[i : i + width], 2)
            i += width
            strength_codes[j] = 1 + int(bits[i : i + 2], 2)
            i += 2
    if len(bits) - i >= 8 or "1" in bits[i:]:
        raise ValueError("bad padding")
    return seed, ids, strength_codes


def render(preview_rgb, residual_bank, ids, strength_codes):
    b = blocks(preview_rgb).astype(np.int16)
    d = np.floor(
        residual_bank[ids].astype(float) * strength_codes[:, None, None] / 4 + 0.5
    ).astype(np.int16)
    return merge(
        np.clip(b + d[..., None], 0, 255).astype(np.uint8), *preview_rgb.shape[:2]
    )


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<i4").tobytes()).hexdigest()


def decode(folder):
    bank_keys, residual_bank, bank_id = bank(folder)
    dest = folder / "decoded"
    dest.mkdir(exist_ok=True)
    for path in sorted((folder / "streams").glob("*.txp")):
        stem, group = path.stem.split("_", 1)
        preview_rgb = rgb(OUT / "base" / f"{stem}.png")
        n = len(blocks(preview_rgb))
        seed, idx, strength_codes = unpack(path.read_bytes(), n, bank_id)
        start = time.perf_counter()
        table = (
            None
            if seed == 255
            else (
                random_table(n, len(residual_bank), seed)
                if seed
                else top(keys(preview_rgb), bank_keys)
            )
        )
        elapsed = 1000 * (time.perf_counter() - start)
        ids = idx if table is None else table[np.arange(n), idx]
        ids[strength_codes == 0] = 0
        y = render(preview_rgb, residual_bank, ids, strength_codes)
        Image.fromarray(y).save(dest / (path.stem + ".png"))
        print(
            path.stem,
            digest([] if table is None else table),
            digest(ids),
            digest(y),
            elapsed,
            flush=True,
        )


if __name__ == "__main__":
    import sys

    decode(OUT / sys.argv[1])
