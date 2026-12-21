"""Encoder, validation and post-decode audit. Run from project root."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import sys, json, csv, ctypes, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from prepare_dataset import BASE
from texture_retrieval import (
    OUT,
    HEADER,
    SEEDS,
    bank,
    blocks,
    high,
    rgb,
    keys,
    top,
    random_table,
    increments,
    pack,
    unpack,
    render,
    digest,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.psnr import calculate_psnr

cfg = json.loads((OUT / "config.json").read_text())
rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf8")))
refs = sorted([r for r in rows if r["order"]], key=lambda r: int(r["order"]))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pair(i):
    original_rgb = rgb(refs[i]["file"])
    preview_rgb = rgb(OUT / "references" / f"r{i:02}.png")
    assert original_rgb.shape == preview_rgb.shape
    return original_rgb, preview_rgb


def build(folder, count):
    dest = folder / "bank"
    dest.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(cfg["bank_seed"])
    feature_batches, residual_batches, source = [], [], []
    for i in range(count):
        original_rgb, preview_rgb = pair(i)
        bank_keys = keys(preview_rgb)
        h, w = preview_rgb.shape[:2]
        row, col = np.divmod(np.arange(len(bank_keys)), (w + 31) // 32)
        valid = (row < h // 32) & (col < w // 32) & (bank_keys.sum(1) > 0)
        idx = rng.choice(np.flatnonzero(valid), 64, replace=False)
        feature_batches.append(bank_keys[idx])
        residual_batches.append(
            blocks(high(original_rgb) - high(preview_rgb))[idx].astype(np.float32)
        )
        for j in idx:
            source.append(
                dict(
                    id=len(source),
                    file=refs[i]["file"],
                    x=32 * col[j],
                    y=32 * row[j],
                    zero_blocks=int((bank_keys.sum(1) == 0).sum()),
                )
            )
    np.save(dest / "keys.npy", np.concatenate(feature_batches))
    np.save(dest / "values.npy", np.concatenate(residual_batches))
    save_csv(dest / "entries.csv", source)
    bank_keys, residual_bank, key = bank(folder)
    print("bank", len(bank_keys), key.hex(), flush=True)


def sse(original_rgb, preview_rgb):
    return np.square(original_rgb.astype(np.int32) - preview_rgb, dtype=np.int32).sum(
        dtype=np.int64
    )


def patches(original_rgb, preview_rgb):
    xb, pb = blocks(original_rgb).astype(np.int16), blocks(preview_rgb).astype(np.int16)
    h, w = original_rgb.shape[:2]
    mask = np.zeros(((h + 31) // 32 * 32, (w + 31) // 32 * 32), bool)
    mask[:h, :w] = True
    valid = blocks(mask)[..., None]
    base = np.square(xb - pb, dtype=np.int32).sum((1, 2, 3), where=valid)
    return xb, pb, valid, base


def select(data, residual_increments, table):
    original_rgb, preview_rgb, valid, base = data
    opt = []
    for i in range(0, len(table), 32):
        sl = slice(i, i + 32)
        cand = np.clip(
            preview_rgb[sl, None, None] + residual_increments[table[sl], ..., None],
            0,
            255,
        )
        err = np.square(cand - original_rgb[sl, None, None], dtype=np.int32)
        opt.append(
            err.sum((3, 4, 5), where=valid[sl, None, None]).reshape(len(cand), -1)
        )
    scores = np.concatenate(opt)
    best = scores.argmin(1)
    return base - scores.min(1), best // 4, best % 4 + 1


def exhaustive(data, residual_increments):
    original_rgb, preview_rgb, valid, base = data
    assert valid.all()
    values = np.ascontiguousarray(
        np.repeat(residual_increments.reshape(-1, 1024), 3, axis=1)
    )
    original_rgb, preview_rgb = map(np.ascontiguousarray, (original_rgb, preview_rgb))
    result = np.column_stack((base, base * 0 - 1)).astype(np.int32)
    lib = ctypes.CDLL(str((OUT / "oracle.dll").resolve()))
    fn = lib.search
    fn.restype = None
    fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4

    def worker(idx):
        if len(idx):
            i = int(idx[0])
            fn(
                len(idx),
                len(values),
                original_rgb[i:].ctypes.data,
                preview_rgb[i:].ctypes.data,
                values.ctypes.data,
                result[i:].ctypes.data,
            )

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, np.array_split(np.arange(len(original_rgb)), 8)))
    best = result[:, 1]
    return base - result[:, 0], np.maximum(best, 0) // 4, best % 4 + 1


def validate(folder, bank_keys, residual_increments):
    stats = []
    for i in range(64, 72):
        original_rgb, preview_rgb = pair(i)
        gain, _, _ = select(
            patches(original_rgb, preview_rgb),
            residual_increments,
            top(keys(preview_rgb), bank_keys),
        )
        for rate_penalty in cfg["lambda_grid"]:
            use = gain > 4 * rate_penalty
            bits = 8 * (HEADER.size + (len(use) + 4 * int(use.sum()) + 7) // 8)
            stats.append(
                dict(
                    image=i,
                    lam=rate_penalty,
                    gain=int(gain[use].sum()),
                    bits=bits,
                    pixels=original_rgb.shape[0] * original_rgb.shape[1],
                )
            )
    save_csv(folder / "validation.csv", stats)
    # Fixed budget set before looking at Kodak; choose most gain within it.
    choices = []
    for rate_penalty in cfg["lambda_grid"]:
        arr = [s for s in stats if s["lam"] == rate_penalty]
        rate = sum(s["bits"] for s in arr) / sum(s["pixels"] for s in arr)
        choices.append((rate, sum(s["gain"] for s in arr), rate_penalty))
    ok = [a for a in choices if a[0] <= 0.002]
    rate_penalty = max(ok, key=lambda a: (a[1], -a[2]))[2] if ok else min(choices)[2]
    (folder / "lambda.json").write_text(
        json.dumps(dict(grid=choices, selected=rate_penalty), indent=2)
    )
    return rate_penalty


def test(residual_increments, bank_id):
    a = np.array([0, 1, 2, 3, 4, 0, 0])
    ids = np.array([0, 0, 1, 2, 3, 0, 0])
    for strength in range(1, 5):
        aa = np.where(a, strength, 0)
        b = pack(ids, aa, bank_id, 0)
        _, j, t = unpack(b, len(a), bank_id)
        assert np.array_equal(j, ids) and np.array_equal(t, aa)
    for bad in [
        b[:-1],
        b + b"\0",
        b[:-1] + bytes([b[-1] | 1]),
        b"Z" + b[1:],
        b[:4] + bytes([b[4] ^ 1]) + b[5:],
    ]:
        try:
            unpack(bad, len(a), bank_id)
        except ValueError:
            continue
        raise AssertionError("invalid stream accepted")
    for val, nbytes in [(0, 48), (1, 240)]:
        z = np.zeros(384, int)
        stream_bytes = pack(z, z + val, bank_id, 0)
        assert (
            len(stream_bytes) == HEADER.size + nbytes
            and (unpack(stream_bytes, 384, bank_id)[2] == val).all()
        )
    assert top(np.ones((1, 128)), np.ones((6, 128))).tolist() == [[0, 1, 2, 3]]
    original_rgb = np.zeros((33, 39, 3), np.uint8)
    preview_rgb = original_rgb + 2
    data = patches(original_rgb, preview_rgb)
    assert data[-1].sum() == sse(original_rgb, preview_rgb)
    gain, rank, t = select(
        data, np.full((4, 4, 32, 32), -2, np.int16), np.tile(np.arange(4), (4, 1))
    )
    assert np.array_equal(gain, data[-1]) and not rank.any() and (t == 1).all()
    rng = np.random.default_rng(1)
    data = patches(
        *[rng.integers(0, 256, (32, 96, 3), dtype=np.uint8) for _ in range(2)]
    )
    sub = residual_increments[:128]
    g, r, t = exhaustive(data, sub)
    gg, rr, tt = select(data, sub, np.tile(np.arange(len(sub)), (3, 1)))
    active = g > 0
    assert (
        np.array_equal(g, gg.clip(0))
        and (r[active] == rr[active]).all()
        and (t[active] == tt[active]).all()
    )
    print("protocol, borders, ranking, oracle passed", flush=True)


def encode(folder, count, rate_penalty):
    bank_keys, residual_bank, bank_id = bank(folder)
    residual_increments = increments(residual_bank)
    dest = folder / "streams"
    dest.mkdir(exist_ok=True)
    records = []
    old = {
        r["image"]: r
        for r in csv.DictReader(open("results/msillm_kodak_q3/per_image.csv"))
    }
    for path in sorted(Path("data/kodak").glob("*.png"))[:count]:
        stem = path.stem
        original_rgb, preview_rgb = rgb(path), rgb(OUT / "base" / path.name)
        cached = rgb(BASE / "reconstructions" / path.name)
        diff = np.abs(cached.astype(int) - preview_rgb)
        print(
            stem,
            "base mismatches",
            np.count_nonzero(diff),
            "max",
            diff.max(),
            flush=True,
        )
        assert (
            not diff.any()
            and abs(
                calculate_psnr(original_rgb, preview_rgb) - float(old[stem]["psnr"])
            )
            < 1e-8
        )
        b = (BASE / "bitstreams" / f"{stem}.bin").stat().st_size
        assert b == int(old[stem]["bitstream_bytes"])
        data = patches(original_rgb, preview_rgb)
        n = len(data[-1])
        start = time.perf_counter()
        query_keys = keys(preview_rgb)
        table = top(query_keys, bank_keys)
        tm = 1000 * (time.perf_counter() - start)
        choices = select(data, residual_increments, table)
        trials = [
            ("B3", 0, 0, table, choices, tm),
            ("B4", 0, rate_penalty, table, choices, tm),
        ]
        for seed in SEEDS:
            start = time.perf_counter()
            rand = random_table(n, len(bank_keys), seed)
            rt = 1000 * (time.perf_counter() - start)
            sel = select(data, residual_increments, rand)
            trials.extend(
                [
                    (f"B1s{seed}", seed, 0, rand, sel, rt),
                    (f"B1Ls{seed}", seed, rate_penalty, rand, sel, rt),
                ]
            )
        start = time.perf_counter()
        full = exhaustive(data, residual_increments)
        trials.append(("B2", 255, 0, None, full, 1000 * (time.perf_counter() - start)))
        assert all((full[0] >= trial[4][0]).all() for trial in trials)
        trace = {"top": table, "base": data[-1]}
        for group, seed, L, candidates, (gain, idx, t), ms in trials:
            name = stem + "_" + group
            active = gain > 4 * L
            a = np.where(active, t, 0)
            ids = idx if candidates is None else candidates[np.arange(n), idx]
            ids = np.where(active, ids, 0)
            reconstructed_rgb = render(preview_rgb, residual_bank, ids, a)
            delta = int(gain[active].sum())
            assert (
                sse(original_rgb, preview_rgb) - sse(original_rgb, reconstructed_rgb)
                == delta
            )
            stream_bytes = pack(idx, a, bank_id, seed)
            (dest / (name + ".txp")).write_bytes(stream_bytes)
            m = int(active.sum())
            assert (
                len(stream_bytes)
                == HEADER.size + (n + (14 if seed == 255 else 4) * m + 7) // 8
            )
            trace[group] = np.column_stack((ids, idx, a, np.where(active, gain, 0)))
            records.append(
                dict(
                    name=name,
                    base=b,
                    side=len(stream_bytes),
                    active=m,
                    blocks=n,
                    lam=L,
                    gain=delta,
                    query_ms=ms,
                    zero=int((query_keys.sum(1) == 0).sum()),
                    candidates=digest([] if candidates is None else candidates),
                    ids=digest(ids),
                    pixels=digest(reconstructed_rgb),
                )
            )
        np.savez_compressed(folder / (stem + ".npz"), **trace)
        save_csv(folder / "encoder.csv", records)
        print(
            stem,
            "full_gain/top_gain/oracle_ms",
            full[0].sum(),
            choices[0].clip(0).sum(),
            trials[-1][-1],
            flush=True,
        )
    with (folder / "decoder.log").open("w") as f:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("texture_retrieval.py")),
                folder.name,
            ],
            stdout=f,
            check=True,
        )
    logs = {
        s.split()[0]: s.split()[1:]
        for s in (folder / "decoder.log").read_text().splitlines()
    }
    for row in records:
        assert logs[row["name"]][:3] == [
            row[t] for t in ("candidates", "ids", "pixels")
        ]
    print(len(records), "streams verified", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    folder = OUT / mode
    smoke = mode == "smoke"
    if not (folder / "bank/entries.csv").exists():
        build(folder, 2 if smoke else 64)
    bank_keys, residual_bank, bank_id = bank(folder)
    test(increments(residual_bank), bank_id)
    rate_penalty = (
        512 if smoke else validate(folder, bank_keys, increments(residual_bank))
    )
    encode(folder, 2 if smoke else 24, rate_penalty)
