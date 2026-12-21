"""Paired statistics, local diagnostics, matched-rate interpolation, and figures."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import json, sys
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_rates import baseline, interpolate, metrics as m, sign
from texture_retrieval import OUT, blocks, merge, luma, rgb, bank, SEEDS

folder = OUT / sys.argv[1]
f = pd.read_csv(folder / "per_image.csv")
base = f[f.group == "B0"].set_index("image")
assert len(base) == (2 if folder.name == "smoke" else 24) and len(f) == 10 * len(base)
pts = pd.read_csv(folder / "base_points.csv")
pts = pts[pts.image.isin(base.index)]
assert len(pts) == 4 * len(base)
k, v, ident = bank(folder)
dest = folder / "crops"
dest.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def paired(a):
    x = np.array(a, float)
    ci = np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])
    return dict(
        mean=x.mean(),
        median=np.median(x),
        wins=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        ties=int((x == 0).sum()),
        bootstrap95=ci.tolist(),
    )


def mean_group(group):
    if group in ("B1", "B1L"):
        return (
            f[f.group.isin([group + "s" + str(s) for s in SEEDS])]
            .groupby("image")
            .mean(numeric_only=True)
        )
    return f[f.group == group].set_index("image").loc[base.index]


groups = ["B0", "B1", "B1L", "B2", "B3", "B4"]
data = {g: mean_group(g) for g in [*groups, *sorted(set(f.group) - set(groups))]}
stats = {}
for g, d in data.items():
    delta = (d[m] - base[m]) * sign
    stats[g] = dict(
        means=d.mean(numeric_only=True).to_dict(),
        medians=d.median(numeric_only=True).to_dict(),
        benefits={c: paired(delta[c]) for c in m},
        total_gain=float(d.gain.sum()),
    )
for a, b in [("B3", "B1"), ("B4", "B1L")]:
    delta = (data[a][m] - data[b][m]) * sign
    stats[a + "-" + b] = {c: paired(delta[c]) for c in m}
    stats[a + "-" + b]["gain"] = paired(data[a].gain - data[b].gain)
    stats[a + "-" + b]["side_bytes"] = paired(data[a].side_bytes - data[b].side_bytes)
den = data["B2"].gain.sum()
stats["retention"] = {
    g: float(data[g].gain.sum() / den) if den else None for g in groups[1:]
}
stats["bank"] = dict(
    id=ident.hex(),
    entries=len(k),
    bytes=sum(p.stat().st_size for p in (folder / "bank").glob("*.npy")),
)
stats["verified"] = int(f[f.group != "B0"].verified.sum())
stats["lambda"] = int(data["B4"].lam.iloc[0])
matched = []
for name, row in data["B4"].iterrows():
    ref = interpolate(baseline(pts, name, base.loc[name]), row.bpp)
    matched.append(
        dict(
            image=name,
            bpp=row.bpp,
            **dict(zip(["interp_" + c for c in m], ref)),
            **dict(zip(m, (row[m].values - ref) * sign)),
        )
    )
matched = pd.DataFrame(matched).set_index("image")
matched.to_csv(folder / "matched.csv")
stats["vs_interpolated"] = {c: paired(matched[c]) for c in m}
stats["paired_random_seeds"] = {
    a: {str(s): paired(data[a].gain - data[b + "s" + str(s)].gain) for s in SEEDS}
    for a, b in [("B3", "B1"), ("B4", "B1L")]
}
(folder / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


# Reproducible diagnostic cohorts from the original only. Not sent to the decoder.
def classify(x):
    y = luma(x)
    gx, gy = [blocks(ndimage.sobel(y, axis=i, mode="mirror") / 8) for i in (1, 0)]
    power = lambda a: a.mean((1, 2))
    xx, yy, xy = power(gx * gx), power(gy * gy), power(gx * gy)
    energy = np.sqrt(xx + yy)
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-9)
    z = blocks(y)
    spectrum = np.abs(np.fft.fft2(z - power(z)[:, None, None])) ** 2
    spectrum[
        :, np.fft.fftfreq(32)[:, None] ** 2 + np.fft.fftfreq(32) ** 2 < (3 / 32) ** 2
    ] = 0
    peak = spectrum.max((1, 2)) / (spectrum.sum((1, 2)) + 1e-8)
    return np.select(
        [energy < 3, peak > 0.09, coherence > 0.65],
        ["smooth", "periodic", "edge"],
        "irregular",
    )


def diag(name):
    x = rgb("data/kodak/" + name + ".png")
    p = rgb(OUT / "base" / (name + ".png"))
    trace = np.load(folder / (name + ".npz"))
    y = rgb(folder / "decoded" / (name + "_B4.png"))
    h, w = x.shape[:2]
    result = pd.DataFrame(
        dict(
            image=name,
            category=classify(x),
            block=np.arange(len(trace["base"])),
            base=trace["base"],
            x=np.arange(len(trace["base"])) % (w // 32) * 32,
            y=np.arange(len(trace["base"])) // (w // 32) * 32,
        )
    )
    for g in ("B2", "B3", "B4"):
        result[g] = trace[g][:, 3]
    for g in ("B1", "B1L"):
        result[g] = np.mean([trace[g + "s" + str(s)][:, 3] for s in SEEDS], 0)
    idx, _, strength, _ = trace["B4"].T
    result["enabled"] = strength > 0
    result["id"] = np.where(strength, idx, -1)
    result["strength"] = strength / 4
    raw = (
        blocks(p).astype(int)
        + np.floor(v[idx] * strength[:, None, None] / 4 + 0.5)[..., None]
    )
    result["clipped"] = ((raw < 0) | (raw > 255)).sum((1, 2, 3))
    e0 = p.astype(int) - x
    e1 = y.astype(int) - x

    def edge_error(e):
        # Squared error of RGB first differences at top/left grid lines, no outer border.
        a = np.zeros(e.shape[:2], np.int64)
        a[32::32, :] += np.square(e[32::32] - e[31:-1:32]).sum(-1)
        a[:, 32::32] += np.square(e[:, 32::32] - e[:, 31:-1:32]).sum(-1)
        return blocks(a).sum((1, 2))

    result["seam_change"] = edge_error(e1) - edge_error(e0)
    d = blocks((e1**2 - e0**2).sum(-1))
    assert (d.sum((1, 2)) == -result.B4).all()
    tiles = d.reshape(-1, 4, 8, 4, 8).sum((2, 4)).reshape(-1, 16)
    result["worse_tiles"] = (tiles > 0).sum(1)
    result["worst8"] = tiles.max(1)
    result["which8"] = tiles.argmax(1)
    result["worse_pixels"] = (d > 0).sum((1, 2))
    result["changed_pixels"] = (blocks(y) != blocks(p)).any(-1).sum((1, 2))
    mask = merge(
        np.broadcast_to(
            (strength * 63).astype(np.uint8)[:, None, None], (len(idx), 32, 32)
        ),
        h,
        w,
    )
    Image.fromarray(mask).save(dest / (name + "_mask.png"))
    return result


blocks_df = pd.concat([diag(n) for n in base.index], ignore_index=True)
blocks_df.to_csv(folder / "blocks.csv", index=False)
totals = blocks_df.groupby("category").agg(
    count=("base", "size"),
    active=("enabled", "sum"),
    **{
        s: (s, "sum")
        for s in (
            "base",
            "B1",
            "B1L",
            "B2",
            "B3",
            "B4",
            "worse_tiles",
            "worse_pixels",
            "changed_pixels",
            "clipped",
            "seam_change",
        )
    },
)
totals.to_csv(folder / "textures.csv")
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 20)


def panel(row, label, fail=False):
    name = row.image
    x = rgb("data/kodak/" + name + ".png")
    p = rgb(OUT / "base" / (name + ".png"))
    arrays = [x, p] + [
        rgb(folder / "decoded" / (name + "_" + g + ".png"))
        for g in ("B1s17", "B2", "B3", "B4")
    ]
    h, w = p.shape[:2]
    tx, ty = int(row.x), int(row.y)
    left, upper = min(w - 96, max(0, tx - 32)), min(h - 96, max(0, ty - 32))

    def crop(a):
        return a[upper : upper + 96, left : left + 96].astype(int)

    canvas = Image.new("RGB", (1248, 768), "#101f31")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 12),
        f"{label}   /   {name}   /   block ({tx}, {ty})   /   {row.category}",
        font=bold,
        fill="white",
    )
    labels = [
        "Original",
        "B0   MS-ILLM q3",
        "B1   random seed 17",
        "B2   full",
        "B3   Top-4",
        "B4   priced",
    ]
    for i, a in enumerate(arrays):
        col = 18 + 203 * i
        draw.text((col, 54), labels[i], font=font, fill="#99dce3")
        err = np.abs(crop(x) - crop(a))
        changes = crop(a) - crop(p)
        for j, pic in enumerate([crop(a), err * 5, 128 + changes * 12]):
            patch = Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).resize(
                (192, 192), Image.Resampling.NEAREST
            )
            canvas.paste(patch, (col, 82 + 211 * j))
        if i:
            draw.text((col, 709), f"MAE {err.mean():.3f}", font=font, fill="white")
        if fail:
            xx = col + 2 * (tx - left + int(row.which8) % 4 * 8)
            yy = 82 + 2 * (ty - upper + int(row.which8) // 4 * 8)
            draw.rectangle((xx - 1, yy - 1, xx + 16, yy + 16), outline="#ffb556")
    draw.text(
        (18, 739),
        "96x96 crop at 2x     /     absolute RGB error x5     /     signed correction x12 + 128     /     MAE over crop",
        font=font,
        fill="#c3d3e0",
    )
    canvas.save(dest / (label + ".png"))


for name, z in blocks_df.groupby("image"):
    panel(z.loc[z.B4.idxmax()], name + "_best")
    panel(z.loc[z.worst8.idxmax()], name + "_failure", True)
for cat, z in blocks_df.groupby("category"):
    panel(z.loc[z.B4.idxmax()], cat + "_best")
    panel(z.loc[z.worst8.idxmax()], cat + "_failure", True)
    z = z[z.enabled]
    if len(z):
        panel(z.loc[(z.B4 - z.B4.median()).abs().idxmin()], cat + "_typical")
panel(blocks_df.loc[blocks_df.worst8.idxmax()], "worst8", True)
panel(blocks_df.loc[blocks_df.B4.idxmax()], "best")
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), layout="constrained")
point = pts.groupby("quality").mean(numeric_only=True)
for i, c in enumerate(m):
    ax, zoom = axes[:, i]
    for a in (ax, zoom):
        a.grid(color="#e1e9ee")
        a.set_axisbelow(True)
        a.set_xlabel("Total bits per pixel")
        a.set_ylabel(c.upper() + (" (dB)" if i == 0 else " (lower is better)"))
    ax.plot(point.bpp, point[c], "o--", color="#254a70", label="q3 to q6")
    for g, color in zip(
        groups, ["#254a70", "#aaa9ae", "#7161A4", "#ca6726", "#05736b", "#bd2852"]
    ):
        d = data[g]
        ax.scatter(d.bpp.mean(), d[c].mean(), c=color, label=g, s=36)
        zoom.scatter(d.bpp.mean(), d[c].mean(), c=color, s=52, zorder=3)
    stop = data["B2"].bpp.mean() + 0.0003
    zoom.plot(
        [point.bpp.iloc[0], stop],
        [point[c].iloc[0], np.interp(stop, point.bpp, point[c])],
        "--",
        color="#254a70",
    )
    zoom.ticklabel_format(useOffset=False)
    if i == 0:
        ax.legend(ncol=2, fontsize=8)
fig.suptitle(
    "Kodak means   /   dashed lines: interpolation only   /   bottom: q3 detail",
    fontsize=15,
)
fig.savefig(folder / "rd.png", dpi=155)
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(13, 8), layout="constrained")
for ax, (title, val) in zip(
    axes,
    [
        ("Top-4 minus random (SSE gain)", data["B3"].gain - data["B1"].gain),
        ("B4 minus B0 (dB)", data["B4"].psnr - base.psnr),
        ("B4 minus interpolated (dB)", matched.psnr),
    ],
):
    ax.barh(val.index, val, color=["#06796d" if z > 0 else "#c2493a" for z in val])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.75)
    ax.set_title(title, fontsize=11)
fig.savefig(folder / "paired.png", dpi=145)
print(stats["retention"], stats["vs_interpolated"], flush=True)
