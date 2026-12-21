"""Show the block with the worst local SSE change at two spatial scales."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from texture_retrieval import OUT, rgb

folder = OUT / "full"
df = pd.read_csv(folder / "blocks.csv")
row = df.loc[df.worst8.idxmax()]
stem = row.image
x, y = int(row.x), int(row.y)
original = rgb(Path("data/kodak") / (stem + ".png"))
base = rgb(OUT / "base" / (stem + ".png"))
output = rgb(folder / "decoded" / (stem + "_B4.png"))
a, b, c = [im[y : y + 32, x : x + 32].astype(int) for im in (original, base, output)]
change = ((c - a) ** 2 - (b - a) ** 2).sum(-1).reshape(4, 8, 4, 8).sum((1, 3))
assert change.sum() == -row.B4 and change.max() == row.worst8
img = Image.new("RGB", (1440, 634), "#f6f7f4")
draw = ImageDraw.Draw(img)


def label(pos, text, size=22, color="#193448", strong=False, anchor="la"):
    font = ImageFont.truetype(
        "C:/Windows/Fonts/" + ("msyhbd.ttc" if strong else "msyh.ttc"), size
    )
    draw.text(pos, text, fill=color, font=font, anchor=anchor)


label((40, 24), f"{stem}   /   同一纹理块内的改善与恶化", 34, strong=True)
label(
    (40, 86),
    f"原图坐标 ({x}, {y})     ·     32 × 32 像素     ·     纹理库 ID {int(row.id)}     ·     强度 {row.strength:g}",
    21,
)
for j, (arr, title) in enumerate(
    zip((a, b, c), ("原图", "基础重建 B0", "纹理修正 B4"))
):
    left = 40 + 344 * j
    label((left, 146), title, 24, strong=True)
    img.paste(
        Image.fromarray(arr.astype(np.uint8)).resize(
            (320, 320), Image.Resampling.NEAREST
        ),
        (left, 198),
    )
    i, k = np.unravel_index(change.argmax(), (4, 4))
    xx, yy = left + k * 80, 198 + i * 80
    draw.rectangle((xx, yy, xx + 79, yy + 79), outline="#ffb900", width=3)
label((1072, 146), "各 8 × 8 区域的 SSE 变化", 23, strong=True)
for i, k in np.ndindex(4, 4):
    z = change[i, k]
    xx, yy = 1072 + 80 * k, 198 + 80 * i
    dark = abs(z) >= 10000
    bg = (
        ("#a23c27" if dark else "#ffdfcb")
        if z > 0
        else ("#00665f" if dark else "#bce6dc")
    )
    draw.rectangle((xx, yy, xx + 78, yy + 78), fill=bg)
    label((xx + 39, yy + 40), f"{z:+d}", 16, "white" if dark else "#192e3a", True, "mm")
draw.rectangle(
    (
        1072 + 80 * int(row.which8 % 4),
        198 + 80 * int(row.which8 // 4),
        1150 + 80 * int(row.which8 % 4),
        276 + 80 * int(row.which8 // 4),
    ),
    outline="#ffb900",
    width=3,
)
label(
    (40, 555),
    f"整块 SSE 下降 {int(row.B4):,}，但 16 个局部区域中有 {int((change>0).sum())} 个变差。黄框内 SSE 增加 {int(row.worst8):,}。",
    24,
    strong=True,
)
label((1072, 556), "绿色为改善，橙色为恶化", 21)
img.save(folder / "crops" / "local_error.png")
