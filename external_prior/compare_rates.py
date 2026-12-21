"""Assess break-even rates and sensitivity to interpolation on each image."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import sys
import numpy as np
import pandas as pd
from texture_retrieval import OUT

metrics = ["psnr", "lpips", "dists"]
sign = np.array([1, -1, -1])


def baseline(points, image, base):
    curve = points[points.image == image].sort_values("bpp").copy()
    curve.loc[curve.quality == 3, metrics] = base[metrics].values
    assert curve.quality.tolist() == [3, 4, 5, 6]
    return curve


def interpolate(curve, rate, transform=np.asarray):
    assert curve.bpp.min() <= rate <= curve.bpp.max()
    return np.array(
        [np.interp(transform(rate), transform(curve.bpp), curve[c]) for c in metrics]
    )


if __name__ == "__main__":
    root = OUT / sys.argv[1]
    points = pd.read_csv(root / "base_points.csv")
    frame = pd.read_csv(root / "per_image.csv")
    rows = []
    for name, part in frame.groupby("image"):
        base = part[part.group == "B0"].iloc[0]
        p = baseline(points, name, base)
        high = p.iloc[1]
        assert high.psnr > base.psnr
        for _, r in part.iterrows():
            if r.group == "B0":
                continue
            assert base.bpp <= r.bpp <= high.bpp
            rec = dict(
                image=name,
                group=r.group,
                side_bytes=r.side_bytes,
                equivalent_bytes=(r.psnr - base.psnr)
                / (high.psnr - base.psnr)
                * (high.bpp - base.bpp)
                * 49152,
                target_db=(r.bpp - base.bpp)
                / (high.bpp - base.bpp)
                * (high.psnr - base.psnr),
                actual_db=r.psnr - base.psnr,
            )
            linear = (r[metrics].values - interpolate(p, r.bpp)) * sign
            logarithmic = (r[metrics].values - interpolate(p, r.bpp, np.log)) * sign
            for c, lin, log in zip(metrics, linear, logarithmic):
                rec["linear_" + c] = lin
                rec["log_" + c] = log
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(root / "sensitivity.csv", index=False)
    print(out.groupby("group").mean(numeric_only=True).round(7).to_string())
    print("B4 vs linear and log, positives")
    print((out.loc[out.group == "B4"].filter(regex="linear|log") > 0).sum())
