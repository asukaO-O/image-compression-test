"""Compare two per-image evaluation CSVs for cross-member reproducibility."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMPARE_COLUMNS = ["bpp", "psnr", "lpips", "dists"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="First per_image.csv.")
    parser.add_argument("--b", required=True, help="Second per_image.csv.")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()

    frame_a = pd.read_csv(args.a)
    frame_b = pd.read_csv(args.b)
    for frame, label in ((frame_a, args.a), (frame_b, args.b)):
        if "image" not in frame.columns:
            raise ValueError(f"{label} has no 'image' column.")

    merged = frame_a.merge(frame_b, on="image", suffixes=("_a", "_b"))
    if len(merged) != len(frame_a) or len(merged) != len(frame_b):
        only_a = sorted(set(frame_a["image"]) - set(frame_b["image"]))
        only_b = sorted(set(frame_b["image"]) - set(frame_a["image"]))
        print(f"Image sets differ: only in A={only_a[:10]}, only in B={only_b[:10]}")
        return 1

    failed = False
    for column in COMPARE_COLUMNS:
        left = f"{column}_a"
        right = f"{column}_b"
        if left not in merged.columns or right not in merged.columns:
            print(f"{column}: skipped (column missing)")
            continue
        a = merged[left].to_numpy(dtype=float)
        b = merged[right].to_numpy(dtype=float)
        equal = np.isclose(a, b, rtol=args.rtol, atol=args.atol, equal_nan=True)
        finite = np.isfinite(a) & np.isfinite(b)
        max_abs = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
        print(f"{column}: max_abs_diff={max_abs:.6g}, mismatches={int((~equal).sum())}")
        if not equal.all():
            failed = True
            bad = merged.loc[~equal, ["image", left, right]]
            print(bad.head(10).to_string(index=False))

    if failed:
        print("FAIL: metric differences exceed tolerance.")
        return 1
    print("PASS: per-image metrics agree within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
