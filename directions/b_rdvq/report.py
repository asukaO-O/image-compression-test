"""B: evaluate RDVQ slice counts and compute empirical entropy from exported indices."""
import json
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study_report import evaluate, report_parser


def index_statistics(directory, stems, size):
    """Pool one codebook across images. Never mix different codebooks."""
    if size < 2:
        raise ValueError("Specify --codebook-size >= 2")
    counts = np.zeros(size, dtype=np.int64)
    for stem in stems:
        values = np.load(directory / f"{stem}.npy", allow_pickle=False)
        if not values.size or values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= size:
            raise ValueError(f"Invalid codebook indices: {stem}")
        counts += np.bincount(values.astype(np.int64).ravel(), minlength=size)
    probability = counts / counts.sum()
    used = probability[probability > 0]
    entropy = float(-np.dot(used, np.log2(used)))
    return pd.DataFrame(dict(index=np.arange(size), count=counts, probability=probability)), {
        "bits_per_symbol": entropy, "perplexity": 2 ** entropy, "usage": len(used) / size,
        "symbols": int(counts.sum()), "codebook_size": size,
    }


def main():
    parser = report_parser(__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Export root with one directory per slice count")
    parser.add_argument("--slices", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--codebook-size", type=int, help="Compute statistics from each point's indices/*.npy")
    args = parser.parse_args()
    if min(args.slices) < 1:
        parser.error("Slice counts must be positive")
    runs = [("rdvq", q, args.input.resolve() / str(q)) for q in args.slices]
    if args.codebook_size is not None:
        if args.codebook_size < 2:
            parser.error("Specify --codebook-size >= 2")
        for _, _, directory in runs:
            if not (directory / "indices").is_dir():
                parser.error(f"Missing indices directory in {directory}")
    originals, _ = evaluate(args, runs)
    if args.codebook_size is not None:
        for codec, q, directory in runs:
            hist, stats = index_statistics(directory / "indices", originals, args.codebook_size)
            name = f"{codec}_{args.dataset}_q{q}"
            hist.to_csv(args.output / f"{name}_counts.csv", index=False)
            (args.output / f"{name}_entropy.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
