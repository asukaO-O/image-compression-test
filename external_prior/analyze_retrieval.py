"""Post-hoc paired diagnostics using the frozen decisions. No retuning or transmissions."""

if __name__ == "__main__":
    from prepare_dataset import enter_project

    enter_project()

import sys
import numpy as np
import pandas as pd
from texture_retrieval import OUT, HEADER, SEEDS

folder = OUT / sys.argv[1]
encoded = pd.read_csv(folder / "encoder.csv").set_index("name")
rows, sweeps = [], []
for path in sorted(folder.glob("kodim*.npz")):
    stem = path.stem
    tr = np.load(path)
    g2, g3, g4 = (tr[g][:, 3] for g in ["B2", "B3", "B4"])
    assert np.all(g2 >= g3) and np.all(g3 >= g4)
    random = np.array([tr[f"B1s{s}"][:, 3] for s in SEEDS])
    # Same number of enabled blocks on all four lists, hence same exact payload length.
    # Best possible SSE reduction at m for each table. No new bitstream is claimed.
    m = min(np.count_nonzero(x) for x in [g4, g3, *random])

    def best(g):
        return int(np.sort(g)[::-1][:m].sum())

    same = [best(r) for r in random]
    rec = dict(
        image=stem,
        possible=int((g2 > 0).sum()),
        top_hits=int(((g2 > 0) & (g2 == g3)).sum()),
        random_hits=float(((random == g2) & (g2 > 0)).sum(1).mean()),
        same_m=m,
        same_bytes=HEADER.size + (len(g2) + 4 * m + 7) // 8,
        top_same=best(g3),
        random_same=np.mean(same),
        top_gain=int(g3.sum()),
        random_gain=random.sum(1).mean(),
        priced_gain=int(g4.sum()),
        sse=int(tr["base"].sum()),
    )
    for seed, gain in zip(SEEDS, same):
        rec["random_same_" + str(seed)] = gain
    rows.append(rec)
    for method, gains, bits in [("B2", g2, 14), ("B3", g3, 4)]:
        gain = np.r_[0, np.cumsum(np.sort(gains[gains > 0])[::-1])]
        use = np.arange(len(gain))
        cost = HEADER.size + (len(g2) + bits * use + 7) // 8
        db = -10 * np.log10(1 - gain / rec["sse"])
        assert cost[-1] == encoded.loc[stem + "_" + method, "side"]
        assert gain[-1] == encoded.loc[stem + "_" + method, "gain"]
        original = encoded.loc[stem + "_B4"]
        if method == "B3":
            assert gain[int(original.active)] == original.gain
        sweeps.append(
            pd.DataFrame(
                dict(image=stem, group=method, m=use, side_bytes=cost, gain=gain, db=db)
            )
        )
diagnostics = pd.DataFrame(rows)
diagnostics.to_csv(folder / "retrieval.csv", index=False)
curves = pd.concat(sweeps, ignore_index=True)
if (folder / "sensitivity.csv").exists():
    matched = (
        pd.read_csv(folder / "sensitivity.csv").query("group=='B4'").set_index("image")
    )
    slope = matched.target_db / matched.side_bytes
    curves["vs_interp_db"] = curves.db - curves.side_bytes * curves.image.map(slope)
    best = curves.loc[curves.groupby(["image", "group"]).vs_interp_db.idxmax()]
    best.to_csv(folder / "best_budget_estimate.csv", index=False)
    print("Post-hoc ceilings vs linear, dB")
    print(
        best.groupby("group").vs_interp_db.agg(
            ["mean", "min", "max", lambda z: (z > 0).sum()]
        )
    )
curves.to_csv(folder / "budget_estimate.csv", index=False)
print("Totals", diagnostics.sum(numeric_only=True).to_dict())
print(
    "Top-4 wins at equal active count",
    int((diagnostics.top_same > diagnostics.random_same).sum()),
)
