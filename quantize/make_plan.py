"""The rate plan of this repository's experts: outside the loop (layers 3-25 and 54-77), the half of a layer's experts chosen least gets 2.5 bits.

    python make_plan.py experts.npy plan.json

experts.npy: how often each expert was chosen, int64 [106][256]: a row a layer pass in running order (layers 0-53, 26-53 again, 54-77).
Every other expert takes the converter's own --bits: 3.0 outside the loop, 4.0 inside it.
"""

import json
import sys

import numpy as np

OUTSIDE = [*range(3, 26), *range(54, 78)]


def uses(counts):
    """Choices of each of the 78 layers: both passes of a looped layer added."""
    out = counts[:54].copy()
    out[26:54] += counts[54:82]
    return np.concatenate([out, counts[82:]])


def low_half(row):
    return sorted(np.lexsort((np.arange(len(row)), row))[: len(row) // 2].tolist())  # ties: the lower expert first


def main(counts, plan):
    c = np.load(counts)
    u = uses(c)
    assert u.shape == (78, 256) and (u[3:].sum(1) > 0).all() and (u[:3] == 0).all(), "not GLM-5.4's 106 passes of 256 experts"
    low = {layer: low_half(u[layer]) for layer in OUTSIDE}
    tensors = {f"L{layer:02d}.e{e:03d}.{part}": {"rate_x2": 5} for layer in OUTSIDE for e in low[layer] for part in ("gate", "up", "down")}
    with open(plan, "w", newline="\n") as f:
        json.dump({"tensors": tensors}, f, indent=0)
    share = [u[layer][low[layer]].sum() / u[layer].sum() for layer in OUTSIDE]
    print(
        f"{len(tensors) // 3} experts of {len(OUTSIDE)} layers at 2.5 bits: {100 * np.mean(share):.1f}% of those layers' choices ({100 * min(share):.1f}% to {100 * max(share):.1f}% a layer), {100 * sum(u[x][low[x]].sum() for x in OUTSIDE) / c.sum():.1f}% of all"
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
