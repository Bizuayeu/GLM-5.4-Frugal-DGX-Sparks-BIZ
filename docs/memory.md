# Memory: 119 GiB a machine, and what it goes to

[日本語](memory.ja.md)

A GB10 has 128 GB, of which programs can use about 119 GiB. With zai-org's MXFP8 release and a BF16 cache on every machine, a million tokens would need 338 GiB on each of the three. This page says how that came down to 112, and what to take away first if you need room.

## Where it goes

One machine of three, the settings of [`config/tp3.env`](../config/tp3.env), a million tokens:

| Part | GiB |
|---|---|
| Routed experts, a third of 276.5 GiB | about 91 |
| The cache | 10.2 |
| Everything else: the other weights, DFlash 2 at 4 bits, work buffers | about 10 |
| **The server's own figure** | **111.8** |

`MemAvailable` was lowest during the start: 4.5, 5.1 and 5.0 GiB on ranks 0, 1 and 2, with no other program running. While it read 100,000 tokens it stayed at 4.5 or above.

**Keep 3 GiB free, always.** A GB10 that runs out of memory does not raise an error; [the whole machine hangs](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/README.md?plain=1#L362). The engine keeps that reserve when it plans (`TENSORFOLD_MEMORY_RESERVE_GIB=3`), and [`serve.sh`](../scripts/serve.sh) stops its engine if less is available while it runs (`FLOOR_GIB=3`).

## What was cut, and what it cost

| Change | Saves, each machine | Costs |
|---|---|---|
| Routed experts at 3.2 bits instead of 8.25 | about 140 GiB | KL 0.046 against the BF16 release over four texts ([validation](validation.md#the-weights)) |
| Cache rows at 4.5 bits, divided over the machines | 83 GiB at a million tokens | decode about 16% slower than an undivided FP4 cache, prompts about 12% ([cache](kv-cache.md#what-it-costs)) |
| The token table read from its file (`TF_GLM_EMBED_FILE=1`) | 1.8 GiB | nothing measured |
| Two attention matrices divided too (`TF_GLM_DSA_COLUMNS=1`) | 0.8 GiB | nothing; a token is 3.5 ms faster |
| `o_proj` in TFQ v6 at 6.0 bits instead of MXFP8 | 0.7 GiB | nothing we can see |
| DFlash 2 at 4 bits instead of BF16 | 2 GiB | nothing; drafts land as often |

## If you need room

In this order. The sizes are worked out, not measured.

1. **A shorter context.** The cache takes 30,852 bytes a token over the three machines, so 100,000 tokens less give back about 1 GiB on each. This is the only one that needs no other change: set `CONTEXT`.
2. **No drafter.** `DRAFTER=` in your site file gives back 1.5 GiB. The model's own MTP layer drafts instead, and it needs about 0.5 GiB of cache of its own at a million tokens.
3. **Fewer bits outside the loop.** An average of 2.55 instead of 2.75 gives back about 3.5 GiB, at a loss you would have to measure.

The other way round: an average of 3.08 bits outside the loop would make the experts bigger, and about 580,000 tokens would still fit.
