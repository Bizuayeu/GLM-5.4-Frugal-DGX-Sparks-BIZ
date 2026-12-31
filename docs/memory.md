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
| **The server's own figure** | **111.9** |

On the engine before this one, the least `MemAvailable` in one launch was 4.29, 4.21 and 4.58 GiB on ranks 0, 1 and 2, read every two seconds, with no other program running. In twelve more launches that morning, each at most a switch or a build away, the least was 3.74 to 4.7. This version, built and started as the recipe says and then asked a few questions of up to 4,246 tokens, had 3.76, 4.38 and 4.17. The low points came right after a start, not while a long text was read: the cache for a million tokens is taken at the start, and the kept conversation, at most 0.5 GiB, is in these figures.

**A prompt of a million tokens was read to the end with these settings,** drafts on. On the engine before this one the least was 3.84, 3.93 and 4.25 GiB on ranks 0, 1 and 2, so about 0.8 above the line where `serve.sh` stops the engine. This version's was watched in whole GiB: 3, 3 and 4, which is what those figures round down to. When the program that asked the questions ran on rank 0's own machine, it fell to 3.44: ask from another machine. If the engine does stop, set `DRAFTS=0` first ([below](#if-you-need-room)).

**Keep 3 GiB free, always.** A GB10 that runs out of memory does not raise an error; [the whole machine hangs](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/README.md?plain=1#L362). The engine keeps that reserve when it plans (`TENSORFOLD_MEMORY_RESERVE_GIB=3`), and [`serve.sh`](../scripts/serve.sh) stops its engine if less is available while it runs (`FLOOR_GIB=3`).

## What was cut, and what it cost

| Change | Saves, each machine | Costs |
|---|---|---|
| Routed experts at 3.2 bits instead of 8.25 | about 140 GiB | KL 0.046 against the BF16 release over four texts ([validation](validation.md#the-weights)) |
| Cache rows at 4.5 bits, divided over the machines | 83 GiB at a million tokens | decode about 16% slower than an undivided FP4 cache, prompts about 12% ([cache](kv-cache.md#what-it-costs)) |
| The token table read from its file (`TF_GLM_EMBED_FILE=1`) | 1.8 GiB | decode the same; prompts 187 tok/s against 197, one launch each |
| Two attention matrices divided too (`TF_GLM_DSA_COLUMNS=1`) | 0.9 GiB | nothing; a token is 4 ms faster |
| `o_proj` in TFQ v6 at 6.0 bits instead of MXFP8 | 0.7 GiB | nothing we can see |
| DFlash 2 at 4 bits instead of BF16 | 2 GiB | nothing; drafts land as often |

## If you need room

In this order.

1. **A shorter context.** The cache takes 30,852 bytes a token over the three machines, so 100,000 tokens less give back about 1 GiB on each (worked out). Set `CONTEXT`; `cluster.sh check` then asks for less free memory by itself.
2. **No drafts.** `DRAFTS=0` in your site file gives back about 1.5 GiB (measured at a million tokens), and chats run at about 10 tok/s. Set `NEED_GIB` lower too, by 1. An empty `DRAFTER=` does not help: the model's own MTP layer drafts instead, and at a million tokens its cache takes what the drafter's weights gave back.
3. **No kept conversation.** `PROMPT_CACHE_GIB=0` gives back at most 0.5 GiB, and every message is read from the start again. With a long conversation, try the two above first.
4. **Fewer bits outside the loop.** An average of 2.55 instead of 2.75 gives back about 3.5 GiB (worked out), at a loss you would have to measure.

The other way round: an average of 3.08 bits outside the loop would make the experts bigger, and about 580,000 tokens would still fit.
