# Memory: 119 GiB a machine, and what it goes to

[日本語](memory.ja.md)

A GB10 has 128 GB, of which programs can use about 119 GiB. With zai-org's MXFP8 release and a BF16 cache on every machine, a million tokens would need 338 GiB on each of the three. This page says how that came down to 112, and what to take away first if you need room.

## Where it goes

One machine of three, the settings of [`config/tp3.env`](../config/tp3.env), a million tokens:

| Part | GiB |
|---|---|
| Routed experts, a third of 276.5 GiB | about 91 |
| The cache | 10.2 |
| Everything else: the other weights, DFlash 2 at 4 bits, work buffers | about 11 |
| **The server's own figure** | **112.3** |

On 0.1.3's engine, the least `MemAvailable` in one launch was 4.29, 4.21 and 4.58 GiB on ranks 0, 1 and 2, read every two seconds, with no other program running. In twelve more launches that morning, each at most a switch or a build away, the least was 3.74 to 4.7. 0.1.4, built and started as the recipe says and then asked a few questions, had 3.76, 4.38 and 4.17. 0.1.6 holds 0.34 GiB more, for fetching a prompt's cache rows one step ahead, and had 3.77, 3.53 and 4.21 in the same check. This version holds the same and had 3.91, 3.85 and 4.22. The cache for a million tokens is taken at the start, so a long text takes little more: 0.1.6 and this version had most of their low points while they answered, the others right after a start. The kept conversation, at most 0.5 GiB, is in these figures.

**A prompt of a million tokens was read to the end with these settings,** drafts on, by 0.1.6's engine. The least was 3.62, 3.53 and 4.17 GiB on ranks 0, 1 and 2, so about 0.5 above the line where `serve.sh` stops the engine. 0.1.3's engine, which did not fetch ahead, had 3.84, 3.93 and 4.25. Ask from another machine: a program on rank 0's takes its memory from the same 119 GiB. If the engine does stop, set `TF_GLM_KV_AHEAD=0`, then `DRAFTS=0` ([below](#if-you-need-room)).

**Keep 3 GiB free, always.** A GB10 that runs out of memory does not raise an error; [the whole machine hangs](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/README.md?plain=1#L362). The engine keeps that reserve when it plans (`TENSORFOLD_MEMORY_RESERVE_GIB=3`), and [`serve.sh`](../scripts/serve.sh) stops its engine if less is available while it runs (`FLOOR_GIB=3`).

## What was cut, and what it cost

| Change | Saves, each machine | Costs |
|---|---|---|
| Routed experts at 3.2 bits instead of 8.25 | about 140 GiB | KL 0.046 against the BF16 release over four texts ([validation](validation.md#the-weights)) |
| Cache rows at 4.5 bits, divided over the machines | 83 GiB at a million tokens | decode about 16% slower than an undivided FP4 cache, prompts about 12% ([cache](kv-cache.md#what-it-costs)) |
| The token table left in its file (`TF_GLM_EMBED_FILE=1`) | 1.8 GiB | nothing we can see. Prompts: on 0.1.6's engine, 24,576 tokens of new text took 89.6 to 89.7 s, and 89.5 to 89.6 with the table loaded, two launches each; up to 0.1.5 they took 3 to 4% longer. Replies: this version's engine wrote four chats 3 to 6% faster than 0.1.6's, one launch each; not compared with a loaded table on this version. The CPU copies the rows each pass needs and sends them to the GPU. Up to 0.1.6 the GPU read the file itself; [why it no longer does](../CHANGELOG.md#017). The table is read once at the end of a start and stays in memory as long as the system has room: after six texts all 1,815 MiB of it were still there on all three machines |
| Two attention matrices divided too (`TF_GLM_DSA_COLUMNS=1`) | 0.9 GiB | nothing; a token is 4 ms faster |
| `o_proj` in TFQ v6 at 6.0 bits instead of MXFP8 | 0.7 GiB | nothing we can see |
| DFlash 2 at 4 bits instead of BF16 | 2 GiB | nothing; drafts land as often |

## If you need room

In this order.

1. **No fetching ahead.** `TF_GLM_KV_AHEAD=0` gives back 0.34 GiB with a million tokens of cache, and less with a shorter one. On 0.1.4's engine, which did not fetch ahead, a prompt of a million tokens took 1 h 26 min.
2. **A shorter context.** The cache takes 30,852 bytes a token over the three machines, so 100,000 tokens less give back about 1 GiB on each (worked out). Set `CONTEXT`; `cluster.sh check` then asks for less free memory by itself.
3. **No drafts.** `DRAFTS=0` in your site file gives back about 1.5 GiB (measured at a million tokens), and chats run at about 10 tok/s. Set `NEED_GIB` lower too, by 1. An empty `DRAFTER=` does not help: the model's own MTP layer drafts instead, and at a million tokens its cache takes what the drafter's weights gave back.
4. **No kept conversation.** `PROMPT_CACHE_GIB=0` gives back at most 0.5 GiB, and every message is read from the start again. With a long conversation, try the three above first.
5. **Fewer bits outside the loop.** An average of 2.55 instead of 2.75 gives back about 3.5 GiB (worked out), at a loss you would have to measure.

The other way round: an average of 3.08 bits outside the loop would make the experts bigger, and about 580,000 tokens would still fit.
