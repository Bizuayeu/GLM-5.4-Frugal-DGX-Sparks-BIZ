# The cache: a million tokens on three machines

[日本語](kv-cache.ja.md)

GLM-5.4 keeps, for every token and each of its 78 layers, one row of 576 values (512 latent, 64 for the RoPE key), and an index key in the 21 layers that choose what to attend. In BF16 that is 95,232 bytes a token. A million tokens would take about 93 GiB on every machine, on top of the weights. Three changes bring it to about 10 GiB.

| | A token | 1,048,576 tokens, on each of three machines |
|---|---|---|
| BF16, every machine holds all | 95,232 bytes | 93 GiB |
| 4.5 bits a value, every machine holds all | 30,852 bytes | 30 GiB |
| **4.5 bits a value, divided over the machines (used)** | 30,852 bytes | **10 GiB** |

This cache is part of the recipe's design: the weights are meant to run with it. The answers are about as close to the original model as with a BF16 cache ([validation](validation.md#the-cache)).

The loop costs almost nothing here. The second pass over layers 26 to 53 reads the first pass's rows again and adds only the newest 128 tokens of its own.

## The row

A row takes 360 bytes instead of 1,152.

- **Latents, 512 values:** turned by a Hadamard transform and stored as two 16×16 tiles of TFQ v6 at 4.5 bits. The turn spreads a few large values over all of them, so the tiles lose less.
- **RoPE key, 64 values:** int8 with a scale of a power of two.
- **Index key:** the model's own definition turns the key and the query by a Hadamard transform before it compares them. The int8 values are the turned ones, so nothing has to be turned back. A key shrinks from 256 bytes to 132.
- **The newest 64 rows are read in BF16** from a small ring. Of the steps measured, this one gained the most accuracy ([validation](validation.md#the-cache)).

Our first index keys were in E4M3. We compared the two choices at the share that 2,048 rows of a million are, 0.2%, by picking 8 rows of 4,096: E4M3 keys pick 2.39% of the rows differently from float32 keys, the int8 keys used here 0.95%, and BF16 keys 0.16%. The same count over a million real rows has not been made.

## The division

- **Who holds what.** Every machine holds the first 2,048 rows. After them, position modulo three decides the owner. Index keys are divided the same way from the start.
- **Choosing.** Each machine finds the best 2,048 among its own keys. The three lists are gathered and chosen from again, which gives the same list as one search over all keys.
- **Reading.** The chosen rows are gathered to every machine and added up in the order an undivided cache would use. That is why the answers do not change. Adding up each machine's part and joining the sums is cheaper, but on GLM-5.3 it changed answers, and [TensorFold turned it down](https://github.com/ashhart/TensorFold/issues/3063#issuecomment-6936653598).
- **Fewer trips.** While decoding, four layers that share a list gather their rows together, and the loop's second pass uses the rows its first pass brought. That is some 20 exchanges a token instead of 106.

BF16 index keys cannot be divided this way: the comparison applies the position to them where they lie. That alone would be 5.3 GiB a machine at a million tokens, against 0.9 GiB for the int8 ones.

## What it costs

After 32,000 tokens, without drafts, on the same build and settings. For this comparison the caches had room for 135,168 tokens, the 8-bit keys were still in E4M3 and `o_proj` in MXFP8:

| Cache | Prompt | Decode |
|---|---|---|
| FP4 rows, every machine holds all | 229 and 242 tok/s | 10.8 tok/s |
| FP4 rows, divided | 234 and 233 | 9.5 |
| **TFQ v6 rows at 4.5 bits, divided (used)** | 207 and 207 | 9.0 |

Dividing costs about 12% of the decode speed, or 12 ms a token, and the finer rows another 5%, with 11% of the prompt speed. With room for a million tokens instead, the last row gave 204 and 8.85. All of this is from before a prompt's rows went over RDMA ([speed](speed.md#what-helped)), so the prompt columns are too low for the engine this recipe locks. The small exchanges need RDMA (`TF_ROCE=1`): over the default path, an earlier build lost 34 ms a token to the division.

## Limits

- **One conversation at a time.** The divided cache holds one, so leave `PARALLEL` at 1. With more, the engine does not refuse: of two questions asked at the same time, one gets the other's answer, and no error is reported. `serve.sh` refuses such a start. The last conversation is kept, so that its next message [reads only what is new](speed.md#the-next-message). For several people, or for going back and forth between conversations, use four machines.
- **4.5 bits only on a development branch.** Dividing the rows over three machines is in TensorFold's `main` ([#12434](https://github.com/ashhart/TensorFold/pull/12434)). Whether it will take them at 4.5 bits is [an open question](https://github.com/ashhart/TensorFold/issues/12334).

The layout follows patches by MiaAI-Lab for GLM-5.3 on three DGX Sparks ([0112](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/patches/0112-glm-full-cp-caches.patch), [0113](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/patches/0113-glm-full-context-parallel.patch), [0115](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/patches/0115-glm-full-kv-fp4.patch), [0133](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/blob/eb6414b488c3bc58605cad3dc96391c7584d6bec/patches/0133-glm-full-kv-fp4x.patch)). Those are for a Python engine; here the design and the arithmetic were written again in Zig and CUDA.
