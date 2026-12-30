# Quantization: how the weights were made

[日本語](quantization.ja.md)

To run the model you do not need this page: download [GLM-5.4-TFQ6-3.2bpw-A8](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8). This page is for making the same weights again, or for choosing your own allocation of bits.

## What is quantized, and to what

| Part | Form | Size |
|---|---|---|
| Routed experts, layers 3 to 77 and the MTP layer (78) | TFQ v6 (`.tffp6`), 3.2 bits a weight on average | 276.5 GiB |
| Attention, shared experts, dense MLPs, index | zai-org's MXFP8, copied | with the next row, 21.3 GiB |
| Embeddings, norms, routers, loop gate, vision tower | zai-org's own precision, copied | |
| `o_proj` of layers 0 to 77, a second copy | TFQ v6 at 6.0 bits | 5.5 GiB |

The experts were made from [zai-org/GLM-5.4-BF16](https://huggingface.co/zai-org/GLM-5.4-BF16) at `a546af7b52`. Do not make them from the MXFP8 release: its experts are rounded already, and you would round them twice. Everything else is from [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) at `e123c583d8`.

## How the bits are spread

GLM-5.4 runs layers 26 to 53 twice for every token. An error in those layers is made twice and carried on, so they get the most bits. Elsewhere, the half of a layer's experts that is chosen least gets the fewest.

| Layers | Experts | Bits a weight | Weight SNR |
|---|---|---|---|
| 26 to 53, the loop | all 256 | 4.0 | 23.1 dB |
| 3 to 25 and 54 to 77 | the 128 chosen most | 3.0 | 17.1 to 17.3 dB |
| 3 to 25 and 54 to 77 | the 128 chosen least | 2.5 | 14.1 to 14.3 dB |
| 78, the MTP layer | all 256 | 2.5 | 14.1 dB |

The gate, up and down matrices of one expert always have the same rate.

**How "chosen least" was counted.** A [numpy run of the BF16 release](https://github.com/Bizuayeu/TensorFold/tree/glm54-reference) read four texts (Japanese prose, English, Zig code and a table with questions; 16,162 tokens) and counted every router choice, layer by layer. [`quantize/experts.npy`](../quantize/experts.npy) holds the counts. The 2.5-bit half takes 26.5% of the choices in its own layers, from 16.4% to 36.8% a layer. Of all choices, with the loop's layers counted twice, it is 12.1%.

**Count on texts like yours.** Experts specialize. If you count on English alone, we expect the experts that carry Japanese or a technical field to fall into the lower half; we have not tried it. The four texts here are also the ones the loss was measured on, so the loss on other texts may be a little higher than the table on the model card says.

## Steps

You need one GB10 or more, about 1.5 TB of disk for the BF16 release and 330 GB for the result. Step 6 reads the MXFP8 release, about 780 GB more. If that does not fit, make the experts and `o_proj` first and delete the BF16 release.

1. **Get the source.** `hf download zai-org/GLM-5.4-BF16 --revision a546af7b525aac32187222e5fcff6a67ed960a08 --local-dir glm54-bf16`
2. **Build the converter.** We used TFQ at `b907ad6`, which is its `main` at `b937a2f` plus a `--kv4` flag that this recipe does not set:

   ```bash
   git clone https://github.com/ashhart/TFQ && git -C TFQ checkout b937a2ffdd98130b28501203f6a86dd2aec7dec5
   make -C TFQ CUDA_ARCH=sm_121 NVCC=/usr/local/cuda/bin/nvcc build/tfq6-moe-convert-cuda build/tfq6-convert-cuda build/tfq3-inspect
   ```

3. **Write the plan**, or take ours, [`quantize/plan.json`](../quantize/plan.json). `python quantize/make_plan.py quantize/experts.npy plan.json` gives the same bytes.
4. **Convert**, one layer a process. Split the layers over your machines:

   ```bash
   LAYERS="$(seq -s ' ' 3 28)" bash quantize/convert.sh glm54-bf16 glm54-experts TFQ
   ```

   The script checks each shard's checksums and goes on where it stopped. With three GB10s, copying the source to them included, our run took about four and a half hours.
5. **Check a layer against the source.** The converter prints the SNR of what it wrote. On a trial layer we also decoded two experts with a program of our own, written from TFQ's description of the format, and compared each matrix with the BF16 one. The two SNRs agreed to 0.01 dB. A matrix written under the wrong name would show here, not in the checksums.
6. **Add the rest.** `python quantize/split.py rest GLM-5.4 glm54-rest` copies every tensor that is not a routed expert from the MXFP8 release, byte for byte.

### `turbo` or `exact`

| `--quality` | SNR at 4.0 bits | SNR at 2.5 bits | 75 layers on one GB10 |
|---|---|---|---|
| `exact` | 23.33 dB | 14.42 dB | about 107 hours |
| `fast` | 23.07 dB | 14.08 dB | about 15 to 22 hours |
| **`turbo`, used here** | 23.08 dB | 14.11 dB | about 11 to 15 hours |

Measured on two experts of layer 30; the hours are worked out from them. What `turbo` loses is worth about 0.05 bits a weight, or 1.3 GiB on each of three machines. We have not compared the two by the model's answers.

### The attention output projection

`o_proj` is the largest attention matrix, and TFQ v6 at 6.0 bits saves 0.7 GiB on each machine. Over 48,000 rows of code, English and Japanese, the answers with it are as close to those with the BF16 `o_proj` (KL 0.0091) as the answers with the MXFP8 one (0.0096). Each layer's matrix goes into a safetensors file of its own, and then into TFQ v6:

```bash
python quantize/split.py oproj glm54-bf16 30 L30
TFQ/build/tfq6-convert-cuda --input L30/model.safetensors --output L30/out --bits 6.0 --quality turbo --eq sinkhorn --a8
```

## What goes wrong

- **Leave out `--mode uniform` and `--bits` does nothing.** The default mode is [`heat43525`](https://github.com/ashhart/TFQ/blob/b937a2ffdd98130b28501203f6a86dd2aec7dec5/src/converters/tfq6/convert_moe_v6.cu#L168), which picks its own rates.
- **Name the layer in the plan's keys.** `L17.e017.down` is one matrix. `e017.down` is that expert in every layer the command converts.
- **`rate_x2` is twice the bits:** 5 means 2.5.
- **No `--mixed-rowblk`.** TensorFold's CUDA engine [refuses a matrix whose rate changes part-way](https://github.com/ashhart/TensorFold/blob/07934bd6155050e4e9000f320d3ad4c82e3fb7af/zig/src/cuda/tfq6_moe.zig#L140).
- **All of a layer with `--a8`, or none of it.** A mix [stops the load](https://github.com/ashhart/TensorFold/blob/07934bd6155050e4e9000f320d3ad4c82e3fb7af/zig/src/cuda/tfq6_moe.zig#L327).
- **`--eq sinkhorn` turns the polish on** as well. There is no need to ask for it.
- **The shard holds the layer's shared expert too**, at 4.0 bits. TensorFold does not read it and takes the MXFP8 one.

## What we did not compare

- **Another split of the same bits.** Half a bit more for `down` than for `gate` and `up` costs about the same space: 3.5, 3.5 and 4.0 in the loop, 3.0, 3.0 and 3.5 for the upper half elsewhere, 2.5, 2.5 and 3.0 for the lower. Our estimate before converting was that it would lose less. We put running the model first and built the simpler one. If you convert again, try a few layers of both first.
- **zai-org's MXFP8 release.** It does not fit three GB10s, so we have no loss for it on the same texts.
- **Weights without A8.** The flag asks the engine to round each expert's input to 8 bits. The stored weights are the same either way.
