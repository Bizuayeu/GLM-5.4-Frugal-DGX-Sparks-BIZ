# GLM-5.4-Frugal on three DGX Sparks

[日本語](README.ja.md)

GLM-5.4 has 754 billion weights. This recipe runs it on three GB10 systems (DGX Spark or compatible, 128 GB each), for one person, with a context of up to a million tokens. It uses [TensorFold](https://github.com/ashhart/TensorFold) as the engine and weights quantized with [TFQ](https://github.com/ashhart/TFQ).

**Experimental.** The engine is our own branch of TensorFold, not a release of it. A million tokens on three machines need a cache at 4.5 bits a value, and TensorFold takes only caches that lose nothing ([its decision](https://github.com/ashhart/TensorFold/pull/12453#issuecomment-8282376242)). So this recipe stays on the branch. We check each version on our three machines before it goes out.

| | |
|---|---|
| Machines | three GB10s, their QSFP ports joined in a ring |
| Weights | [GLM-5.4-TFQ6-3.2bpw-A8](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8), 303 GiB |
| Context | 1,048,576 tokens, one conversation at a time |
| Reading | 1,000,000 tokens in 1 h 22 min; 85,000 in about five and a half minutes |
| Decode | 10 tok/s without drafts, 17 to 18 in chat with them |
| Distance from the original model | KL 0.0447 over four short texts; 0.0477 with a BF16 cache |

## Who it is for

**One person with long material:** a code base, a set of contracts, a year of minutes, asked about in one long conversation. That is what the three machines are set up for.

**Not for several people, and not for going back and forth between conversations.** The cache is divided over the machines and holds one conversation. The next message in it reads only what is new: at 85,000 tokens the reply was there in 18 seconds, where reading from the start takes about five and a half minutes; at a million tokens its first word came after 11 seconds. A long conversation you come back to after another one is read from its beginning again. Four machines are the way to serve more people; that recipe does not exist yet.

**Text only.** Images and video are not served.

## Start

[SETUP.md](SETUP.md) goes from bare machines to a first answer. In short, on every machine:

```bash
git clone https://github.com/Bizuayeu/GLM-5.4-Frugal-DGX-Sparks-BIZ && cd GLM-5.4-Frugal-DGX-Sparks-BIZ
bash scripts/build.sh                                 # once, then copy state/engine to the others
mkdir -p state && cp examples/site.env state/site.env # and fill in your site
bash scripts/cluster.sh state/site.env start
```

## How it fits

As released in MXFP8, with a BF16 cache, the model would need 338 GiB on each of the three machines for a million tokens. It takes 112.

- **Experts at 2.5 to 4 bits.** The layers that run twice for every token get the most, the experts chosen least get the fewest. [How the weights were made](docs/quantization.md)
- **A cache of 4.5 bits a value, divided over the three machines.** The rows a layer picks are gathered before they are used, so dividing changes no answer. [The cache](docs/kv-cache.md)
- **The rest in small steps,** each with its price. [Memory](docs/memory.md)

## How good it is

The answers were compared, row by row, with a plain program that runs the BF16 release. [Validation](docs/validation.md) has the tables and what they cannot show. In brief:

- The 4.5-bit cache is part of this recipe's design, and the weights are meant to run with it. With it, the answers are about as close to the original model as with a BF16 cache: a KL of 0.0447 and 0.0477 over four short texts. Text by text it varies: the Japanese one is a little further away with the 4.5-bit cache (0.0422 against 0.0389). Most of the distance comes from one English text that the model seems to know by heart.
- On long texts, 16,000 tokens each, the answers with the two caches lie a KL of 0.0097 apart.
- It finds all 12 facts hidden in a million tokens, and says "none" for the two that are not there.
- Asked to combine three facts from far apart, it gets 11 or 12 of 16 at a million tokens (11 on this recipe's engine, 12 on an earlier build; a difference of one is within the spread) and 15 or 16 at 100,000. A BF16 cache falls off in the same way, as far as it fits.
- Coding and reasoning benchmarks have not been run.

## Where the engine stands

The engine is a [development branch](https://github.com/Bizuayeu/TensorFold/tree/glm54-tfq6-cache) of TensorFold. Most of its parts are in TensorFold's `main` or under review there. The 4.5-bit cache stays here.

| Part | State |
|---|---|
| Experts in TFQ v6, MXFP8 weights, faster experts and drafts | in `main` |
| `o_proj` in TFQ v6 | in `main` ([#12376](https://github.com/ashhart/TensorFold/pull/12376)) |
| GLM-5.4's loop | in `main` ([#12422](https://github.com/ashhart/TensorFold/pull/12422), by @ajensenwaud) |
| Serving GLM-5.4 | in `main` ([#12724](https://github.com/ashhart/TensorFold/pull/12724), by @ajensenwaud) |
| The cache divided over three machines | in `main` ([#12434](https://github.com/ashhart/TensorFold/pull/12434)) |
| The cache at 4.5 bits | on this branch only. TensorFold [declined it](https://github.com/ashhart/TensorFold/pull/12453#issuecomment-8282376242) on 1 January 2027: it takes only caches that lose nothing |
| Reading the experts' files on several threads | in `main` ([#12799](https://github.com/ashhart/TensorFold/pull/12799)) |
| Sending a prompt's cache rows over RDMA | on this branch only |

## Pages

| | |
|---|---|
| [SETUP.md](SETUP.md) | from bare machines to a first answer |
| [docs/speed.md](docs/speed.md) | what to expect, where the time goes, what helped |
| [docs/memory.md](docs/memory.md) | the 119 GiB of a machine, and what to cut first |
| [docs/kv-cache.md](docs/kv-cache.md) | how a million tokens fit |
| [docs/quantization.md](docs/quantization.md) | making the weights again, or your own |
| [docs/validation.md](docs/validation.md) | how the answers were checked |
| [config/tp3.env](config/tp3.env) | the settings, each with why |

## Thanks

- [ashhart](https://github.com/ashhart) for TensorFold and TFQ.
- [ajensenwaud](https://github.com/ajensenwaud) for GLM-5.4's loop on CUDA, and for [another recipe on three DGX Sparks](https://github.com/ajensenwaud/glmspark-5.4-3dgx).
- [MiaAI-Lab](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold), whose GLM-5.3 on three DGX Sparks showed that it can be done, and whose patches the divided cache follows.
- [Inferact](https://huggingface.co/Inferact/GLM-5.4-DFlash2) for the DFlash 2 drafter, and Z.AI for the model.

## License

This repository is under [Apache-2.0](LICENSE). The weights and the drafter are under the [GLM-5.4 License](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8/blob/main/LICENSE), which permits commercial use; companies that offer models as a service and take in more than a billion US dollars a year need a security review by Z.AI first. This is not an official Z.AI, NVIDIA or TensorFold project.
