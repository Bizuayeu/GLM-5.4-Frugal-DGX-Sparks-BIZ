# Setup

[日本語](SETUP.ja.md) · [Overview](README.md)

From three bare GB10s to a first answer. Most of the time is the download: 330 GB take about 45 minutes at 1 Gbit/s and seven hours at 100 Mbit/s. Commands run on every machine unless a step says otherwise, from this repository's folder.

## 1. Machines and cables

- Three GB10 systems (DGX Spark or compatible), 128 GB each, with CUDA 13.0's toolkit. Our kernel is NVIDIA's own from DGX OS.
- Their QSFP ports joined in a ring, one cable for each pair. Give each cable a small subnet of its own and each machine one address the other two can reach over the cables; that address of rank 0 is `MASTER`. [Direct links](https://github.com/Bizuayeu/GLM-5.3-Flash-DGX-Sparks-BIZ/blob/main/docs/qsfp-network.md) shows this step by step, and [preparing the hosts](https://github.com/Bizuayeu/GLM-5.3-Flash-DGX-Sparks-BIZ/blob/main/docs/hosts.md) covers the rest, both for the same machines.
- 340 GB of free disk on each: the weights are 326 GB, the drafter 4.
- Before long prompts, [cap the GPU clock](docs/speed.md#heat).

Nothing else should run on the machines while the model does. It needs 115 of the 119 GiB.

## 2. Download

This repository, at the same place on every machine, and on the one you will start them from if that is another:

```bash
git clone https://github.com/Bizuayeu/GLM-5.4-Frugal-DGX-Sparks-BIZ && cd GLM-5.4-Frugal-DGX-Sparks-BIZ && mkdir -p state
```

303 GiB (326 GB) of weights on **every** machine, and the drafter. Download once and copy over the cables if your line is slow. The revisions are in [`config/lock.json`](config/lock.json).

```bash
hf download Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8 --revision e1d77afe1b705a39e39b08a84484bdf5224ac1eb --local-dir ~/models/GLM-5.4-TFQ6-3.2bpw-A8
hf download Inferact/GLM-5.4-DFlash2 --revision 395bae955efe3bb37d8ad810dc7c2faf61abc1bb --local-dir ~/models/GLM-5.4-DFlash2
(cd ~/models/GLM-5.4-TFQ6-3.2bpw-A8 && sha256sum -c SHA256SUMS)
```

## 3. Build

On one machine:

```bash
bash scripts/build.sh
```

It fetches Zig, NCCL 2.30.7 and the engine at the commit [`config/lock.json`](config/lock.json) names, checks the first two against their checksums, and leaves `state/engine/`. Most of the time, 11 to 15 minutes for us, goes into the GPU kernels. The compiler prints some warnings on the way, and under one of them Zig writes `failed command:`. Nothing has failed there, so let it run. The build is done when it prints three checksums. Copy that folder to the other two, so that all three run the same bytes:

```bash
rsync -a state/engine/ spark-1:GLM-5.4-Frugal-DGX-Sparks-BIZ/state/engine/     # and spark-2
```

## 4. The key

The ranks prove to each other that they hold the same key. Make it once and copy it over the cables, not through another machine:

```bash
(umask 077; head -c 32 /dev/urandom | base64 > state/rank.key)
scp -p state/rank.key spark-1:GLM-5.4-Frugal-DGX-Sparks-BIZ/state/             # and spark-2
```

## 5. Your site file

```bash
cp examples/site.env state/site.env
```

Fill in the SSH names, the folders, `MASTER`, and the network names of your machines. The same file goes to all three GB10s and to the machine you start them from. What you leave out keeps the value of [`config/tp3.env`](config/tp3.env).

## 6. Check, start, ask

From any machine with SSH to the three:

```bash
bash scripts/cluster.sh state/site.env check
bash scripts/cluster.sh state/site.env start
```

`check` compares the engine, the settings, the key and the weights on the three machines and looks for free memory. `start` checks the same, starts the three ranks and waits. The very first start reads every weight for its checksum; with the engine before this one that took us about 13 minutes, and we have not timed it since. Later ones take about two minutes, or three after a change of engine.

On rank 0:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "GLM-5.4-TFQ6-3.2bpw-A8", "messages": [{"role": "user", "content": "Say hello in three languages."}], "max_tokens": 200}'
```

`GET /v1/models` names the model if yours is called otherwise. The API is OpenAI's. It listens on rank 0's loopback. To reach it from elsewhere, use an SSH tunnel, or set two lines in the site file: `HOST`, an address of rank 0 that the others can reach, and `API_KEY_FILE`, the path on rank 0 of a file with a key of your own (`chmod 600`). Requests then carry `Authorization: Bearer` and that key. It is plain HTTP: use an address on a network you trust, or a VPN's.

GLM-5.4 always thinks before it answers. A request can set how much with `"reasoning_effort"`: `low`, `high` or `max`. One that names none gets `high` here (`REASONING_EFFORT` in the settings); the model's own default is `max`. The thoughts count as part of the reply: a request that names no `max_tokens` gets up to 32,768 (`MAX_TOKENS`), and a small limit can end the reply before the answer begins.

## 7. See that it is right

- **The network.** `grep 'via NET' state/logs/rank-0.log` should say `NET/IB` on every line. `NET/Socket` means that the RDMA names in the site file are wrong and the traffic goes over plain sockets, which is slower.
- **The memory.** `bash scripts/cluster.sh state/site.env status` shows what is left. About four GiB after a start is what we see.
- **A long prompt.** Try 30,000 tokens before a million. It should take two and a half minutes or less.

## 8. Stop

```bash
bash scripts/cluster.sh state/site.env stop
```

It ends this recipe's three ranks and leaves other programs alone.

## When something goes wrong

| You see | It means |
|---|---|
| `check`: `differs from rank 0` | the lines below it name the file. Copy it from rank 0 |
| `a start needs 115 GiB available` (less with a shorter `CONTEXT`) | another program holds memory. A desktop session alone can take several GiB |
| `other users can read …rank.key` | `chmod 600 state/rank.key` |
| `serve.sh: … GiB available, below 3: stopping the engine` | the memory guard. Nothing is broken; [make room](docs/memory.md#if-you-need-room) |
| `rank R is gone` during a start | the log's last lines follow. The first machine to stop names the cause; the others only report that a rank left |
| A reply takes minutes to begin | the conversation is read from its start: it is new, another one came in between, or an earlier message changed ([speed](docs/speed.md#the-next-message)) |
