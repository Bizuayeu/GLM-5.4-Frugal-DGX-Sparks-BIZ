# 手順

[English](SETUP.md) · [概要](README.ja.md)

まっさらな GB10 3 台から、最初の答えが返るまでです。時間のほとんどはダウンロードです。330 GB あるので、1 Gbit/s の回線で約 45 分、100 Mbit/s なら 7 時間かかります。断りのない限り、コマンドは 3 台のそれぞれで、このリポジトリのフォルダから打ちます。

## 1. 機械とケーブル

- 128 GB の GB10（DGX Spark か互換機）3 台。CUDA 13.0 の toolkit が入っていること。kernel は DGX OS の NVIDIA の物で動かしています。
- QSFP の口どうしを、2 台ごとに 1 本のケーブルで輪につなぎます。ケーブルごとに小さなサブネットを割り当て、ほかの 2 台からケーブル越しに届く住所を、1 台に 1 つ決めます。rank 0 のその住所が `MASTER` です。つなぎ方は[直結の手順](https://github.com/Bizuayeu/GLM-5.3-Flash-DGX-Sparks-BIZ/blob/main/docs/qsfp-network.ja.md)、ほかの準備は[ホストの準備](https://github.com/Bizuayeu/GLM-5.3-Flash-DGX-Sparks-BIZ/blob/main/docs/hosts.ja.md)にあります。どちらも同じ機械での手順です。
- 1 台に 340 GB のディスクの空き。重みが 326 GB、投機用の重みが 4 GB です。
- 長い prompt の前に、[GPU のクロックに上限をかけます](docs/speed.ja.md#熱)。

モデルを動かす間は、ほかのプログラムを止めてください。119 GiB のうち 116 GiB を使います。

## 2. ダウンロード

このリポジトリを、3 台の同じ場所に置きます。起動の命令を別の機械から出すなら、そこにも置きます。

```bash
git clone https://github.com/Bizuayeu/GLM-5.4-Frugal-DGX-Sparks-BIZ && cd GLM-5.4-Frugal-DGX-Sparks-BIZ && mkdir -p state
```

重み 303 GiB（326 GB）と、投機用の重みを、**3 台とも**に置きます。回線が細ければ、1 台で取り、ケーブル越しに写してください。版は [`config/lock.json`](config/lock.json) にあります。

```bash
hf download Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8 --revision e1d77afe1b705a39e39b08a84484bdf5224ac1eb --local-dir ~/models/GLM-5.4-TFQ6-3.2bpw-A8
hf download Inferact/GLM-5.4-DFlash2 --revision 395bae955efe3bb37d8ad810dc7c2faf61abc1bb --local-dir ~/models/GLM-5.4-DFlash2
(cd ~/models/GLM-5.4-TFQ6-3.2bpw-A8 && sha256sum -c SHA256SUMS)
```

## 3. エンジンを組む

1 台で打ちます。

```bash
bash scripts/build.sh
```

Zig と NCCL 2.30.7 と、[`config/lock.json`](config/lock.json) に書いた版のエンジンを取り、`state/engine/` に置きます。Zig と NCCL は、チェックサムを照らします。ほとんどは GPU の kernel を組む時間で、手元では 11〜15 分です。途中でコンパイラの警告がいくつか出て、そのうちの 1 つには Zig が `failed command:` と書き添えます。失敗ではないので、そのまま待ってください。最後にチェックサムが 3 行出れば、できています。できたフォルダを、ほかの 2 台へ写してください。3 台が同じ byte を動かすためです。

```bash
rsync -a state/engine/ spark-1:GLM-5.4-Frugal-DGX-Sparks-BIZ/state/engine/     # spark-2 にも
```

## 4. 鍵

3 台は、同じ鍵を持っていることを互いに確かめます。1 度だけ作り、ほかの機械を通さず、ケーブル越しに写します。

```bash
(umask 077; head -c 32 /dev/urandom | base64 > state/rank.key)
scp -p state/rank.key spark-1:GLM-5.4-Frugal-DGX-Sparks-BIZ/state/             # spark-2 にも
```

## 5. 自分の設定ファイル

```bash
cp examples/site.env state/site.env
```

SSH の名前、フォルダ、`MASTER`、網の口の名前を、自分の値にします。同じファイルを、3 台と、起動の命令を出す機械に置きます。書かなかった物は、[`config/tp3.env`](config/tp3.env) の値になります。

## 6. 照らす、起こす、尋ねる

3 台に SSH できる機械なら、どこからでも打てます。

```bash
bash scripts/cluster.sh state/site.env check
bash scripts/cluster.sh state/site.env start
```

`check` は、エンジン・設定・鍵・重みが 3 台で同じかと、メモリの空きを見ます。`start` は、同じ事を確かめてから 3 台を起こし、答えられるまで待ちます。いちばん最初の起動は、重みを全部読んでチェックサムを取ります。0.1.3 のエンジンでは約 13 分で、その後は測り直していません。2 回目からは約 2 分、エンジンを替えた直後は約 3 分です。

rank 0 で尋ねます。

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "GLM-5.4-TFQ6-3.2bpw-A8", "messages": [{"role": "user", "content": "3 つの言葉で挨拶してください。"}], "max_tokens": 200}'
```

モデルの名前が違う時は、`GET /v1/models` で分かります。API は OpenAI と同じ形です。待ち受けるのは rank 0 の中だけです。ほかの機械から使う時は、SSH のトンネルを使うか、設定ファイルで次の 2 行を決めてください。`HOST` は、ほかの機械から届く rank 0 の住所です。`API_KEY_FILE` は、自分で決めた鍵を書いたファイルの、rank 0 での置き場所です（`chmod 600`）。リクエストには `Authorization: Bearer` に続けてその鍵を付けます。通信は暗号化しない HTTP なので、信頼できる網か、VPN の住所にしてください。

GLM-5.4 は、答える前に必ず考えます。考える量は、要求の `"reasoning_effort"` に `low`・`high`・`max` のどれかを書いて決めます。書かない要求は、このレシピでは `high` です（設定の `REASONING_EFFORT`）。モデルそのものの既定は `max` です。考えた分も返事の長さに入ります。`max_tokens` を書かない要求は 32,768 トークンまでです（`MAX_TOKENS`）。小さくしすぎると、答えが始まる前に返事が終わる事があります。

## 7. 正しく動いているかを見る

- **網**：`grep 'via NET' state/logs/rank-0.log` の行が、全部 `NET/IB` になっていること。`NET/Socket` が出たら、設定ファイルの RDMA の名前が違います。普通のソケットで通信していて、その分遅くなります。
- **メモリ**：`bash scripts/cluster.sh state/site.env status` で空きが出ます。手元では、起動の後に 4 GiB 前後残ります。
- **長い prompt**：100 万の前に、3 万トークンで試してください。2 分半か、それより早く読み終わるはずです。

## 8. 止める

```bash
bash scripts/cluster.sh state/site.env stop
```

このレシピで起こした 3 つだけを止めます。ほかのプログラムには触りません。

## うまくいかない時

| 出る物 | 意味 |
|---|---|
| `check` の `differs from rank 0` | 下の行に、違うファイルの名前が出る。rank 0 から写す |
| `a start needs 116 GiB available`（`CONTEXT` を短くすると、数も小さくなる） | ほかのプログラムがメモリを使っている。デスクトップの画面だけで数 GiB 使うこともある |
| `other users can read …rank.key` | `chmod 600 state/rank.key` |
| `serve.sh: … GiB available, below 3: stopping the engine` | メモリの見張りが止めた。壊れてはいない。[場所を空ける](docs/memory.ja.md#場所が足りない時) |
| 起動の途中の `rank R is gone` | 続けて log の終わりが出る。原因は、最初に止まった台の log にある。ほかの台には「相手がいなくなった」としか出ない |
| 返事が始まるまで、何分もかかる | 会話を頭から読んでいる。新しい会話か、別の会話を挟んだか、前の発言が変わった時（[速さ](docs/speed.ja.md#次の発言)） |
