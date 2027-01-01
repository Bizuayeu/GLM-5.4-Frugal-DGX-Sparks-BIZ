# GLM-5.4-Frugal：DGX Spark 3 台で動かす

[English](README.md)

GLM-5.4 の重みは 7,540 億個あります。このレシピは、それを GB10 3 台（DGX Spark か互換機、1 台 128 GB）で動かします。1 人で使う形で、文脈は 100 万トークンまでです。エンジンは [TensorFold](https://github.com/ashhart/TensorFold)、重みは [TFQ](https://github.com/ashhart/TFQ) で量子化した物を使います。

**実験的な位置づけ（Experimental）です。** エンジンは TensorFold の公式の版ではなく、こちらの開発版のブランチです。3 台に 100 万トークンを載せるには 1 値 4.5 bit の KV が要りますが、TensorFold は値を落とさない KV だけを受け入れます（[上流の決め](https://github.com/ashhart/TensorFold/pull/12453#issuecomment-8282376242)）。そのため、このレシピは開発版を使い続けます。どの版も、公開の前に 3 台で確かめています。

| | |
|---|---|
| 機械 | GB10 3 台。QSFP の口どうしを輪につなぐ |
| 重み | [GLM-5.4-TFQ6-3.2bpw-A8](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8)、303 GiB |
| 文脈 | 1,048,576 トークン、会話は 1 本ずつ |
| 読み込み | 1,000,000 トークンを 1 時間 22 分。85,000 トークンは約 5 分半 |
| 生成 | 投機なしで 10 tok/s、投機ありの会話で 17〜18 tok/s |
| 元のモデルとの差 | 短い文 4 本で KL 0.0447。BF16 の KV なら 0.0477 |

## 向いている使い方

**1 人が、長い材料を扱う時です。** コードの一式、契約書の束、1 年分の議事録などを、1 本の長い会話で尋ねる使い方です。3 台の設定は、そのために決めています。

**数人で使う時や、会話を行き来する時には向きません。** KV を 3 台で分けて、会話を 1 本だけ持つからです。同じ会話の次の発言では、新しい分だけを読みます。85,000 トークンの会話の返事が、18 秒で返りました。頭から読むと、約 5 分半かかる長さです。100 万トークンの会話でも、最初の字まで 11 秒でした。別の会話を挟んだ後の長い会話は、また頭から読み直します。数人で使うなら 4 台ですが、そのレシピはまだありません。

**文だけを受け付けます。** 画像と動画は扱えません。

## 始め方

[SETUP.ja.md](SETUP.ja.md) に、まっさらな機械から最初の答えまでの手順があります。短く書くと、こうです。

```bash
git clone https://github.com/Bizuayeu/GLM-5.4-Frugal-DGX-Sparks-BIZ && cd GLM-5.4-Frugal-DGX-Sparks-BIZ
bash scripts/build.sh                                 # 1 台で。できた state/engine をほかの 2 台へ写す
mkdir -p state && cp examples/site.env state/site.env # 自分の値にする
bash scripts/cluster.sh state/site.env start
```

## 載せ方

公式の MXFP8 版を BF16 の KV で動かすと、100 万トークンには 3 台のそれぞれで 338 GiB 要ります。このレシピでは 112 GiB です。

- **expert を 2.5〜4 bit にする。** 1 トークンで 2 回通る層を厚く、あまり選ばれない expert を薄くします。[重みの作り方](docs/quantization.ja.md)
- **KV を 1 値 4.5 bit にして、3 台で分ける。** 選ばれた行を集めてから使うので、分けても答えは変わりません。[KV](docs/kv-cache.ja.md)
- **残りは、小さな工夫を重ねる。** どれにも代価を書きました。[メモリ](docs/memory.ja.md)

## 答えの質

BF16 版をそのまま通すプログラムを作り、答えを 1 行ずつ比べました。表と、そこから言えない事は[検証](docs/validation.ja.md)にあります。要点は次のとおりです。

- 4.5 bit の KV は、このレシピの設計の一部です。重みは、この KV で動かす前提で作りました。元のモデルとの差は、BF16 の KV の時と同じくらいです。短い文 4 本の KL は 0.0447 で、BF16 の KV では 0.0477 でした。文によって違いがあり、日本語の文では、4.5 bit の KV の方が少し遠くなります（0.0422 と 0.0389）。差の大半は、モデルが暗記していると見られる英語の 1 本で出ました。
- 長い文（1 本 16,000 トークン）では、2 つの KV の答えの間の差が、KL で 0.0097 です。
- 100 万トークンに隠した 12 個の事実を全部見つけ、どこにも書いていない 2 個には「none」と答えます。
- 離れた 3 つの事実を組み合わせる問いは、100 万トークンで 16 問中 11〜12 問（このレシピのエンジンで 11 問、前のビルドで 12 問。1 問の差は揺れの範囲）、10 万トークンで 15〜16 問の正解です。BF16 の KV でも、載る長さまでは同じように落ちます。
- コードや推論のベンチマークは、まだ回していません。

## エンジンの今

エンジンは、TensorFold の[開発版のブランチ](https://github.com/Bizuayeu/TensorFold/tree/glm54-tfq6-cache)です。部品の多くは、TensorFold の `main` に入ったか、審査を受けています。4.5 bit の KV は、このブランチに残ります。

| 部品 | 状態 |
|---|---|
| TFQ v6 の expert、MXFP8 の重み、expert と投機の高速化 | `main` に入った |
| TFQ v6 の `o_proj` | `main` に入った（[#12376](https://github.com/ashhart/TensorFold/pull/12376)） |
| GLM-5.4 のループ | `main` に入った（[#12422](https://github.com/ashhart/TensorFold/pull/12422)、@ajensenwaud） |
| GLM-5.4 の配信 | `main` に入った（[#12724](https://github.com/ashhart/TensorFold/pull/12724)、@ajensenwaud） |
| 3 台で分ける KV | `main` に入った（[#12434](https://github.com/ashhart/TensorFold/pull/12434)） |
| 4.5 bit の KV | このブランチだけ。TensorFold は 2027 年 1 月 1 日に[受け入れないと決めた](https://github.com/ashhart/TensorFold/pull/12453#issuecomment-8282376242)（値を落とす KV は受けない方針） |
| expert のファイルを、複数のスレッドで読む | `main` に入った（[#12799](https://github.com/ashhart/TensorFold/pull/12799)） |
| prompt の KV の行を RDMA で送る | このブランチだけ |

## 文書

| | |
|---|---|
| [SETUP.ja.md](SETUP.ja.md) | まっさらな機械から最初の答えまで |
| [docs/speed.ja.md](docs/speed.ja.md) | どのくらい出るか、時間の内訳、効いた物 |
| [docs/memory.ja.md](docs/memory.ja.md) | 1 台 119 GiB の使いみちと、削る順 |
| [docs/kv-cache.ja.md](docs/kv-cache.ja.md) | 100 万トークンの載せ方 |
| [docs/quantization.ja.md](docs/quantization.ja.md) | 重みを作り直す、自分の配分で作る |
| [docs/validation.ja.md](docs/validation.ja.md) | 答えの確かめ方 |
| [config/tp3.env](config/tp3.env) | 設定と、その理由（英語） |

## 謝辞

- TensorFold と TFQ を作った [ashhart](https://github.com/ashhart)。
- GLM-5.4 のループを CUDA で書いた [ajensenwaud](https://github.com/ajensenwaud)。[DGX Spark 3 台の別のレシピ](https://github.com/ajensenwaud/glmspark-5.4-3dgx)も公開しています。
- GLM-5.3 を DGX Spark 3 台で動かし、できることを示した [MiaAI-Lab](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold)。KV の分け方は、そのパッチを手本にしました。
- DFlash 2 の重みを公開した [Inferact](https://huggingface.co/Inferact/GLM-5.4-DFlash2) と、モデルを作った Z.AI。

## ライセンス

このリポジトリは [Apache-2.0](LICENSE) です。重みと投機用の重みは [GLM-5.4 License](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8/blob/main/LICENSE) で、商用に使えます。モデルを API などで提供する事業をしていて、年の売上が 10 億米ドルを超える会社は、先に Z.AI の審査が要ります。Z.AI・NVIDIA・TensorFold の公式の物ではありません。
