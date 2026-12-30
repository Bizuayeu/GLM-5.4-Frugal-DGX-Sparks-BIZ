# 量子化：重みの作り方

[English](quantization.md)

動かすだけなら、このページは要りません。[GLM-5.4-TFQ6-3.2bpw-A8](https://huggingface.co/Bizuayeu/GLM-5.4-TFQ6-3.2bpw-A8) を取ってください。ここには、同じ重みを作り直す手順と、自分で bit の配分を決めるための材料を書きます。

## 何を、何に量子化したか

| 部分 | 形 | 大きさ |
|---|---|---|
| routed expert（層 3〜77 と、MTP の層 78） | TFQ v6（`.tffp6`）、1 値あたり平均 3.2 bit | 276.5 GiB |
| attention、shared expert、dense MLP、索引 | zai-org の MXFP8 をそのまま写した | 次の行と合わせて 21.3 GiB |
| 埋め込み、norm、router、ループのゲート、画像の塔 | zai-org の元の精度のまま写した | |
| 層 0〜77 の `o_proj`（2 つ目の写し） | TFQ v6 の 6.0 bit | 5.5 GiB |

expert の元は、[zai-org/GLM-5.4-BF16](https://huggingface.co/zai-org/GLM-5.4-BF16) の `a546af7b52` です。MXFP8 版からは作らないでください。expert がもう丸められているので、2 回丸めることになります。ほかの部分は [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) の `e123c583d8` です。

## bit の配分

GLM-5.4 は、1 トークンごとに層 26〜53 を 2 回通ります。ここの誤差は 2 回乗って先へ伝わるので、いちばん厚くします。ほかの層では、選ばれる回数の少ない半分の expert を、いちばん薄くします。

| 層 | expert | 1 値の bit | 重みの SNR |
|---|---|---|---|
| 26〜53（ループ） | 256 個全部 | 4.0 | 23.1 dB |
| 3〜25、54〜77 | よく選ばれる 128 個 | 3.0 | 17.1〜17.3 dB |
| 3〜25、54〜77 | あまり選ばれない 128 個 | 2.5 | 14.1〜14.3 dB |
| 78（MTP の層） | 256 個全部 | 2.5 | 14.1 dB |

1 つの expert の gate・up・down は、いつも同じ bit 数です。

**「あまり選ばれない」の数え方。** [BF16 版を numpy で通す参照計算](https://github.com/Bizuayeu/TensorFold/tree/glm54-reference)に 4 本の文（日本語の文章、英語、Zig のコード、表とその問い。計 16,162 トークン）を読ませ、router の選択を層ごとに数えました。数は [`quantize/experts.npy`](../quantize/experts.npy) にあります。2.5 bit の半分が受け持つのは、その層の選択の平均 26.5% です（層によって 16.4〜36.8%）。ループの層を 2 回と数えた全部の選択に対しては、12.1% です。

**数える文は、使い方に合わせてください。** expert には得意な分野があります。英語だけで数えると、日本語や専門分野を担う expert が下の半分に落ちると見ています（試してはいません）。数えるのに使った 4 本は、損を測ったのと同じ文です。ほかの文での損は、モデルカードの表より少し大きいかもしれません。

## 手順

GB10 が 1 台以上、BF16 版を置く約 1.5 TB と、できた重みを置く 330 GB の空きが要ります。手順 6 では MXFP8 版も読むので、さらに約 780 GB 要ります。入りきらなければ、expert と `o_proj` を先に作り、BF16 版を消してから取ってください。

1. **元の重みを取る。** `hf download zai-org/GLM-5.4-BF16 --revision a546af7b525aac32187222e5fcff6a67ed960a08 --local-dir glm54-bf16`
2. **変換器を組む。** 使ったのは TFQ の `b907ad6` です。`main` の `b937a2f` に `--kv4` という旗を足した物で、この手順では使いません。

   ```bash
   git clone https://github.com/ashhart/TFQ && git -C TFQ checkout b937a2ffdd98130b28501203f6a86dd2aec7dec5
   make -C TFQ CUDA_ARCH=sm_121 NVCC=/usr/local/cuda/bin/nvcc build/tfq6-moe-convert-cuda build/tfq6-convert-cuda build/tfq3-inspect
   ```

3. **配分の file を作る。** こちらの物（[`quantize/plan.json`](../quantize/plan.json)）を使っても構いません。`python quantize/make_plan.py quantize/experts.npy plan.json` で、同じ byte の file ができます。
4. **変換する。** 1 層を 1 つのプロセスで回します。台が複数あれば、層を分けてください。

   ```bash
   LAYERS="$(seq -s ' ' 3 28)" bash quantize/convert.sh glm54-bf16 glm54-experts TFQ
   ```

   台本は、できた file のチェックサムを確かめ、止まっても続きから始めます。GB10 3 台で、元の重みを各台へ写す時間も入れて、約 4 時間半でした。
5. **1 層を、元の重みと比べる。** 変換器は、書いた物の SNR を出します。それとは別に、試しに変換した 1 層の expert 2 つを、TFQ の形式の説明から書いた自作のプログラムで戻し、行列ごとに BF16 と比べました。2 つの SNR は 0.01 dB まで一致しました。行列を違う名前で書いた誤りは、チェックサムでは分からず、ここで見つかります。
6. **残りを足す。** `python quantize/split.py rest GLM-5.4 glm54-rest` で、routed expert 以外のテンソルを、MXFP8 版から byte のまま写します。

### `turbo` か `exact` か

| `--quality` | 4.0 bit の SNR | 2.5 bit の SNR | 75 層を GB10 1 台で |
|---|---|---|---|
| `exact` | 23.33 dB | 14.42 dB | 約 107 時間 |
| `fast` | 23.07 dB | 14.08 dB | 約 15〜22 時間 |
| **`turbo`（採用）** | 23.08 dB | 14.11 dB | 約 11〜15 時間 |

層 30 の expert 2 つで測りました。時間は、そこからの計算です。`turbo` で失う分は 1 値あたり約 0.05 bit、3 台の 1 台あたりで 1.3 GiB に当たります。モデルの答えでの比べは、していません。

### attention の出口の射影（`o_proj`）

`o_proj` は attention でいちばん大きい行列で、TFQ v6 の 6.0 bit にすると、1 台 0.7 GiB 空きます。コード・英語・日本語の 48,000 行で、BF16 の `o_proj` の答えとの差は KL 0.0091 でした。MXFP8 の `o_proj` の差は 0.0096 で、ほぼ同じです。層ごとの行列を 1 つの safetensors に切り出してから、TFQ v6 にします。

```bash
python quantize/split.py oproj glm54-bf16 30 L30
TFQ/build/tfq6-convert-cuda --input L30/model.safetensors --output L30/out --bits 6.0 --quality turbo --eq sinkhorn --a8
```

## 間違えやすい所

- **`--mode uniform` を付けないと、`--bits` が効きません。** 既定の [`heat43525`](https://github.com/ashhart/TFQ/blob/b937a2ffdd98130b28501203f6a86dd2aec7dec5/src/converters/tfq6/convert_moe_v6.cu#L168) は、bit 数を自分で決めます。
- **配分のキーに層の番号を付けます。** `L17.e017.down` は行列 1 つです。`e017.down` だと、その回に変換する全部の層の expert 17 に効きます。
- **`rate_x2` は bit 数の 2 倍です。** 5 が 2.5 bit です。
- **`--mixed-rowblk` は使いません。** 途中で bit 数の変わる行列は、[TensorFold の CUDA のエンジンが断ります](https://github.com/ashhart/TensorFold/blob/07934bd6155050e4e9000f320d3ad4c82e3fb7af/zig/src/cuda/tfq6_moe.zig#L140)。
- **`--a8` は、1 つの層の全部に付けるか、全部に付けないかです。** 混ざると[読み込みで止まります](https://github.com/ashhart/TensorFold/blob/07934bd6155050e4e9000f320d3ad4c82e3fb7af/zig/src/cuda/tfq6_moe.zig#L327)。
- **`--eq sinkhorn` は、研磨（polish）も有効にします。** 別に頼む必要はありません。
- **できた file には、その層の shared expert も 4.0 bit で入ります。** TensorFold はこれを読まず、MXFP8 の方を使います。

## 比べていないこと

- **同じ大きさの、別の配分。** `down` だけを `gate`・`up` より 0.5 bit 厚くしても、大きさはほぼ同じです（ループは 3.5・3.5・4.0、ほかの層の上の半分は 3.0・3.0・3.5、下の半分は 2.5・2.5・3.0）。変換の前の見積もりでは、こちらの方が損が小さいと出ていました。先に動かすことを優先して、単純な方を作りました。作り直す時は、数層ずつ両方を変換して比べてください。
- **zai-org の MXFP8 版。** GB10 3 台に載らないので、同じ文での損の数がありません。
- **A8 を付けない重み。** この旗は、expert への入力を 8 bit に丸めるようエンジンに頼む物です。書かれる重みは、付けても付けなくても同じです。
