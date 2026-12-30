#!/usr/bin/env bash
# GLM-5.4's routed experts to TFQ v6 on one GB10, a layer a process; the same command goes on where it stopped.
#   LAYERS="3 4 5" bash convert.sh BF16_DIR OUT_DIR TFQ_DIR      BF16_DIR: zai-org/GLM-5.4-BF16; TFQ_DIR: ashhart/TFQ, built (README of this folder)
# The recipe: layers 26-53 at 4.0 bits, 3-25 and 54-77 at 3.0 with plan.json's half at 2.5, 78 (the MTP layer) at 2.5.
set -euo pipefail
model=$1 out=$2 tfq=$3 here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/log"
for l in ${LAYERS:-$(seq 3 78)}; do
  shard=$out/moe_L$(printf %02d "$l").tffp6 done_=$out/log/L$l.ok
  [ -s "$shard" ] && [ -e "$done_" ] && continue
  case $l in 2[6-9] | 3? | 4? | 5[0-3]) rate=(--bits 4.0) ;; 78) rate=(--bits 2.5) ;; *) rate=(--bits 3.0 --rate-plan "$here/plan.json") ;; esac
  "$tfq/build/tfq6-moe-convert-cuda" --model "$model" --out "$out" --layers "$l" "$l" "${rate[@]}" \
    --mode uniform --quality "${QUALITY:-turbo}" --eq sinkhorn --a8 > "$out/log/L$l.log" 2>&1
  "$tfq/build/tfq3-inspect" "$shard" > "$out/log/L$l.inspect" 2>&1
  grep -q 'XXH64 verified' "$out/log/L$l.inspect" || { echo "layer $l: its checksums do not match" >&2; exit 1; }
  touch "$done_"
  echo "layer $l: $(stat -c %s "$shard") bytes, $(grep -oE 'avg=[0-9.]+ bpw|SNR:.*' "$out/log/L$l.log" | tr '\n' ' ')"
done
