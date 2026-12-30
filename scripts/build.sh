#!/usr/bin/env bash
# The engine, on one GB10: build.sh        Everything it fetches is named, with its checksum, in config/lock.json.
# Leaves state/engine/tensorfold-native and state/engine/libnccl.so.2; copy that folder to the other two machines.
# Needs git, curl, unzip, python3 and CUDA 13.0's nvcc (NVCC=/path/to/nvcc if it is not under /usr/local/cuda).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
lock() { python3 -c 'import json, sys; v = json.load(open(sys.argv[1])); [v := v[k] for k in sys.argv[2].split(".")]; print(v)' "$here/config/lock.json" "$1"; }
fetch() { # name in the lock, file
  [ -f "$2" ] || { curl -fL --retry 3 -o "$2.part" "$(lock "$1.url")" && mv "$2.part" "$2"; }
  echo "$(lock "$1.sha256")  $2" | sha256sum -c --quiet || { echo "build.sh: $2 is not the file config/lock.json names" >&2; exit 1; }
}
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -x "$nvcc" ] || { echo "build.sh: no nvcc at $nvcc" >&2; exit 1; }
[ "$(uname -m)" = aarch64 ] || { echo "build.sh: build on a GB10 (aarch64), not on $(uname -m)" >&2; exit 1; }
work=$here/state/build out=$here/state/engine
mkdir -p "$work" "$out"

fetch zig "$work/zig.tar.xz"
[ -d "$work/zig" ] || { mkdir "$work/zig.part" && tar -xJf "$work/zig.tar.xz" -C "$work/zig.part" --strip-components 1 && mv "$work/zig.part" "$work/zig"; }
fetch nccl "$work/nccl.whl"
unzip -jo -q "$work/nccl.whl" 'nvidia/nccl/lib/libnccl.so.2' -d "$out"

ref=$(lock engine.ref)
[ -d "$work/tensorfold/.git" ] || git init -q "$work/tensorfold"
git -C "$work/tensorfold" fetch -q --depth 1 "$(lock engine.repo)" "$ref"
git -C "$work/tensorfold" checkout -q --detach "$ref"
# setarch -R: some versions of nvcc write other code under another memory layout, so two builds would differ
(cd "$work/tensorfold" && ZIG_GLOBAL_CACHE_DIR="$work/cache" PATH="$work/zig:$PATH" setarch -R "$work/zig/zig" build -Dgpu=spark -Dnvcc="$nvcc")
install -m 755 "$work/tensorfold/zig-out/native/bin/tensorfold-native" "$out/tensorfold-native"
echo "$ref" > "$out/REF"
(cd "$out" && sha256sum tensorfold-native libnccl.so.2 REF > SHA256SUMS && cat SHA256SUMS)
