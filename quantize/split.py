"""Pieces of a safetensors checkpoint, copied byte for byte, for the two steps around the experts' conversion.

    python split.py rest  MXFP8_DIR OUT_DIR              every tensor but the routed experts, into files of at most 4 GiB
    python split.py oproj BF16_DIR LAYER OUT_DIR         one layer's attention output projection, as OUT_DIR/model.safetensors

Standard library only; it never holds more than 16 MiB of a tensor.
"""

import json
import re
import struct
import sys
from pathlib import Path

ROUTED = re.compile(r"\.mlp\.experts\.\d+\.")
MOST = 4 << 30


def header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    return 8 + size, tensors


def catalog(folder):
    """Every tensor of the folder's files: name to (file, where its bytes start, their count, dtype, shape)."""
    out = {}
    for path in sorted(folder.glob("*.safetensors")):
        base, tensors = header(path)
        for name, t in tensors.items():
            assert name not in out, f"{name} is in two files"
            a, b = t["data_offsets"]
            out[name] = (path, base + a, b - a, t["dtype"], t["shape"])
    assert out, f"no safetensors files in {folder}"
    return out


def write(path, tensors, names):
    at, head = 0, {}
    for name in names:
        _, _, size, dtype, shape = tensors[name]
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for name in names:
            source, start, size, _, _ = tensors[name]
            with source.open("rb") as f:
                f.seek(start)
                while size:
                    piece = f.read(min(size, 16 << 20))
                    assert piece, f"{source} ends inside {name}"
                    out.write(piece)
                    size -= len(piece)


def rest(source, out, most=MOST):
    tensors = catalog(source)
    names = sorted(n for n in tensors if not ROUTED.search(n))
    files, size = [[]], 0
    for name in names:
        if files[-1] and size + tensors[name][2] > most:
            files.append([])
            size = 0
        files[-1].append(name)
        size += tensors[name][2]
    out.mkdir(parents=True, exist_ok=True)
    for i, part in enumerate(files, 1):
        write(out / f"model-nonexpert-{i:05d}-of-{len(files):05d}.safetensors", tensors, part)
    print(f"{len(names)} of {len(tensors)} tensors, {sum(tensors[n][2] for n in names) / 2**30:.2f} GiB, {len(files)} files")


def oproj(source, layer, out):
    tensors = catalog(source)
    name = f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
    assert tensors[name][3] == "BF16", f"{name} is {tensors[name][3]}: take it from the BF16 release"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "model.safetensors", tensors, [name])
    print(f"{name}: {tensors[name][4]}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "rest":
        rest(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 5 and sys.argv[1] == "oproj":
        oproj(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit(__doc__)
