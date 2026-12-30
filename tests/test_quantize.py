"""The plan and the tools that make the weights, on small files."""

import json
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quantize"))
import split

try:
    import numpy
except ImportError:
    numpy = None

ATTN = "model.language_model.layers.{}.self_attn.o_proj.weight"
EXPERT = "model.language_model.layers.{}.mlp.experts.{}.up_proj.weight"
SHARED = "model.language_model.layers.{}.mlp.shared_experts.up_proj.weight"


def save(path, tensors):
    at, head, body = 0, {"__metadata__": {"format": "pt"}}, b""
    for name, (dtype, data) in tensors.items():
        head[name] = {"dtype": dtype, "shape": [len(data)], "data_offsets": [at, at + len(data)]}
        at += len(data)
        body += data
    text = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)


class Split(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        r = random.Random(1)
        self.data = {}
        for file, names in {"a": [ATTN.format(3), EXPERT.format(3, 0), SHARED.format(3)], "b": [ATTN.format(4), EXPERT.format(4, 255), "lm_head.weight"]}.items():
            part = {n: ("BF16", r.randbytes(2 * r.randrange(8, 60))) for n in names}
            save(self.dir / f"{file}.safetensors", part)
            self.data |= {n: d for n, (_, d) in part.items()}

    def read(self, folder):
        out = {}
        for name, (path, start, size, _, _) in split.catalog(folder).items():
            out[name] = path.read_bytes()[start : start + size]
        return out

    def test_the_rest_is_everything_but_the_routed_experts_byte_for_byte(self):
        want = {n: d for n, d in self.data.items() if ".mlp.experts." not in n}
        self.assertEqual(len(want), 4)
        for most in (split.MOST, 100, 1):
            out = self.dir / f"out{most}"
            split.rest(self.dir, out, most)
            self.assertEqual(self.read(out), want)
        self.assertEqual(len(list((self.dir / "out1").iterdir())), 4)

    def test_one_projection_and_no_other_precision(self):
        split.oproj(self.dir, 4, self.dir / "o")
        self.assertEqual(self.read(self.dir / "o"), {ATTN.format(4): self.data[ATTN.format(4)]})
        save(self.dir / "c.safetensors", {ATTN.format(5): ("F8_E4M3", b"abcd")})
        with self.assertRaisesRegex(AssertionError, "take it from the BF16 release"):
            split.oproj(self.dir, 5, self.dir / "o5")


class Plan(unittest.TestCase):
    def test_the_plan_is_the_half_chosen_least_outside_the_loop(self):
        plan = json.loads((ROOT / "quantize" / "plan.json").read_text())["tensors"]
        self.assertEqual({v["rate_x2"] for v in plan.values()}, {5})
        layers = {}
        for key in plan:
            layer, expert, part = key.split(".")
            layers.setdefault(int(layer[1:]), {}).setdefault(int(expert[1:]), set()).add(part)
        self.assertEqual(sorted(layers), [*range(3, 26), *range(54, 78)])
        for experts in layers.values():
            self.assertEqual(len(experts), 128)
            self.assertTrue(all(parts == {"gate", "up", "down"} for parts in experts.values()))

    @unittest.skipUnless(numpy, "needs numpy")
    def test_the_script_writes_the_same_plan(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "plan.json"
            r = subprocess.run([sys.executable, ROOT / "quantize" / "make_plan.py", ROOT / "quantize" / "experts.npy", out], check=False, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("12.1% of all", r.stdout)
            self.assertEqual(out.read_bytes(), (ROOT / "quantize" / "plan.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
