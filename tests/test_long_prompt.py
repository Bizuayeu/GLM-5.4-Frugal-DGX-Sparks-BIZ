"""The long prompts, their grading, and the published answers graded again."""

import http.server
import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validate"))
import long_prompt as lp


def encode(text):
    return [ord(c) for c in text]


def decode(ids):
    return "".join(map(chr, ids))


class Build(unittest.TestCase):
    TEXT = "one two three\n" * 4000

    def test_a_reader_of_the_notes_alone_finds_every_answer(self):
        for seed in "1234":
            p = lp.lay("chains", 30_000, seed, encode, self.TEXT)
            text = decode(p["ids"])
            self.assertEqual(len(p["ids"]), 30_000)
            signed = dict(re.findall(r"// Note: the (.+) was signed out by (.+)\.", text))
            works = dict(re.findall(r"// Note: (.+) works in the (.+) building\.", text))
            code = dict(re.findall(r"// Note: the door code of the (.+) building is (\d+)\.", text))
            self.assertEqual(len(signed) + len(works) + len(code), 45)
            for thing, want in p["want"].items():
                person = signed.get(thing, "none")
                building = works.get(person, "none")
                self.assertEqual([person, building, code.get(building, "none")], want)

    def test_each_chain_spans_the_three_thirds(self):
        p = lp.lay("chains", 30_000, "7", encode, self.TEXT)
        text = decode(p["ids"])
        for steps in p["want"].values():
            if "none" not in steps:
                at = [text.index(f"signed out by {steps[0]}"), text.index(f"{steps[0]} works in"), text.index(f"of the {steps[1]} building is")]
                self.assertGreater(min(abs(a - b) for a, b in ((at[0], at[1]), (at[1], at[2]), (at[0], at[2]))), 500)

    def test_facts(self):
        p = lp.lay("facts", 20_000, "0", encode, self.TEXT)
        found = dict(re.findall(r"the (.+) is kept in room (\d+)", decode(p["ids"])))
        self.assertEqual((len(found), len(p["want"])), (12, 14))
        self.assertEqual({x: [found.get(x, "none")] for x in p["want"]}, p["want"])

    def test_refusals(self):
        with self.assertRaisesRegex(AssertionError, "do not hold"):
            lp.lay("facts", 500, "0", encode, self.TEXT)
        with self.assertRaisesRegex(AssertionError, "are needed"):
            lp.lay("facts", 90_000, "0", encode, self.TEXT)
        with self.assertRaisesRegex(AssertionError, "names .* already"):
            lp.lay("facts", 20_000, "0", encode, self.TEXT + "a Copper Kettle")


WANT = {"brass globe": ["Mira Novak", "Ivory Otter", "1234"], "copper kettle": ["Tomas Novak", "none", "none"], "marble globe": ["none"] * 3}


class Grade(unittest.TestCase):
    def test_what_counts(self):
        def got(text):
            return tuple(lp.grade(text, WANT).values())

        self.assertEqual(got("x</think>brass globe: Mira Novak, Ivory Otter, 1234\n- `copper kettle`: Tomas Novak, none\n**marble globe**: none"), (3, 3, 3))
        self.assertEqual(got("<think>brass globe: Mira Novak, Ivory Otter, 1234</think>brass globe: Mira Novak, Ivory Heron, 1234\nmarble globe: Mira Novak, none"), (1, 0, 0))
        self.assertEqual(got("brass globe: Mira Novak, the Ivory Otter building\ncopper kettle Tomas"), (2, 0, 0))
        self.assertEqual(lp.grade("iron doorstop: room 8418", {"iron doorstop": ["8418"]}), {"iron doorstop": 1})
        self.assertEqual(lp.grade("iron doorstop: 8419", {"iron doorstop": ["8418"]}), {"iron doorstop": 0})

    def test_the_published_answers(self):
        table = {}
        for path in sorted((ROOT / "results").glob("*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            want = lp.KINDS[d["kind"]](d["size"], d["seed"])[4]
            got = lp.grade(d["text"], want)
            self.assertEqual((sum(got[x] == len(want[x]) for x in want), len(want)), (d["right"], d["questions"]), path.name)
            table[path.stem] = d
        self.assertEqual(len(table), 27)
        self.assertEqual(table["chains-1000000-1-int8"]["text"], table["chains-1000000-1-int8-drafts"]["text"])
        page = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")
        for size, label in ((100_000, "100,000 (two)"), (300_000, "300,000 (two)")):
            bf16, tfq6 = ([table[f"chains-{size}-{s}-{c}"]["right"] for s in (1, 2)] for c in ("bf16", "tfq6"))
            self.assertIn(f"| {label} | {bf16[0]}, {bf16[1]} | {tfq6[0]}, {tfq6[1]} |", page)
        int8, recipe, six = (table[f"chains-1000000-1-{c}"]["right"] for c in ("int8", "recipe", "six"))
        self.assertIn(f"| does not fit | {int8}¹, {recipe}² | {six} |", page)


class Ask(unittest.TestCase):
    def test_one_round(self):
        keys = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                keys.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "m"}]}')

            def do_POST(self):
                keys.append(self.headers.get("Authorization"))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["prompt"] == [1, 2]
                self.send_response(200)
                self.end_headers()
                for event in ({"choices": [{"text": "a"}]}, {"choices": [{"text": "b", "finish_reason": "stop"}]}, {"choices": [], "usage": {"completion_tokens": 2}}):
                    self.wfile.write(b": still here\n\ndata: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        s = http.server.HTTPServer(("127.0.0.1", 0), Server)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        a = lp.ask(f"http://127.0.0.1:{s.server_port}/", {"ids": [1, 2]})
        self.assertEqual((a["text"], a["new"], a["why"], a["size"]), ("ab", 2, "stop", 2))
        lp.ask(f"http://127.0.0.1:{s.server_port}/", {"ids": [1, 2]}, key="k")
        self.assertEqual(keys, [None, None, "Bearer k", "Bearer k"])

    def test_the_text_is_the_same_for_a_seed(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(9):
                (Path(d) / f"{i}.md").write_text(str(i) * 50, encoding="utf-8")
            (Path(d) / "big.md").write_text("x" * 60_001, encoding="utf-8")
            one, two, other = (lp.surrounding(d, s, 10**6) for s in ("1", "1", "2"))
        self.assertEqual(one, two)
        self.assertNotEqual(one, other)
        self.assertNotIn("xxx", one)


if __name__ == "__main__":
    unittest.main()
