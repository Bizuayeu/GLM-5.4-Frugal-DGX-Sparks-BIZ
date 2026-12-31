"""Long prompts with known answers, and their grading: how docs/validation.md's two tests were made.

    python long_prompt.py build facts|chains SIZE SEED --tokenizer DIR/tokenizer.json --text FOLDER -o prompt.json
    python long_prompt.py ask URL prompt.json -o answer.json [--key-file FILE]
    python long_prompt.py grade prompt.json answer.json

facts   twelve notes, "the brass telescope is kept in room 3753", at even distances; the question names fourteen objects,
        and `none` is right for the two no note names.
chains  sixteen questions that each need three notes from three thirds of the text: object, person, building, door code.
        In three of them one note is missing (a different step each), and `none` is right from there on.

SIZE is the prompt's exact length in tokens. FOLDER holds the text around the notes (.md, .zig, .py, .txt files, in an
order the seed fixes); a million tokens need about 5 MB. `build` needs `pip install tokenizers`; the rest is standard library.
"""

import argparse
import itertools
import json
import random
import re
import time
import urllib.request
from pathlib import Path

THINGS = [
    "copper kettle", "violet umbrella", "wooden abacus", "marble chess set", "brass telescope", "paper lantern", "silver whistle",
    "leather atlas", "glass thermometer", "velvet curtain", "iron doorstop", "cedar toolbox", "porcelain owl", "bamboo ladder",
]  # fmt: skip
OBJECTS = [f"{a} {b}" for a in ("brass", "copper", "walnut", "marble") for b in ("telescope", "kettle", "globe", "metronome")]
PEOPLE = [f"{a} {b}" for a in ("Mira", "Tomas", "Ingrid", "Rafael") for b in ("Okafor", "Lindqvist", "Castellano", "Novak")]
BUILDINGS = [f"{a} {b}" for a in ("Amber", "Cobalt", "Ivory", "Scarlet") for b in ("Heron", "Falcon", "Badger", "Otter")]
SAY = ("the {} was signed out by {}", "{} works in the {} building", "the door code of the {} building is {}")
HEAD = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Below are many source files. Somewhere among them are notes {}. Read everything; the questions come at the end.\n\n"
TAIL = "<|assistant|><think>"


def facts(size, _seed):
    """The notes in order, the question, and each object's right answer."""
    r = random.Random(size)
    things = THINGS[:]
    r.shuffle(things)
    rooms = [str(n) for n in r.sample(range(1000, 9999), 12)]
    want = dict(zip(things, [*rooms, "none", "none"], strict=True))
    asked = things[:]
    r.shuffle(asked)
    ask = "For each object below, give the number of the room it is kept in, one line each as `object: number`. Write `none` if no note names the object."
    notes = [f"\n// Inventory note: the {x} is kept in room {n}.\n" for x, n in want.items() if n != "none"]
    return "that say in which room an object is kept", notes, ask, asked, {x: [n] for x, n in want.items()}


def chains(_size, seed):
    r = random.Random(f"chain {seed}")
    objects, people, buildings = (r.sample(x, 16) for x in (OBJECTS, PEOPLE, BUILDINGS))
    codes = [str(n) for n in r.sample(range(1000, 9999), 16)]
    orders = (list(itertools.permutations(range(3))) * 3)[:16]  # which step's note lies in which third
    r.shuffle(orders)
    gone = dict(zip(r.sample(range(16), 3), range(3), strict=True))  # chain to the step whose note is left out
    thirds, want = ([], [], []), {}
    for i, order in enumerate(orders):
        link = (objects[i], people[i], buildings[i], codes[i])
        want[objects[i]] = [x if gone.get(i, 9) > step else "none" for step, x in enumerate(link[1:])]
        for third, step in enumerate(order):
            if gone.get(i) != step:
                thirds[third].append(SAY[step].format(link[step], link[step + 1]))
    for third in thirds:
        r.shuffle(third)
    asked = objects[:]
    r.shuffle(asked)
    ask = (
        "For each object below, find who signed it out, the building that person works in, and the door code of that building. Each step is in a note of its own, anywhere above. "
        "One line each as `object: person, building, code`. Write `none` for a step no note gives, and for the steps after it."
    )
    return "about objects, people and buildings", [f"\n// Note: {x}.\n" for x in itertools.chain(*thirds)], ask, asked, want


KINDS = {"facts": facts, "chains": chains}


def surrounding(folder, seed, enough):
    """Whole files in a seeded order, each under its name; none so long that it fills a small prompt alone."""
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix in {".md", ".zig", ".py", ".txt"} and p.is_file())
    random.Random(seed).shuffle(files)
    out, size = [], 0
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) <= 60_000:
            out.append(f"=== {p.relative_to(folder).as_posix()} ===\n{text}\n")
            size += len(text)
        if size > enough:
            break
    return "".join(out)


def lay(kind, size, seed, encode, text):
    """The prompt's token ids: the text cut at even distances, a note in each cut, the question last."""
    about, notes, ask, asked, want = KINDS[kind](size, seed)
    clash = [x for x in want if x.lower() in text.lower()]
    assert not clash, f"the text names {clash} already"
    head = encode(HEAD.format(about))
    last = encode("\n\nThat was the last file. " + ask + "\n\n" + "\n".join("- " + x for x in asked) + TAIL)
    notes = [encode(n) for n in notes]
    body, room = encode(text), size - len(head) - len(last) - sum(map(len, notes))
    assert room >= 0, f"{size} tokens do not hold the notes and the question"
    assert room <= len(body), f"the text has {len(body)} tokens, and {room} are needed"
    ids, at = head, 0
    for i, note in enumerate(notes):
        cut = room * (2 * i + 1) // (2 * len(notes))
        ids = ids + body[at:cut] + note
        at = cut
    return {"kind": kind, "ids": ids + body[at:room] + last, "want": want}


def grade(text, want):
    """Of each object, how many steps are right before the first wrong one. Only what follows the thinking counts, and an object's last line."""
    said = {}
    for line in text.rsplit("</think>", 1)[-1].lower().splitlines():
        for x in want:
            if m := re.match(r"[^a-z]*" + re.escape(x) + r"[^a-z0-9]*:(.*)", line):
                said[x] = [re.sub(r"^(the|room) | building$", "", re.sub(r"[*`|.]", "", y).strip()) for y in m[1].split(",")]
    got = {}
    for x, steps in want.items():
        s = said.get(x, [])
        if s and s[-1] == "none":
            s = s + ["none"] * (len(steps) - len(s))
        got[x] = next((i for i, (a, b) in enumerate(zip(s, steps)) if a != b.lower()), min(len(s), len(steps)))
        if len(s) != len(steps):
            got[x] = min(got[x], len(steps) - 1)
    return got


def ask(url, prompt, most=8192, key=None):
    url, ids = url.rstrip("/"), prompt["ids"]
    auth = {"Authorization": f"Bearer {key}"} if key else {}
    with urllib.request.urlopen(urllib.request.Request(f"{url}/v1/models", headers=auth), timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    body = {"model": model, "prompt": ids, "max_tokens": most, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(f"{url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **auth})
    began, first, last, new, text, why = time.time(), 0.0, 0.0, 0, "", None
    with urllib.request.urlopen(request, timeout=6 * 3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            assert not event.get("error"), event["error"]
            new = (event.get("usage") or {}).get("completion_tokens", new)
            for choice in event.get("choices") or []:
                why = choice.get("finish_reason") or why
                if choice.get("text"):
                    last = time.time() - began
                    first = first or last
                    text += choice["text"]
    return {"size": len(ids), "text": text, "new": new, "why": why, "first_s": first, "last_s": last}


def report(prompt, answer):
    got, want = grade(answer["text"], prompt["want"]), prompt["want"]
    right = sum(got[x] == len(want[x]) for x in want)
    if answer.get("last_s", 0) > answer.get("first_s", 0) > 0:
        print(
            f"{answer['size']} tokens read in {answer['first_s']:.0f} s ({answer['size'] / answer['first_s']:.0f} tok/s), {answer['new']} written at {(answer['new'] - 1) / (answer['last_s'] - answer['first_s']):.1f} tok/s"
        )
    print(f"{right} of {len(want)} right" + ("" if answer.get("why") == "stop" else f"; the answer was cut off ({answer.get('why')})"))
    for x, n in got.items():
        if n < len(want[x]):
            print(f"   {x}: {n} of {len(want[x])} steps, the answer is {', '.join(want[x])}")
    return right


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("kind", choices=KINDS)
    b.add_argument("size", type=int)
    b.add_argument("seed")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--text", required=True)
    a = sub.add_parser("ask")
    a.add_argument("url")
    a.add_argument("prompt")
    a.add_argument("--key-file", help="the server's API_KEY_FILE, if it has one")
    g = sub.add_parser("grade")
    g.add_argument("prompt")
    g.add_argument("answer")
    for x in (a, b):
        x.add_argument("-o", "--out", required=True)
    o = p.parse_args()
    if o.command == "build":
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(o.tokenizer)
        prompt = lay(o.kind, o.size, o.seed, lambda s: t.encode(s, add_special_tokens=False).ids, surrounding(o.text, o.seed, 6 * o.size))
        Path(o.out).write_text(json.dumps(prompt), encoding="utf-8")
        print(f"{len(prompt['ids'])} tokens, {len(prompt['want'])} questions")
        return
    prompt = json.loads(Path(o.prompt).read_text(encoding="utf-8"))
    if o.command == "ask":
        answer = ask(o.url, prompt, key=Path(o.key_file).read_text(encoding="utf-8").strip() if o.key_file else None)
        Path(o.out).write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        answer = json.loads(Path(o.answer).read_text(encoding="utf-8"))
    report(prompt, answer)


if __name__ == "__main__":
    main()
