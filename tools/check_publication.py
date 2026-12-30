"""What must hold before this repository is pushed: python tools/check_publication.py

Every tracked text file: no host names, private addresses, home folders, keys or addresses of people. Every page: its
relative links and their headings exist, and it has its other-language twin with the same tables. No open TODO.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = {
    "a private address": re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "a host of ours": re.compile(r"edgexpert|\bgb10-0\d", re.IGNORECASE),
    "a home folder": re.compile(r"/home/(?!you\b)\w+|C:[\\/]+Users", re.IGNORECASE),
    "an e-mail address": re.compile(r"\b[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+\.[a-z]{2,}\b", re.IGNORECASE),
    "a token": re.compile(r"\b(?:hf_|ghp_|github_pat_|sk-)[A-Za-z0-9_]{16,}"),
    "an open TODO": re.compile(r"\bTODO\b"),
}
ONE_LANGUAGE = {"CHANGELOG.md"}
ITS_OWN = {"tools/check_publication.py", "tests/test_publication.py"}  # they name what is looked for


def anchors(text):
    """The headings' anchors as GitHub makes them."""
    out = set()
    for title in re.findall(r"^#{1,6} (.+)$", re.sub(r"```.*?```", "", text, flags=re.DOTALL), re.MULTILINE):
        title = re.sub(r"\[([^]]*)\]\([^)]*\)|[`*]", lambda m: m[1] or "", title).strip().lower()
        out.add(re.sub(r"[^\w\- ]", "", title).replace(" ", "-"))
    return out


def shape(text):
    """A page's tables, as rows and columns: the two languages must agree."""
    return [line.count("|") for line in text.splitlines() if line.startswith("|")]


def check(root, names):
    found = []
    for name in names:
        path = root / name
        if path.suffix in {".npy", ".png"} or name in ITS_OWN:
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            found += [f"{name}:{number}: {what}" for what, pattern in PRIVATE.items() if pattern.search(line)]
        if path.suffix != ".md":
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z]+:", target):
                continue
            file, _, heading = target.partition("#")
            other = (path.parent / file).resolve() if file else path
            if not other.exists():
                found.append(f"{name}: no file {target}")
            elif heading and heading not in anchors(other.read_text(encoding="utf-8")):
                found.append(f"{name}: no heading {target}")
        if name in ONE_LANGUAGE:
            continue
        twin = name.replace(".ja.md", ".md") if name.endswith(".ja.md") else name.replace(".md", ".ja.md")
        if twin not in names:
            found.append(f"{name}: no {twin}")
        elif shape(text) != shape((root / twin).read_text(encoding="utf-8")):
            found.append(f"{name}: its tables have another shape than {twin}'s")
    return found


def main():
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    found = check(ROOT, [n for n in names if n])
    print("\n".join(found) if found else "nothing found")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
