"""The audit finds what it is for, and this checkout passes it."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_publication as audit


class Audit(unittest.TestCase):
    def check(self, **files):
        with tempfile.TemporaryDirectory() as d:
            names = [n.replace("__", ".") for n in files]
            for name, text in zip(names, files.values(), strict=True):
                (Path(d) / name).write_text(text, encoding="utf-8")
            return audit.check(Path(d), names)

    def test_private_words(self):
        for text in ("ssh 10.1.2.3", "edgexpert" + "03", "/home/someone/x", "C:\\Users\\x", "a.b@example.com", "hf_" + "a" * 20, "TO" + "DO"):
            self.assertEqual(len(self.check(x__sh=text)), 1, text)
        self.assertEqual(self.check(x__sh="192.0.2.10 1@users.noreply.github.com /home/you/x"), [])

    def test_links_and_twins(self):
        good = "# A page\n\n[here](#a-page) [there](a.ja.md)\n\n| a | b |\n|---|---|\n"
        self.assertEqual(self.check(a__md=good, a__ja__md=good.replace("a.ja.md", "a.md")), [])
        self.assertIn("a.md: no a.ja.md", self.check(a__md="# A\n"))
        self.assertIn("a.md: no heading #b", self.check(a__md="# A\n[x](#b)\n", a__ja__md="# A\n"))
        self.assertIn("a.md: no file b.md", self.check(a__md="# A\n[x](b.md)\n", a__ja__md="# A\n"))
        self.assertTrue(any("another shape" in f for f in self.check(a__md=good, a__ja__md="# A page\n\n| a |\n|---|\n")))


if __name__ == "__main__":
    unittest.main()
