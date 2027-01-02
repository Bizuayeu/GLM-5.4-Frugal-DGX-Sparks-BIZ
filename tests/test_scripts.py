"""serve.sh and cluster.sh with three folders for the machines and a small program for the engine. Needs Linux and bash; no GPU, no ssh."""

import os
import shutil
import signal
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = """#!/usr/bin/env python3
import http.server, os, sys, time
a = sys.argv
print("engine", " ".join(a[1:]), flush=True)
print("env", os.environ.get("TF_GLM_KV4"), os.environ.get("NCCL_SOCKET_IFNAME"), os.environ.get("NCCL_IB_SUBNET_AWARE_ROUTING"), flush=True)
if os.path.exists("refuse"):
    sys.exit("error: OutOfMemory")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(401 if "--api-key-file" in a and self.path != "/health" else 200)
        self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
if a[a.index("--rank") + 1] == "0":
    http.server.HTTPServer((a[a.index("--host") + 1], int(a[a.index("--port") + 1])), H).serve_forever()
time.sleep(600)
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(shutil.which("bash") and os.name == "posix", "needs bash on Linux")
class Scripts(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.port = free_port()
        self.site = "\n".join(
            [
                'HOSTS="h0 h1 h2"',
                "CHECKOUT=repo",
                f"CHECKPOINT={self.dir}/weights",
                f"DRAFTER={self.dir}/drafter",
                "MASTER=192.0.2.10",
                "NCCL_SOCKET_IFNAME==fabric0",
                "NCCL_IB_HCA==rocep1s0f0:1",
                f"PORT={self.port}",
                "NO_SCOPE=1",
                "TICK=0.1",
                f"MEMINFO={self.dir}/meminfo",
            ]
        )
        (self.dir / "meminfo").write_text("MemTotal: 1 kB\nMemAvailable: 125829120 kB\n")
        for name in ("weights", "drafter"):
            (self.dir / name).mkdir()
            (self.dir / name / "config.json").write_text("{}")
        for layer in range(3, 79):
            (self.dir / "weights" / f"moe_L{layer:02d}.tffp6").touch()
        for h in ("h0", "h1", "h2"):
            repo = self.dir / h / "repo"
            for d in ("scripts", "config"):
                shutil.copytree(ROOT / d, repo / d)
            (repo / "state" / "engine").mkdir(parents=True)
            engine = repo / "state" / "engine" / "tensorfold-native"
            engine.write_text(ENGINE)
            engine.chmod(0o755)
            (repo / "state" / "engine" / "libnccl.so.2").write_text("NCCL_IB_SUBNET_AWARE_ROUTING")
            (repo / "state" / "site.env").write_text(self.site + "\n")
            key = repo / "state" / "rank.key"
            key.write_text("k" * 44)
            key.chmod(0o600)
        bin_ = self.dir / "bin"
        bin_.mkdir()
        # "ssh HOST COMMAND": the command in the host's folder; pgrep and pkill see that folder's processes alone
        (bin_ / "fakessh").write_text(f'#!/usr/bin/env bash\ncd {self.dir}/"$1" && shift && exec bash -c "$*"\n')
        (bin_ / "nvidia-smi").write_text("#!/usr/bin/env bash\n")
        for tool in ("pgrep", "pkill"):
            (bin_ / tool).write_text(FILTER.format(tool=tool))
        for f in bin_.iterdir():
            f.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "SSH": "fakessh", "NAP": "0.2", "TICK": "0.1", "START_S": "20", "NEED_GIB": "1"}
        self.addCleanup(self.end)

    def end(self):
        for p in processes(self.dir):
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def repo(self, h="h0"):
        return self.dir / h / "repo"

    def serve(self, *args, h="h0", **kw):
        return subprocess.run(["bash", "scripts/serve.sh", *args], check=False, cwd=self.repo(h), env=self.env, capture_output=True, text=True, timeout=30, **kw)

    def cluster(self, command):
        return subprocess.run(["bash", "scripts/cluster.sh", "state/site.env", command], check=False, cwd=self.repo(), env=self.env, capture_output=True, text=True, timeout=90)

    def edit(self, old, new, h="h0"):
        f = self.repo(h) / "state" / "site.env"
        text = f.read_text()
        self.assertIn(old, text)
        f.write_text(text.replace(old, new))

    def test_refusals(self):
        def refused(why, *args, h="h0"):
            r = self.serve(*(args or ("0", "state/site.env")), h=h)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn(why, r.stderr)

        refused("usage", "0")
        refused("RANK is 0, 1 or 2", "3", "state/site.env")
        refused("no site file", "0", "state/none.env")
        self.edit("PORT=", "TF_GLM_COPIES=yes\nPORT=")
        refused("TF_GLM_COPIES is 1 or 0, not 'yes'")
        self.edit("TF_GLM_COPIES=yes", "TF_ROCE=")
        refused("TF_ROCE is 1 or 0, not ''")
        self.edit("TF_ROCE=", "TF_ROCE=1")
        self.edit("MASTER=192.0.2.10", "MASTER=")
        refused("MASTER has no value")
        (self.repo("h1") / "state" / "rank.key").chmod(0o640)
        refused("other users can read", h="h1")
        (self.repo("h2") / "state" / "engine" / "libnccl.so.2").write_text("2.29")
        refused("older than NCCL 2.30.7", h="h2")
        (self.repo("h2") / "state" / "engine" / "libnccl.so.2").write_text("NCCL_IB_SUBNET_AWARE_ROUTING")
        (self.dir / "weights" / "moe_L30.tffp6").unlink()
        refused("75 expert files, not 76", h="h2")

    def test_the_engine_gets_the_recipe(self):
        self.edit("PORT=", "TF_GLM_COPIES=1\nPORT=")
        p = subprocess.Popen(["bash", "scripts/serve.sh", "1", "state/site.env", "--temperature", "0"], cwd=self.repo(), env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = [p.stdout.readline() for _ in range(3)]
        p.send_signal(signal.SIGTERM)
        rest, _ = p.communicate(timeout=20)
        self.assertIn("rank 1 of 3, master 192.0.2.10, context 1048576", lines[0])
        for part in (
            "--tp 3 --rank 1 --master 192.0.2.10 --master-port 29583",
            "--context 1048576 --parallel 1 --max-tokens 32768 --prompt-cache-gib 0.5",
            "--drafter-bits 4",
            "--reasoning-effort high",
            "--temperature 0",
        ):
            self.assertIn(part, lines[1])
        self.assertNotIn("--no-drafts", lines[1])
        self.assertEqual(lines[2].split(), ["env", "tfq4.5", "=fabric0", "1"])
        self.assertIn("rank 1 ended", rest)

    def test_drafts_off_and_no_effort_named(self):
        self.edit("PORT=", "DRAFTS=0\nREASONING_EFFORT=\nPORT=")
        (self.repo() / "refuse").touch()
        out = self.serve("1", "state/site.env").stdout
        self.assertIn("drafts off", out)
        self.assertIn("--no-drafts", out)
        self.assertNotIn("--drafter", out)
        self.assertNotIn("--reasoning-effort", out)

    def test_one_conversation_while_the_rows_are_divided(self):
        (self.repo() / "refuse").touch()
        self.edit("PORT=", "PARALLEL=2\nPORT=")
        r = self.serve("0", "state/site.env")
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("PARALLEL is 1 while TF_GLM_KV_RANKS=1, not '2'", r.stderr)
        self.edit("PARALLEL=2", "PARALLEL=2\nTF_GLM_KV_RANKS=0")
        self.assertIn("--parallel 2", self.serve("0", "state/site.env").stdout)
        r = self.serve("0", "state/site.env", "--parallel", "4")
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("not --parallel", r.stderr)

    def test_the_guard_stops_its_own_engine(self):
        p = subprocess.Popen(["bash", "scripts/serve.sh", "2", "state/site.env"], cwd=self.repo(), env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(3):
            p.stdout.readline()
        (self.dir / "meminfo").write_text("MemAvailable: 2097152 kB\n")
        out, _ = p.communicate(timeout=20)
        self.assertEqual(p.returncode, 3, out)
        self.assertIn("2 GiB available, below 3: stopping the engine", out)

    def test_start_status_stop(self):
        r = self.cluster("start")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"http://127.0.0.1:{self.port}/v1 on h0", r.stdout)
        r = self.cluster("status")
        self.assertEqual((r.returncode, r.stdout.count("1 rank(s) running")), (0, 3), r.stdout)
        r = self.cluster("stop")
        self.assertEqual((r.returncode, r.stdout.count(": stopped\n")), (0, 3), r.stdout + r.stderr)
        self.assertEqual(self.cluster("status").returncode, 1)

    def test_beyond_loopback_with_a_key(self):
        for h in ("h0", "h1", "h2"):
            self.edit("PORT=", f"HOST=127.0.0.2\nAPI_KEY_FILE={self.dir}/h0/api.key\nPORT=", h)
        self.env["HOST"] = "some-shells-export-this"
        key = self.dir / "h0" / "api.key"
        self.assertIn("no API key at", self.serve("0", "state/site.env").stderr)
        key.write_text("k\n")
        key.chmod(0o644)
        self.assertIn("other users can read", self.serve("0", "state/site.env").stderr)
        key.chmod(0o600)
        r = self.cluster("start")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"http://127.0.0.2:{self.port}/v1 on h0", r.stdout)
        self.assertIn("rank 0 answers", self.cluster("status").stdout)

    def test_a_rank_that_dies_ends_the_start(self):
        (self.repo("h2") / "refuse").touch()
        r = self.cluster("start")
        self.assertEqual(r.returncode, 1)
        self.assertIn("rank 2 h2 is gone", r.stdout)
        self.assertIn("OutOfMemory", r.stdout)

    def test_check_names_what_differs(self):
        self.assertEqual(self.cluster("check").returncode, 0)
        with (self.repo("h1") / "config" / "tp3.env").open("a") as f:
            f.write("TF_GLM_KV_RANKS=0\n")
        r = self.cluster("check")
        self.assertEqual(r.returncode, 1)
        self.assertIn("rank 1 h1 differs from rank 0", r.stdout)
        self.assertIn("config/tp3.env", r.stdout)
        (self.repo("h2") / "state" / "rank.key").write_text("x" * 44)
        out = self.cluster("check").stdout  # a machine that differs does not end the look at the others
        self.assertIn("rank 1 h1: ", out)
        self.assertIn("rank 2 h2 differs from rank 0", out)
        self.assertIn("state/rank.key", out)
        self.env["NEED_GIB"] = "9999"
        self.assertIn("a start needs 9999 GiB available", self.cluster("start").stdout)

    def test_a_shorter_context_needs_less(self):
        del self.env["NEED_GIB"]
        awk = self.dir / "bin" / "awk"  # check's own reading of /proc/meminfo: 1 GiB
        awk.write_text("#!/usr/bin/env bash\necho 1\n")
        awk.chmod(0o755)
        self.assertIn("a start needs 116 GiB available", self.cluster("check").stdout)
        self.edit("PORT=", "CONTEXT=100000\nPORT=")
        self.assertIn("a start needs 107 GiB available", self.cluster("check").stdout)


# pgrep and pkill over the processes whose working folder is this host's: three machines on one
FILTER = """#!/usr/bin/env python3
import os, re, signal, sys
args = sys.argv[1:]; pattern = args[-1]; here = os.getcwd(); hits = []
for p in filter(str.isdigit, os.listdir("/proc")):
    try:
        if os.readlink(f"/proc/{{p}}/cwd") == here and re.search(pattern, open(f"/proc/{{p}}/cmdline").read().replace("\\0", " ")) and int(p) != os.getpid(): hits.append(int(p))
    except OSError: pass
if "{tool}" == "pkill":
    for p in hits: os.kill(p, signal.SIGTERM)
elif "-of" in args and hits: print(min(hits))
sys.exit(0 if hits else 1)
"""


def processes(folder):
    out = []
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink(f"/proc/{p}/cwd").startswith(str(folder)):
                out.append(int(p))
        except OSError:
            pass
    return out


if __name__ == "__main__":
    unittest.main()
