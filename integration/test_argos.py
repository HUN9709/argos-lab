"""Run from an initialized ARGOS checkout with the existing app's Python environment."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

LAB = Path(__file__).resolve().parents[1]
ARGOS = LAB.parent


class ExistingApp(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.env = dict(os.environ, TEMP=temporary.name, TMP=temporary.name, TMPDIR=temporary.name)
        self.cli = ["-m", "argos_research_lab", "--workspace", self.folder / "lab"]

    def invoke(self, cwd, *args, fail=False):
        result = subprocess.run([sys.executable, "-B", *args], cwd=cwd, env=self.env,
                                capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 1 if fail else 0, result.stderr[-1000:])
        return result.stderr if fail else result.stdout

    def test_app_and_cli_exports_survive_reconciliation(self):
        app = self.folder / "app.json"
        old = self.folder / "cli.json"
        self.invoke(ARGOS, "argos_lab.py", "--scenario", "normal", "--output", old)
        self.invoke(ARGOS, "-c", """
from argos_lab import Lab
from pathlib import Path
import sys
path = Path(sys.argv[1])
db = path.with_suffix(".sqlite3")
lab = Lab(db)
lab.start("gap")
lab.close()
rid = lab.status()["report"]["run_id"]
path.write_bytes(Lab(db).export(rid))
assert Lab(db).read_summary(rid)["run_id"] == rid
""", app)
        before = [sha256(f.read_bytes()).digest() for f in (old, app)]
        one = json.loads(self.invoke(LAB, *self.cli, "reconcile", old, app))
        self.assertEqual(len(one), 2)
        self.assertTrue(all(set(r) == {"id", "digest"} for r in one))
        self.assertEqual(one, json.loads(self.invoke(LAB, *self.cli, "reconcile", old, app)))
        self.assertEqual(json.loads(self.invoke(LAB, *self.cli, "list")), [])
        for path in (old, app):
            self.invoke(ARGOS, "argos_lab.py", "--inspect", path)
        self.invoke(ARGOS, "argos_lab.py", "--verify", old)
        self.assertEqual(before, [sha256(f.read_bytes()).digest() for f in (old, app)])

    def test_parent_lease_blocks_lab_and_releases_without_losing_queue(self):
        info = next(d for d in json.loads(self.invoke(LAB, *self.cli, "projects")) if d["id"] == "basic")
        self.invoke(LAB, *self.cli, "trust", "basic", "--digest", info["digest"])
        job = json.loads(self.invoke(LAB, *self.cli, "register", "basic"))
        command = [*self.cli, "run", job["id"], "--revision", "1"]
        self.invoke(ARGOS, "-c", """
from app.argos_research_lock import research_lease
import json, subprocess, sys
with research_lease():
    r = subprocess.run([sys.executable, "-B", *sys.argv[2:]], cwd=sys.argv[1], capture_output=True)
    assert r.returncode == 1 and "다른 연구" in json.loads(r.stderr)["error"]
""", LAB, *command)
        self.assertEqual(json.loads(self.invoke(LAB, *command))["status"], "succeeded")
