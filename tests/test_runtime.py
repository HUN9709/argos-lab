"""End-to-end scenarios. Every cli() call starts a fresh Python process."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from argos_research_lab import projects
from argos_research_lab.lease import research_lease
from argos_research_lab.runtime import TaskManager
from argos_research_lab.runner import invoke, WorkerError

ROOT = Path(__file__).resolve().parents[1]


def sources():
    return {p: sha256(p.read_bytes()).hexdigest() for p in (ROOT / "argos_research_lab").glob("*.py")}


class LabTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "실험 기록"
        self.p = self.root / "projects"
        shutil.copytree(ROOT / "projects" / "basic", self.p / "basic")
        self.src = self.p / "basic" / "algorithm.py"
        temp_patch = patch.object(tempfile, "tempdir", str(self.root))
        temp_patch.start()
        self.addCleanup(temp_patch.stop)
        self.env = dict(os.environ, TMP=str(self.root), TEMP=str(self.root), TMPDIR=str(self.root))
        self.cmd = [sys.executable, "-B", "-m", "argos_research_lab",
                    "--workspace", str(self.workspace), "--projects", str(self.p)]

    def cli(self, *args, error=False):
        r = subprocess.run(self.cmd + list(map(str, args)), cwd=ROOT, capture_output=True,
                           timeout=30, env=self.env)
        self.assertEqual(r.returncode, int(error), r.stderr)
        return json.loads(r.stderr if error else r.stdout)

    def prepare(self, **kwargs):
        self.m = TaskManager(self.workspace, self.p)
        projects.trust(self.workspace, self.p, "basic", projects.describe(self.p, "basic")["digest"])
        return self.m.register("basic", **kwargs)["id"]

    def test_empty_profile_cancel_and_attempt_survive_process_exit(self):
        self.assertEqual(self.cli("list"), [])
        info, = self.cli("projects")
        self.cli("register", "basic", error=True)
        self.cli("trust", "basic", "--digest", info["digest"])
        rid = self.cli("register", "basic", "--budget", 2)["id"]
        self.cli("run", "0" * 32, "--revision", 1, error=True)
        self.cli("register", "basic", "--budget", 2, error=True)
        self.cli("cancel", rid, "--revision", 0, error=True)
        self.cli("cancel", rid, "--revision", 1)
        self.assertEqual(self.cli("show", rid)["status"], "cancelled")
        self.assertEqual(self.cli("register", "basic", "--budget", 2)["attempt"], 2)
        self.assertEqual([e["status"] for e in self.cli("history", rid)], ["prepared", "queued", "cancelled"])

    def test_a_then_b_only_copy_folder_restart_and_compare(self):
        original = sources()
        runs = []
        for pid in ("basic", "alternate"):
            if runs:
                shutil.copytree(ROOT / "examples" / pid, self.p / pid)
            info = next(p for p in self.cli("projects") if p["id"] == pid)
            self.cli("trust", pid, "--digest", info["digest"])
            reg = self.cli("register", pid)
            rid = reg["id"]
            result = self.cli("run", rid, "--revision", 1)
            self.assertEqual(result["status"], "succeeded")
            detail = result["detail"]
            self.assertEqual(detail["metrics"]["changed_weights"], 12)
            self.assertNotEqual(detail["initial"], detail["learned"])
            self.assertEqual(detail, self.cli("show", rid)["detail"])
            replay = self.cli("replay", rid)
            self.assertEqual(len(replay["decisions"]), 16)
            self.assertEqual(self.cli("infer", rid, "--step", 7), replay["decisions"][7])
            self.assertEqual(replay["baseline"]["return_pct"], 2.045)
            runs.append(rid)
        self.assertNotEqual(*runs)
        results = self.cli("compare", *runs)["results"]
        self.assertEqual([row["id"] for row in results], runs)
        self.assertEqual([row["excess_pct"] for row in results], [-0.575, -2.005])
        self.assertEqual(sources(), original)
        self.assertEqual(len(list((self.workspace / "artifacts").glob("*.policy.json"))), 2)

    def test_pause_resume_and_uninterrupted_match(self):
        first = self.prepare()
        paused = self.cli("run", first, "--revision", 1, "--pause-after", 7)
        self.assertEqual((paused["status"], paused["detail"]["done"]), ("paused", 7))
        self.cli("resume", first, "--revision", 2, error=True)
        self.cli("replay", first, error=True)
        resumed = self.cli("resume", first, "--revision", paused["revision"])
        second = self.m.register("basic")
        normal = self.m.run(second["id"], 1)
        self.assertEqual(resumed["attempt"], 1)
        for key in ("learned", "replay", "metrics"):
            self.assertEqual(resumed["detail"][key], normal["detail"][key])
        self.assertFalse(list((self.workspace / "artifacts").glob("*.checkpoint.json")))

    def test_corrupted_checkpoint_fails_closed_and_retains_attempt(self):
        rid = self.prepare()
        paused = self.m.run(rid, 1, pause_after=2)
        (self.workspace / "artifacts" / f"{rid}.checkpoint.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.m.run(rid, paused["revision"], resume=True)
        self.assertEqual(self.cli("show", rid)["status"], "failed")
        self.assertEqual(self.m.register("basic")["attempt"], 2)

    def test_tampered_policy_blocks_replay_and_inference(self):
        rid = self.prepare()
        self.m.run(rid, 1)
        artifact = self.workspace / "artifacts" / f"{rid}.policy.json"
        artifact.write_bytes(artifact.read_bytes() + b" ")
        for step in (None, 0):
            with self.assertRaises(ValueError):
                self.m.evaluate(rid, step)

    def test_source_change_even_after_reapproval_blocks_old_run(self):
        rid = self.prepare()
        self.src.write_bytes(self.src.read_bytes() + b"\n# new\n")
        with self.assertRaises(ValueError):
            self.m.register("basic")
        projects.trust(self.workspace, self.p, "basic", projects.describe(self.p, "basic")["digest"])
        with self.assertRaises(ValueError):
            self.m.run(rid, 1)
        self.assertEqual(self.m.registry.get(rid)["status"], "failed")

    def test_incompatible_comparison_and_invalid_setup(self):
        rid = self.prepare()
        for rev in (True, 1.0):
            with self.assertRaises(ValueError):
                self.m.run(rid, rev)
        for kw in (dict(cost_bps=-1), dict(epochs=0), dict(seed=True)):
            with self.assertRaises(ValueError):
                self.m.register("basic", **kw)
        other = self.m.register("basic", cost_bps=15)
        with self.assertRaisesRegex(ValueError, "조건"):
            self.m.compare([rid, other["id"]])

    def test_pause_at_last_epoch(self):
        rid = self.prepare(epochs=2)
        paused = self.m.run(rid, 1, pause_after=2)
        self.assertEqual(paused["status"], "paused")
        result = self.m.run(rid, paused["revision"], resume=True)
        self.assertEqual(result["detail"]["metrics"]["steps"], 62)

    def test_busy_registration_and_orphan_recovery(self):
        rid = self.prepare()
        with research_lease():
            self.cli("run", rid, "--revision", 1, error=True)
            self.m.registry.transition(rid, 1, "running")
            self.assertEqual(self.cli("show", rid)["status"], "running")
        self.assertEqual(self.cli("show", rid)["status"], "failed")
        self.assertEqual(self.m.register("basic")["attempt"], 2)

    def test_workspace_owner_survives_clients_with_different_temp_folders(self):
        rid = self.prepare()
        with research_lease(self.workspace / "worker.lock"):
            self.m.registry.transition(rid, 1, "running")
            self.assertEqual(self.cli("show", rid)["status"], "running")
        self.assertEqual(self.cli("show", rid)["status"], "failed")

    def test_no_keys_profile_or_operations_io_in_child(self):
        sentinel = self.root / "operations.sqlite3"
        sentinel.write_bytes(b"unchanged")
        self.src.write_bytes(self.src.read_bytes() + (
            "\nimport os, sqlite3, socket\n"
            "assert 'BROKER_TEST_KEY' not in os.environ and 'PYTHONPATH' not in os.environ\n"
            f"target = {str(sentinel)!r}\n"
            "for operation in (lambda: open(target,'wb'), lambda: open(target,'rb'), "
            "lambda: sqlite3.connect(target), lambda: socket.socket()):\n"
            "    try: operation()\n"
            "    except PermissionError: pass\n"
            "    else: raise AssertionError('not blocked')\n"
        ).encode())
        rid = self.prepare()
        with patch.dict(os.environ, BROKER_TEST_KEY="fake-value", PYTHONPATH="account"):
            self.assertEqual(self.m.run(rid, 1)["status"], "succeeded")
        self.assertEqual(sentinel.read_bytes(), b"unchanged")

    def test_worker_timeout_and_untrusted_failure_no_output(self):
        self.src.write_bytes(self.src.read_bytes() + b"\nwhile True: pass\n")
        info = projects.describe(self.p, "basic")
        with self.assertRaises(WorkerError):
            invoke(projects.verified_sources(self.p, info), {"project": info}, timeout=0.5)
        self.src.write_bytes(self.src.read_bytes().replace(b"while True: pass", b"raise RuntimeError('dummy-private')"))
        rid = self.prepare()
        error = self.cli("run", rid, "--revision", 1, error=True)
        self.assertNotIn("dummy-private", str(error))
        self.assertEqual(self.m.registry.get(rid)["status"], "failed")

    def test_live_pause_then_cancel(self):
        self.src.write_bytes(self.src.read_bytes() + b"\nimport time\ntime.sleep(1)\n")
        rid = self.prepare()
        for cmd, action, final in [("run", "pause", "paused"), ("resume", "cancel", "cancelled")]:
            revision = self.m.registry.get(rid)["revision"]
            with subprocess.Popen(self.cmd + [cmd, rid, "--revision", str(revision)], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env) as p:
                try:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        job = self.m.registry.get(rid)
                        if job["status"] == "running" or p.poll() is not None:
                            break
                        time.sleep(.02)
                    self.assertEqual(job["status"], "running")
                    self.m.request(rid, job["revision"], action)
                    out, err = p.communicate(timeout=10)
                    self.assertEqual(p.returncode, 0, err)
                    self.assertEqual(json.loads(out)["status"], final)
                finally:
                    if p.poll() is None:
                        p.kill()
        self.assertFalse(list((self.workspace / "artifacts").glob("*.json")))
