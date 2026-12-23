"""Real subprocess interruption with only throwaway Lab data."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from argos_research_lab.artifacts import Artifacts, digest
from argos_research_lab.registry import Registry
from argos_research_lab.storage import Storage, StorageError


_CANARY = "TEMPORARY_40403_938241"
_INPUT = [{"ts": 2, "symbol": _CANARY, "close": 912387445}]
_ORIGINAL = [{"ts": 1, "symbol": "HELD", "close": 1}]


def interrupted_worker(path, cached):
    root = Path(path)
    store = Storage(root)
    registry = Registry(root)
    with store.open(cached), store.temporary(_INPUT) as ref, store.open(ref) as rows:
        job = registry.register({"data": digest(rows)}, 1)
        registry.transition(job["id"], job["revision"], "running")
        (root.parent / "ready").touch()
        sys.stdin.read()  # the parent kills this worker inside both contexts


class StorageRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "lab"
        self.store = Storage(self.root)
        self.store.configure(free_bytes=0)
        self.old = self.store.save(_ORIGINAL)

    def assert_clean(self):
        reopened = Storage(self.root)
        with reopened.open(self.old) as data:
            self.assertEqual(_ORIGINAL, data)
        runs = Registry(self.root).list()
        exported = json.dumps([reopened.info(), runs])
        self.assertNotIn(_CANARY, exported)
        self.assertNotIn("912387445", exported)
        for p in self.root.rglob("*"):
            if p.is_file():
                self.assertNotIn(_CANARY.encode(), p.read_bytes())
                self.assertNotIn(b"912387445", p.read_bytes())
                self.assertNotIn(p.suffix, (".lease", ".tmp"))
        return runs

    def test_complete_or_cancel_clears_buffers_without_replacing_same_saved_rows(self):
        registry = Registry(self.root)
        for status in ("succeeded", "cancelled"):
            with self.store.temporary(_INPUT) as ref, self.store.open(ref) as rows:
                job = registry.register({"data": digest(rows)}, 2)
                rid = job["id"]
                registry.transition(rid, 1, "running")
                if status == "cancelled":
                    registry.transition(rid, 2, "cancel_requested")
                    registry.transition(rid, 3, "cancelled")
                else:
                    registry.transition(rid, 2, "succeeded")
            self.assertEqual([], rows)
            with self.assertRaises(StorageError), self.store.open(ref):
                self.fail("expired temporary input was reopened")
        with self.store.temporary(_ORIGINAL) as temp, self.store.open(temp) as rows:
            self.assertEqual(_ORIGINAL, rows)
        self.assertEqual(["succeeded", "cancelled"], [r["status"] for r in self.assert_clean()])

    def test_exception_and_manual_close_leave_disk_byte_identical(self):
        def snapshot():
            return {p.name: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        before = snapshot()
        with self.assertRaises(ArithmeticError), self.store.temporary(_INPUT) as ref:
            with self.store.open(ref) as rows:
                self.assertEqual(_INPUT, rows)
                self.assertEqual(before, snapshot())
                raise ArithmeticError
        self.assertEqual([], rows)
        direct = self.store.save(_INPUT, mode="temporary")
        self.store.close()
        for item in (direct, ref):
            with self.assertRaises(StorageError), self.store.open(item):
                self.fail("expired temporary input was reopened")
        self.assertEqual(before, snapshot())

    def test_killed_reader_releases_cache_and_recovery_records_only_failure_and_fingerprint(self):
        self.store.configure(max_bytes=self.store.info()["bytes"])
        ready = self.root.parent / "ready"
        cmd = [sys.executable, "-B", "-c", "import sys; sys.path.insert(0,'tests'); "
               "from test_storage_recovery import interrupted_worker; interrupted_worker(*sys.argv[1:])",
               str(self.root), self.old]
        with subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1],
                              stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                deadline = time.monotonic() + 15
                while not ready.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        self.fail(proc.stderr.read().decode(errors="replace"))
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                self.assertTrue(self.store.info()["items"][0]["active"])
                with self.assertRaises(StorageError):
                    self.store.save([{**_ORIGINAL[0], "ts": 9}])
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=10)
        self.assertNotEqual(0, proc.returncode)
        registry = Registry(self.root)
        self.assertEqual(["failed"], [r["status"] for r in registry.recover()])
        run, = self.assert_clean()
        self.assertEqual({"data": digest(_INPUT)}, run["spec"])
        self.assertEqual({"reason": "worker_interrupted"}, run["detail"])
        self.assertFalse(self.store.info()["items"][0]["active"])
        self.store.save([{**_ORIGINAL[0], "ts": 9}])
        with self.assertRaises(StorageError), self.store.open(self.old):
            self.fail("oldest cache was not released after worker death")

    def test_in_use_policy_file_is_outside_cache_rotation(self):
        artifacts = Artifacts(self.root)
        job = Registry(self.root).register({"data": digest(_ORIGINAL)}, 1)
        payload = {"weights": [0.75, -0.25]}
        job["detail"]["policy"] = artifacts.save(job, "policy", payload)
        self.store.configure(max_bytes=self.store.info()["bytes"])
        self.store.save([{**_ORIGINAL[0], "ts": 3}])
        self.assertEqual(payload, artifacts.load(job, "policy"))
