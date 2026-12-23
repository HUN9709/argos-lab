"""LAB-01 offline registry contract and competing independent clients."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier
import unittest

from argos_research_lab.registry import Registry, RegistryError


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name) / "연구 #1"
        self.db = Registry(self.workspace)
        self.spec = {"project": {"version": 1, "digest": "original"}, "seeds": [1, 2]}

    def advance(self, run, *states):
        for status in states:
            run = self.db.transition(run["id"], run["revision"], status)
        return run

    def test_registration_cancellation_and_restart(self):
        self.assertEqual([], self.db.list())
        run = self.db.register(self.spec, 2)
        self.assertRegex(run["id"], r"^[0-9a-f]{32}$")
        self.assertEqual((1, "queued", 1), (run["revision"], run["status"], run["attempt"]))
        self.spec["seeds"].append(3)
        self.assertEqual([1, 2], run["spec"]["seeds"])
        cancelled = self.advance(run, "cancelled")
        new_db = Registry(self.workspace)
        self.assertEqual(cancelled, new_db.get(run["id"]))
        self.assertEqual([cancelled], new_db.list())
        self.assertEqual(["prepared", "queued", "cancelled"], [e["status"] for e in new_db.history(run["id"])])

    def test_duplicate_pending_active_and_paused(self):
        run = self.db.register(self.spec, 3)
        reordered = {"seeds": [1, 2], "project": {"digest": "original", "version": 1}}
        for status in ("queued", "running", "pause_requested", "paused", "queued",
                       "running", "cancel_requested"):
            if run["status"] != status:
                run = self.advance(run, status)
            with self.subTest(status=status), self.assertRaises(RegistryError):
                self.db.register(reordered, 3)
        self.assertEqual(1, len(self.db.list()))

    def test_budget_is_frozen_across_failure_cancel_and_success(self):
        for n, states in enumerate((("running", "failed"), ("cancelled",), ("running", "succeeded")), 1):
            run = Registry(self.workspace).register(self.spec, 3)
            self.assertEqual(n, run["attempt"])
            final = self.advance(run, *states)
            with self.assertRaises(RegistryError):
                self.advance(final, "queued")
            with self.assertRaises(RegistryError):
                self.db.register(self.spec, 4)
        with self.assertRaises(RegistryError):
            self.db.register(self.spec, 3)
        other = self.db.register({**self.spec, "seeds": [42]}, 1)
        self.assertEqual(1, other["attempt"])

    def test_no_unregistered_skipped_or_stale_transitions(self):
        with self.assertRaises(RegistryError):
            self.db.transition("unknown", 1, "running")
        with self.assertRaises(RegistryError):
            self.db.history("unknown")
        with self.assertRaises(RegistryError):
            self.db.get("unknown")
        run = self.db.register(self.spec, 2)
        for revision, status in ((0, "running"), (True, "running"), (1, "succeeded"), (1, "bad")):
            with self.assertRaises(RegistryError):
                self.db.transition(run["id"], revision, status)
        active = self.advance(run, "running")
        with self.assertRaises(RegistryError):
            self.advance(run, "failed")
        with self.assertRaises(RegistryError):
            self.advance(active, "cancelled")
        self.assertEqual(active, self.db.get(run["id"]))

    def test_pause_resume_preserves_details_same_attempt(self):
        run = self.advance(self.db.register(self.spec, 1), "running", "pause_requested")
        checkpoint = {"resume": {"step": 37}}
        run = self.db.transition(run["id"], run["revision"], "paused", detail=checkpoint)
        self.db = Registry(self.workspace)
        self.assertEqual([], self.db.recover())
        resumed = self.advance(run, "queued", "running")
        self.assertEqual((1, checkpoint), (resumed["attempt"], resumed["detail"]))
        result = self.db.transition(run["id"], resumed["revision"], "succeeded", detail={"ok": True})
        events = self.db.history(run["id"])
        self.assertEqual(list(range(8)), [e["revision"] for e in events])
        self.assertEqual(checkpoint, events[4]["detail"])
        self.assertEqual({"ok": True}, result["detail"])

    def test_interruption_recovery_preserves_pending_and_terminal_runs(self):
        paths = [(), ("running",), ("running", "pause_requested"),
                 ("running", "pause_requested", "cancel_requested"), ("cancelled",)]
        for n, states in enumerate(paths):
            self.advance(self.db.register({"case": n}, 1), *states)
        reopened = Registry(self.workspace)
        self.assertEqual(["failed", "failed", "cancelled"], [r["status"] for r in reopened.recover()])
        self.assertEqual([], reopened.recover())
        self.assertEqual(["queued", "failed", "failed", "cancelled", "cancelled"],
                         [r["status"] for r in self.db.list()])
        with self.assertRaises(RegistryError):
            reopened.register({"case": 1}, 1)

    def test_rejects_non_json_and_invalid_budgets_without_writes(self):
        for budget in (True, 0, -1, 2.5, "2"):
            with self.assertRaises(RegistryError):
                self.db.register(self.spec, budget)
        for spec in ({}, [], {"cost": float("nan")}, {"seed": set()}, {5: 1}):
            with self.assertRaises(RegistryError):
                self.db.register(spec, 1)
        self.assertEqual([], self.db.list())
        run = self.db.register(self.spec, 1)
        with self.assertRaises(RegistryError):
            self.db.transition(run["id"], 1, "running", detail={"x": float("inf")})
        self.assertEqual([run], self.db.list())

    def _race(self, action):
        start = Barrier(2)

        def compete(_):
            registry = Registry(self.workspace)
            start.wait(timeout=10)
            try:
                action(registry)
            except RegistryError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual([False, True], pool.map(compete, range(2)))

    def test_competing_registration_and_launch(self):
        self._race(lambda r: r.register(self.spec, 3))
        run, = self.db.list()
        self._race(lambda r: r.transition(run["id"], 1, "running"))
        self.assertEqual("running", self.db.get(run["id"])["status"])
        self.assertEqual(3, len(self.db.history(run["id"])))

    def test_rejects_modified_project_fingerprint(self):
        run = self.db.register(self.spec, 2)
        with closing(sqlite3.connect(self.db.path)) as conn, conn:
            conn.execute("UPDATE lab_events SET data=replace(data, 'original', 'changed')")
        with self.assertRaises(RegistryError):
            self.advance(run, "running")
        with self.assertRaises(RegistryError):
            self.db.register(self.spec, 2)

    def test_rejects_modified_transition_and_deleted_tail(self):
        changes = ("UPDATE lab_events SET data=replace(data, 'failed', 'succeeded')",
                   "DELETE FROM lab_events WHERE seq=4", "DELETE FROM lab_events WHERE seq=2")
        for index, op in enumerate(changes):
            with self.subTest(op=op):
                workspace = self.workspace / str(index)
                self.db = Registry(workspace)
                self.advance(self.db.register(self.spec, 2), "running", "failed")
                with closing(sqlite3.connect(self.db.path)) as conn, conn:
                    conn.execute(op)
                with self.assertRaises(RegistryError):
                    Registry(workspace)

    def test_truncated_database_does_not_restore_attempt_budget(self):
        self.db.register(self.spec, 1)
        self.db.path.write_bytes(b"")
        with self.assertRaises(RegistryError):
            Registry(self.workspace)
        self.assertEqual(b"", self.db.path.read_bytes())

    def test_foreign_database_is_left_unchanged(self):
        workspace = self.workspace / "other"
        workspace.mkdir()
        path = workspace / self.db.path.name
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE foreign_data(x)")
        initial = path.read_bytes()
        with self.assertRaises(RegistryError):
            Registry(workspace)
        self.assertEqual(initial, path.read_bytes())
