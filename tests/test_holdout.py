"""LAB-06. Separate local clients, interruption and market-day reimport tests."""

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from argos_research_lab.holdout import Holdouts
from argos_research_lab.registry import Registry


_WORKER = """
import sys
from pathlib import Path
from argos_research_lab.holdout import Holdouts

directory, rid, name = sys.argv[1:]
client = Holdouts(Path(directory))
if name != "interrupt":
    (Path(directory) / (name + ".ready")).touch()
    sys.stdin.readline()
try:
    receipt = client.claim("KR", ["2025-04-17", "2025-04-18"], rid)
except ValueError:
    print("blocked")
else:
    if name == "interrupt":
        (Path(directory) / "opened").touch()
        sys.stdin.readline()
    print("opened")
"""


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = Registry(self.root)
        self.client = Holdouts(self.root)
        self.spans = {"train": {"start": "2025-04-01", "end": "2025-04-07"},
                      "validation": {"start": "2025-04-08", "end": "2025-04-10"},
                      "test": {"start": "2025-04-11", "end": "2025-04-30"}}
        self.rid = self.train()

    def train(self, *, market="KR", status="succeeded", spans=None, **options):
        spec = dict(recipe="portfolio.v1", market=market, spans=spans or self.spans,
                    seed=len(self.registry.list()), **options)
        rid = self.registry.register(spec, 1)["id"]
        self.registry.transition(rid, 1, "running")
        self.registry.transition(rid, 2, status)
        return rid

    def test_new_test_days_consumed_once_across_reimports_and_identical_markets(self):
        receipt = self.client.claim("KR", ["2025-04-14", "2025-04-11", "2025-04-11"], self.rid)
        self.assertEqual(["2025-04-11", "2025-04-14"], receipt["days"])
        self.assertEqual("consumed", receipt["state"])
        self.assertEqual("exploration", receipt["scope"])
        imported = self.train(data="renamed-file", selection={"decision": "1h", "symbols": ["OTHER"]})
        with self.assertRaises(ValueError):
            Holdouts(self.root).claim("KR", ["2025-04-14", "2025-04-15"], imported)
        self.client.claim("KR", ["2025-04-15"], imported)
        self.client.claim("US", ["2025-04-14"], self.train(market="US"))
        self.assertEqual(3, len(self.client.list()))

    def test_unregistered_failed_wrong_market_and_malformed_days(self):
        failed = self.train(status="failed")
        for market, dates, rid in (
            ("KR", ["2025-04-11"], failed), ("KR", ["2025-04-11"], "missing"),
            ("US", ["2025-04-11"], self.rid), ("kr", ["2025-04-11"], self.rid),
            ("KR", [], self.rid), ("KR", ["2025-02-30"], self.rid),
            ("KR", "2025-04-11", self.rid), ("KR", ["2025-4-11"], self.rid),
        ):
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                self.client.claim(market, dates, rid)
        self.assertEqual([], self.client.list())

    def test_failed_train_validation_and_exploration_block_reopening(self):
        self.train(status="failed", spans={"train": {"start": "2025-04-11", "end": "2025-04-14"},
                                           "validation": {"start": "2025-04-15", "end": "2025-04-16"}})
        self.client.observe("KR", ["2025-04-17"], self.rid, purpose="walkforward")
        for n in (1, 8, 10, 11, 14, 15, 16, 17):
            with self.subTest(day=n), self.assertRaises(ValueError):
                self.client.claim("KR", [f"2025-04-{n:02}"], self.rid)
        with self.assertRaises(ValueError):
            self.client.claim("KR", ["2024-11-01"], self.rid)
        self.client.claim("KR", ["2025-04-18"], self.rid)
        observed = self.client.observe("KR", ["2025-04-18"], self.rid, purpose="train")
        self.assertEqual("exploration", observed["scope"])

    def test_utc_seconds_use_market_day_even_after_us_dst(self):
        # 00:30 UTC is still the previous local date in the US.
        ts = int(datetime.fromisoformat("2025-04-18T00:30:00+00:00").timestamp())
        us = self.train(market="US")
        self.train(market="US", spans={"validation": {"start": ts, "end": ts}})
        with self.assertRaises(ValueError):
            self.client.claim("US", ["2025-04-17"], us)
        self.client.claim("US", ["2025-04-18"], us)
        self.client.claim("KR", ["2025-04-17"], self.rid)

    def test_legacy_selection_and_unknown_history_are_not_treated_as_fresh_data(self):
        self.registry.register({"selection": {"market": "KR"},
                                "spans": {"train": {"start": "2025-04-16", "end": "2025-04-16"}}}, 1)
        self.registry.register({"spans": {"train": {"start": "2025-04-17", "end": "2025-04-17"}}}, 1)
        us = self.train(market="US")
        with self.assertRaises(ValueError):
            self.client.claim("KR", ["2025-04-16"], self.rid)
        with self.assertRaises(ValueError):
            self.client.claim("US", ["2025-04-17"], us)
        receipt = self.client.claim("US", ["2025-04-16"], us)
        self.assertEqual("exploration", receipt["scope"])

    def test_result_sealed_once_reproduction_is_separate_and_checked(self):
        claim = self.client.claim("KR", ["2025-04-11"], self.rid)
        with self.assertRaises(ValueError):
            self.client.reproduce(claim["id"], self.rid, "a" * 64)
        with self.assertRaises(ValueError):
            self.client.seal_result(dict(claim, days=["2025-04-14"]), "a" * 64)
        with self.assertRaises(ValueError):
            self.client.seal_result(claim, "not-a-sha256")
        sealed = self.client.seal_result(claim, "a" * 64)
        with self.assertRaises(ValueError):
            self.client.seal_result(claim, "a" * 64)
        with self.assertRaises(ValueError):
            self.client.reproduce(claim["id"], self.train(), "a" * 64)
        with self.assertRaises(ValueError):
            self.client.reproduce(claim["id"], self.rid, "b" * 64)
        verified = self.client.reproduce(claim["id"], self.rid, "a" * 64)
        self.assertNotEqual(sealed["id"], verified["id"])
        self.assertEqual(sealed["id"], verified["source_id"])
        self.assertEqual([sealed, verified], Holdouts(self.root).list())

    def launch(self, name):
        process = self.enterContext(subprocess.Popen(
            [sys.executable, "-B", "-c", _WORKER, str(self.root), self.rid, name],
            cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        return process

    def test_two_processes_only_one_claims_both_dates(self):
        children = [self.launch(label) for label in ("app", "cli")]
        deadline = time.monotonic() + 15
        while len(list(self.root.glob("*.ready"))) < 2 and time.monotonic() < deadline:
            for process in children:
                if process.poll() is not None:
                    self.fail(process.stderr.read().decode(errors="replace"))
            time.sleep(.01)
        self.assertEqual(2, len(list(self.root.glob("*.ready"))))
        for process in children:
            process.stdin.write(b"claim\n")
            process.stdin.flush()
        outcomes = []
        for process in children:
            out, err = process.communicate(timeout=15)
            self.assertEqual(0, process.returncode, err)
            outcomes.append(out.strip())
        self.assertCountEqual(outcomes, [b"blocked", b"opened"])
        opened, = self.client.list()
        self.assertEqual("consumed", opened["state"])

    def test_kill_after_opening_cannot_restore_the_period(self):
        process = self.launch("interrupt")
        ready = self.root / "opened"
        deadline = time.monotonic() + 15
        while not ready.exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                self.fail(process.stderr.read().decode(errors="replace"))
            time.sleep(.01)
        self.assertTrue(ready.exists())
        process.kill()
        process.wait(timeout=10)
        client = Holdouts(self.root)
        receipt, = client.list()
        self.assertEqual("consumed", receipt["state"])
        for date in receipt["days"]:
            with self.assertRaises(ValueError):
                client.claim("KR", [date], self.rid)
        with self.assertRaises(ValueError):
            client.reproduce(receipt["id"], self.rid, "a" * 64)

    def test_damaged_or_truncated_history_fails_closed(self):
        self.client.claim("KR", ["2025-04-11"], self.rid)
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            db.execute("UPDATE lab_holdouts SET body=replace(body,'2025-04-11','2025-04-12')")
        with self.assertRaises(ValueError):
            self.client.claim("KR", ["2025-04-11"], self.rid)
        with closing(sqlite3.connect(self.registry.path)) as db, db:
            db.execute("DELETE FROM lab_holdouts")
        with self.assertRaises(ValueError):
            self.client.claim("KR", ["2025-04-11"], self.rid)
