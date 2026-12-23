"""LAB-08 batch tests using disposable local studies and independent registry reopens."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import dataset, portfolio
from argos_research_lab.batch import Batch
from argos_research_lab.lease import research_lease, ResearchBusy
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.temp)))
        self.recipe = {"source": {"interval": "5m", "days": 1}, "training": {"epochs": 1},
                       "budget": 2}
        self.batch = self.reopen()

    def reopen(self):
        manager = TaskManager(self.temp / "workspace", Path(__file__).resolve().parents[1] / "projects")
        return Batch(Studies(manager))

    def test_plan_is_separate_from_attempts_and_counts_costs(self):
        altered = dict(self.recipe, account=dict(fee_bps=4, tax_bps=12, slip_bps=2))
        original = deepcopy([self.recipe, altered])
        plan = self.batch.plan([self.recipe, altered], [3, 7])
        self.assertEqual(original, [self.recipe, altered])
        self.assertEqual(plan["count"], 4)
        self.assertEqual(plan["counts"], {"planned": 4})
        self.assertEqual(plan["remaining_budget"], 8)
        self.assertEqual(plan["api_calls"], 0)
        self.assertEqual([r["cost"]["round_trip_bps"] for r in plan["items"]], [40, 40, 24, 24])
        self.assertEqual([r["seed"] for r in plan["items"]], [3, 7, 3, 7])
        self.assertEqual(self.batch.registry.list(), [])
        self.assertEqual(self.reopen().list(), [plan])
        self.assertEqual(self.batch.compare(plan["id"])["differences"], ["status"])

    def test_boundary_stop_restart_no_duplicate_and_validation_only(self):
        plan = self.batch.plan([self.recipe], [11, 22])
        bid = plan["id"]
        calls = []

        def stop(done, total, item):
            calls.append((done, total, item["seed"]))
            return False

        halfway = self.batch.run(bid, on_progress=stop)
        self.assertEqual(calls, [(1, 2, 11)])
        self.assertEqual(halfway["counts"], {"succeeded": 1, "planned": 1})
        first = halfway["items"][0]["run_id"]
        batch = self.reopen()
        complete = batch.run(bid)
        self.assertEqual(complete["items"][0]["run_id"], first)
        self.assertEqual(complete["completed"], 2)
        self.assertEqual(complete["remaining_budget"], 2)
        self.assertFalse(complete["can_resume"])
        with patch.object(batch.studies, "execute", side_effect=AssertionError):
            self.assertEqual(batch.run(bid), complete)
            self.assertEqual(batch.plan([self.recipe], [11, 22])["completed"], 2)
        with patch.object(portfolio, "train_shared_q", side_effect=AssertionError):
            result = batch.compare(bid)
        self.assertTrue(result["comparable"])
        self.assertEqual(result["period"], "validation")
        self.assertEqual([r["seed"] for r in result["rows"]], [11, 22])
        self.assertEqual(result["ranking"][0]["seeds"], [11, 22])
        mean = sum(r["excess_pct"] for r in result["rows"]) / 2
        self.assertAlmostEqual(result["ranking"][0]["excess_pct"], mean)
        self.assertEqual(len(batch.registry.list()), 2)

    def test_incompatible_conditions_show_paths_without_ranking(self):
        other = dict(self.recipe, account={"fee_bps": 20})
        bid = self.batch.plan([self.recipe, other], [2, 8])["id"]
        self.assertEqual(self.batch.run(bid)["completed"], 4)
        compared = self.batch.compare(bid)
        self.assertFalse(compared["comparable"])
        self.assertIn("account.fee_bps", compared["differences"])
        self.assertFalse(compared["ranking"])
        self.assertIn("training.seed", self.batch.compare(bid, [0, 1, 2])["differences"])
        self.assertTrue(self.batch.compare(bid, [0, 1])["comparable"])
        for indices in ([True], [-1], [0, 0], [1, 9]):
            with self.assertRaises(ValueError):
                self.batch.compare(bid, indices)

    def test_failure_is_preserved_and_retry_does_not_retrain_success(self):
        bid = self.batch.plan([self.recipe], [2, 10])["id"]
        train = portfolio.train_shared_q

        def interrupted(*args, **kwargs):
            if kwargs["seed"] == 2:
                raise RuntimeError("do-not-save-secret-or-absolute-path")
            return train(*args, **kwargs)

        with patch.object(portfolio, "train_shared_q", side_effect=interrupted):
            failed = self.batch.run(bid)
        a, b = failed["items"]
        self.assertEqual(a["status"], "failed")
        self.assertTrue(a["can_retry"])
        self.assertEqual(b["status"], "succeeded")
        self.assertNotIn("do-not-save", (self.batch.root / (bid + ".json")).read_text())
        batch = self.reopen()
        self.assertEqual(batch.run(bid), failed)
        success, same = batch.run(bid, retry_failed=True)["items"]
        self.assertEqual(success["status"], "succeeded")
        self.assertEqual(success["run_ids"], [a["run_id"], success["run_id"]])
        self.assertEqual(batch.registry.get(a["run_id"])["status"], "failed")
        self.assertEqual(same, b)

    def test_exhausted_budget_cannot_be_bypassed(self):
        recipe = dict(self.recipe, budget=1)
        bid = self.batch.plan([recipe], [19])["id"]
        with patch.object(portfolio, "train_shared_q", side_effect=ValueError):
            result = self.batch.run(bid)
        self.assertTrue(result["items"][0]["exhausted"])
        self.assertEqual(result["remaining_budget"], 0)
        self.assertEqual(self.batch.run(bid, retry_failed=True), result)
        self.assertEqual(len(self.batch.registry.list()), 1)
        with self.assertRaises(ValueError):
            self.batch.plan([self.recipe], [19])

    def test_interrupted_between_registration_and_start_reuses_queued_id(self):
        bid = self.batch.plan([self.recipe], [29])["id"]
        with patch.object(self.batch.registry, "transition", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.batch.run(bid)
        queued = self.batch.status(bid)["items"][0]
        self.assertTrue(queued["can_resume"])
        self.assertEqual(queued["status"], "queued")
        done = self.reopen().run(bid)["items"][0]
        self.assertEqual(done["run_id"], queued["run_id"])
        self.assertEqual(done["attempts"], 1)
        self.assertEqual(done["status"], "succeeded")

    def test_crash_after_success_before_publication_keeps_original_run(self):
        bid = self.batch.plan([self.recipe], [3])["id"]
        write = self.batch._write

        def abrupt(plan):
            if plan["items"][0]["status"] == "succeeded":
                raise KeyboardInterrupt
            write(plan)

        with patch.object(self.batch, "_write", side_effect=abrupt), self.assertRaises(KeyboardInterrupt):
            self.batch.run(bid)
        original, = self.batch.registry.list()
        item, = self.reopen().run(bid)["items"]
        self.assertEqual(item["status"], "succeeded")
        self.assertEqual(item["run_ids"], [original["id"]])

    def test_busy_worker_lease_preserves_attempt_budget_and_prevents_writers(self):
        plan = self.batch.plan([self.recipe], [19])
        with research_lease():
            self.assertEqual(self.batch.run(plan["id"]), plan)
        with research_lease(self.batch.root / "writer.lock"), self.assertRaises(ResearchBusy):
            self.batch.run(plan["id"])
        self.assertEqual(self.batch.registry.list(), [])

    def test_source_changes_fail_before_registration_and_batch_never_copies_input(self):
        path = self.temp / "series.csv"
        rows = dataset.synthetic(days=1, interval="5m")

        def save():
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        save()
        feature = self.temp / "features.json"
        universe = dict(themes={"private-theme-not-for-history": ["AAA"]}, exploratory=True)
        feature.write_text(json.dumps(dict(schema=1, universe=universe)))
        recipe = dict(self.recipe, source=dict(type="csv", path=str(path)), features=str(feature))
        bid = self.batch.plan([recipe], [19])["id"]
        stored = (self.batch.root / (bid + ".json")).read_text()
        self.assertNotIn("private-theme-not-for-history", stored)
        self.assertNotIn('"bars"', stored)
        self.assertNotIn('"raw"', stored)
        rows[0]["volume"] += 1
        save()
        result = self.batch.run(bid)["items"][0]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["attempts"], 0)
        self.assertTrue(result["can_retry"])
        self.assertEqual(self.batch.registry.list(), [])

    def test_untrusted_input_paths_duplicate_conditions_and_tampered_file(self):
        with patch.object(self.batch.studies, "preview", side_effect=AssertionError):
            for source in ({"type": "broker"}, {"type": "csv", "path": "https://host/file"},
                           {"type": "csv", "path": "input", "app_secret": "bad"},
                           {"type": "saved", "response": {"raw": []}}):
                with self.assertRaises(ValueError):
                    self.batch.plan([dict(self.recipe, source=source)], [1])
        for seeds in ([1, 1], [True], [], [-1]):
            with self.assertRaises(ValueError):
                self.batch.plan([self.recipe], seeds)
        with self.assertRaises(ValueError):
            self.batch.plan([self.recipe, self.recipe], [1])
        self.assertEqual(self.batch.list(), [])
        with self.assertRaises(ValueError):
            self.batch.status("../invalid")
        bid = self.batch.plan([self.recipe], [1])["id"]
        path = self.batch.root / (bid + ".json")
        stored = json.loads(path.read_bytes())
        stored["plan"]["recipes"][0]["budget"] += 1
        path.write_text(json.dumps(stored))
        with self.assertRaises(ValueError):
            self.batch.run(bid)
        self.assertEqual(self.batch.registry.list(), [])
