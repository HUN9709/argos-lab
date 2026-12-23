from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab.holdout import Holdouts
from argos_research_lab.inference import fixed
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies, load_recipe

ROOT = Path(__file__).resolve().parents[1]


class FixedTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(path)))
        self.studies = Studies(TaskManager(path / "data", ROOT / "projects"))
        self.recipe = load_recipe(ROOT / "recipes/shared-q.json")
        self.recipe["selection"]["hours"] = ["09:00", "10:00"]
        self.job = self.studies.execute(self.recipe)

    def evaluate(self, **options):
        return fixed(self.studies, self.job["id"], self.recipe, **options)

    def test_replay_and_each_step_never_refit(self):
        with patch("argos_research_lab.dataset._fit", side_effect=AssertionError), \
             patch("argos_research_lab.portfolio.train_shared_q", side_effect=AssertionError):
            replay = self.studies.replay(self.job["id"], self.recipe)
            report = self.evaluate()
            self.assertEqual(report["policy"], replay["shared_q"])
            snapshot = None
            for i, expected in enumerate(report["policy"]["decisions"]):
                step = self.evaluate(mode="step", step=i, snapshot=snapshot)
                snapshot = step["snapshot"]
                self.assertEqual(expected["actions"], step["decision"]["actions"])
                self.assertEqual(expected["account"], step["decision"]["account"])
            self.assertEqual(len(self.evaluate(mode="timing")["scenarios"]), 4)
            snapshot["id"] = "bad"
            with self.assertRaises(ValueError):
                self.evaluate(mode="step", step=1, snapshot=snapshot)

    def test_seal_and_separate_reproduction(self):
        result = self.evaluate(mode="final")
        receipt = result["receipt"]
        with self.assertRaises(ValueError):
            self.evaluate(mode="final")
        repeated = self.evaluate(mode="reproduce", receipt=receipt["id"])
        self.assertEqual(repeated["policy"], result["policy"])
        self.assertEqual(repeated["receipt"]["state"], "reproduced")

    def test_failed_publishing_consumes_the_window(self):
        with patch("argos_research_lab.inference.actor_result", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.evaluate(mode="final")
        with self.assertRaises(ValueError):
            self.evaluate(mode="final")
        self.assertEqual(Holdouts(self.studies.manager.workspace).list()[0]["state"], "consumed")

    def test_new_period_is_frozen_and_marks_prior_exposure(self):
        self.recipe["source"]["start"] = "2026-01-05"
        with patch("argos_research_lab.dataset._fit", side_effect=AssertionError):
            result = self.evaluate(new_period=True)
        self.assertEqual(len(result["metrics"]["daily"]), 6)
        self.assertEqual(result["refits"], 0)
        with self.assertRaises(ValueError):
            self.evaluate(mode="final", new_period=True)

    def test_new_data_does_not_allow_crossing_the_training_boundary(self):
        with self.assertRaises(ValueError):
            self.evaluate(new_period=True)

    def test_walks_share_no_test_day_twice(self):
        for mode in ("rolling", "expanding"):
            r = self.studies.walk(self.recipe, train_days=2, validation_days=1, test_days=2,
                                  step_days=1, mode=mode)
            self.assertEqual(len(r["ids"]), 2)
            self.assertEqual(len(r["aggregate"]["daily"]), 3)
