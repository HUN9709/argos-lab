"""LAB-03/04 integration through the same CLI used for real local files."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import dataset
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies, load_recipe

ROOT = Path(__file__).resolve().parents[1]


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.path)))
        self.workspace = self.path / "workspace"
        self.manager = TaskManager(self.workspace, ROOT / "projects")
        self.studies = Studies(self.manager)
        self.recipe = load_recipe(ROOT / "recipes/shared-q.json")

    def command(self, *args):
        result = subprocess.run([sys.executable, "-B", "-m", "argos_research_lab",
                                "--workspace", str(self.workspace), *args], cwd=ROOT, timeout=60,
                                env=dict(os.environ, TEMP=str(self.path), TMP=str(self.path),
                                         TMPDIR=str(self.path)), capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        return json.loads(result.stdout)

    def test_end_to_end_conditions_and_replay_new_process(self):
        recipe = "recipes/shared-q.json"
        preview = self.command("preview", "--recipe", recipe)
        job = self.command("study", "--recipe", recipe, "--expected", preview["fingerprint"])
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(preview["conditions"], job["spec"])
        results = self.command("portfolio", job["id"], "--recipe", recipe)
        self.assertEqual(set(results), {"cash", "hold", "rule", "shared_q", "all_hold"})
        self.assertEqual(results["cash"]["summary"]["equity"], 100000)
        self.assertTrue(results["all_hold"]["reference_only"])
        self.assertEqual(results["hold"]["summary"]["trades"], 2)
        self.assertFalse(self.command("datasets")["items"])
        self.assertEqual(job["detail"]["validation"]["shared_q"]["return_pct"],
                         results["shared_q"]["summary"]["return_pct"])

    def test_csv_cached_and_saved_are_equivalent(self):
        rows = dataset.synthetic(interval="5m")
        source = self.path / "market.csv"
        with source.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(reversed(rows))
        self.recipe["source"] = {"type": "csv", "path": str(source), "mode": "cache"}
        before = self.studies.preview(self.recipe)
        self.assertFalse(self.studies.store.info()["items"])
        job = self.studies.execute(self.recipe, expected=before["fingerprint"])
        ref = job["detail"]["saved"]
        self.assertIsNotNone(ref)
        self.recipe["source"] = {"type": "saved", "id": ref}
        self.assertEqual(self.studies.preview(self.recipe)["fingerprint"], before["fingerprint"])
        self.studies.replay(job["id"], self.recipe)
        self.command("protect", ref, "on")
        self.assertTrue(self.studies.store.info()["items"][0]["protected"])

    def test_four_scales_three_symbols_and_replay_with_held_position(self):
        from argos_research_lab.portfolio import Portfolio
        recipe = load_recipe(ROOT / "recipes/multiscale.json")
        with self.studies.prepare(recipe) as (data, spec, _):
            self.assertEqual(data["summary"]["dimension"], 12)
            self.assertEqual(data["summary"]["rows"], 9360)
            self.assertEqual(data["summary"]["purged"], {"train": 1, "validation": 1, "test": 0})
            first, second = data["validation"][:2]
            self.assertEqual(len(first["inputs"]), 3)
            book = Portfolio(spec["account"])
            book.Step(first, {"AAA": 1})
            account = book.advance(second)
            joined = dataset.policy_input(second, "AAA", account, recipe["inputs"])
            self.assertEqual(len(joined), 14)
            self.assertEqual(joined[-1], 1)
            self.assertLess(joined[-2], 100000)
            self.assertLess(data["train"][-1]["ts"], first["ts"])
            self.assertLess(data["validation"][-1]["ts"], data["test"][0]["ts"])

    def test_shifted_inputs_and_stale_job_are_blocked_before_learning(self):
        expected = self.studies.preview(self.recipe)["fingerprint"]
        self.recipe["source"]["mode"] = "cache"
        self.recipe["selection"]["symbols"] = ["AAA"]
        with self.assertRaises(ValueError):
            self.studies.execute(self.recipe, expected=expected)
        self.assertEqual(self.manager.registry.list(), [])
        self.assertFalse(self.studies.store.info()["items"])
        self.recipe["selection"]["intraday"] = True
        with self.assertRaises(ValueError):
            self.studies.preview(self.recipe)

    def test_reuse_argos_capacity_settings_without_opening_profile(self):
        path = self.path / "copy.json"
        path.write_text(json.dumps(dict(max_gb=11, free_gb=2, on_full="oldest")))
        info = self.command("import-limits", path)
        self.assertEqual((info["max_bytes"], info["free_bytes"], info["on_full"]),
                         (11_000_000_000, 2_000_000_000, "oldest"))

    def test_training_slice_and_memory_only_on_failure(self):
        with self.studies.prepare(self.recipe) as (data, _, _):
            start = data["validation"][0]["ts"]

        def interrupted(frames, cfg, **kwargs):
            self.assertTrue(frames)
            self.assertLess(max(frame["ts"] for frame in frames), start)
            raise InterruptedError

        with patch("argos_research_lab.portfolio.train_shared_q", interrupted):
            with self.assertRaises(InterruptedError):
                self.studies.execute(self.recipe)
        record, = self.manager.registry.list()
        self.assertEqual(record["status"], "failed")
        self.assertNotIn('"bars"', json.dumps(record))
        self.assertFalse(self.studies.store.info()["items"])
        self.assertFalse(list((self.workspace / "artifacts").glob("*.json")))
