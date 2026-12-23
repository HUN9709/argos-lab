"""Catalog checks use actual input alignment, not just interval names."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import compatibility, dataset, projects
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies

ROOT = Path(__file__).resolve().parents[1]


def spec(interval="5m", length=2, fields=("close",), **options):
    group = dict(interval=interval, fields=list(fields), length=length, **options)
    return dict(schema=1, inputs=[group], account=["equity", "held"])


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.catalog = projects.discover(ROOT / "projects")
        self.rows = dataset.synthetic(["AAA", "BBB"], days=5, interval="5m")

    def report(self, rows=None, **kwargs):
        result = compatibility.check(self.rows if rows is None else rows, self.catalog, **kwargs)
        return {item["id"]: item for item in result}

    def test_default_catalog_reports_counts_without_workers_or_holdout_values(self):
        original = deepcopy(self.catalog)
        with patch.object(projects, "load_algorithm", side_effect=AssertionError), \
                patch.object(dataset, "build", wraps=dataset.build) as build:
            result = self.report(selection={"decision": "1h", "symbols": ["BBB"]})
            self.assertEqual(build.call_count, 2)
        self.assertEqual(set(result), {"shared_q", "ppo", "recurrent_ppo", "staged_ppo"})
        for key, item in result.items():
            self.assertTrue(item["compatible"])
            self.assertEqual(item["decision"], "1h")
            self.assertEqual(item["symbols"], ["BBB"])
            self.assertEqual(item["editable"], key != "shared_q")
            self.assertEqual(set(item["spans"]), {"train", "validation", "test"})
            self.assertTrue(all(n >= 2 for n in item["spans"].values()))
            self.assertNotIn("frames", item)
        self.assertEqual(original, self.catalog)

    def test_daily_dataset_requires_new_inputs_in_the_selected_project_only(self):
        rows = dataset.synthetic(["AAA"], interval="1d", days=30)
        result = self.report(rows, project="ppo", inputs=spec("1d", 10))
        self.assertTrue(result["shared_q"]["compatible"])
        self.assertTrue(result["ppo"]["compatible"])
        self.assertEqual(result["ppo"]["dimension"], 10)
        self.assertFalse(result["recurrent_ppo"]["compatible"])
        self.assertIn("원본", result["recurrent_ppo"]["reason"])
        self.assertFalse(result["staged_ppo"]["compatible"])

    def test_missing_bar_is_not_synthesized_but_other_symbols_remain_usable(self):
        rows = self.rows[:18] + self.rows[19:]
        result = self.report(rows)
        self.assertFalse(result["ppo"]["compatible"])
        self.assertIn("AAA", result["ppo"]["reason"])
        self.assertTrue(self.report(rows, selection={"symbols": ["BBB"]})["ppo"]["compatible"])
        missing = self.report(rows, selection={"symbols": ["AAA", "CCC"]})
        self.assertFalse(missing["shared_q"]["compatible"])
        self.assertIn("종목", missing["ppo"]["reason"])

    def test_missing_optional_bars_can_be_carried_or_zeroed(self):
        for rule in ("carry", "zero"):
            inputs = spec()
            inputs["inputs"].append(dict(interval="1d", fields=["volume"], required=False,
                                         length=60, missing=rule))
            result = self.report(project="ppo", inputs=inputs)["ppo"]
            self.assertTrue(result["compatible"])
            self.assertEqual(result["dimension"], 62)
        self.assertFalse(self.report(project="ppo", inputs=spec("1d", 60))["ppo"]["compatible"])

    def test_fixed_projects_block_recipe_variants_without_explicit_opt_in(self):
        project = next(p for p in self.catalog if p["id"] == "ppo")
        for token in (None, False, 1, "true"):
            if token is None:
                project["options"].pop("editable_inputs")
            else:
                project["options"]["editable_inputs"] = token
            result = self.report(project="ppo", inputs=spec())["ppo"]
            self.assertFalse(result["editable"])
            self.assertFalse(result["compatible"])
            self.assertIn("고정", result["reason"])
            with self.assertRaises(ValueError):
                compatibility.effective_inputs(project, {"inputs": spec()})
            self.assertEqual(compatibility.effective_inputs(project, {}), project["inputs"])
        self.assertFalse(self.report(project="shared_q", inputs=spec())["shared_q"]["compatible"])
        with self.assertRaises(ValueError):
            self.report(project="unlisted", inputs=spec())

    def test_bad_dimension_bad_groups_and_missing_holding_field_rejected_before_runtime_probe(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        studies = Studies(TaskManager(root, ROOT / "projects"))
        for inputs in (spec(length=513), spec(fields=("price",)), spec(required=False),
                       spec(dimension=3), spec(length=True), {**spec(), "account": ["cash"]}):
            with self.subTest(inputs=inputs), patch("argos_research_lab.training.probe",
                                                    side_effect=AssertionError):
                self.assertFalse(self.report(project="ppo", inputs=inputs)["ppo"]["compatible"])
                with self.assertRaises(ValueError):
                    studies.preview({"project": "ppo", "inputs": inputs})
        self.assertFalse(studies.registry.list())

    def test_temporal_shortage_and_incompatible_decision_are_reported(self):
        short = dataset.synthetic(["AAA"], interval="1d", days=6)
        result = self.report(short, project="ppo", inputs=spec("1d", 1))
        self.assertFalse(result["ppo"]["compatible"])
        self.assertIn("두 시점", result["ppo"]["reason"])
        for selection in ({"decision": "1m"}, {"decision": "1d", "intraday": True},
                          {"train_end": "2025-03-02", "validation_end": "2025-03-08"}):
            self.assertTrue(all(not r["compatible"] for r in self.report(selection=selection).values()))

    def test_partial_download_cannot_silently_shrink_an_explicit_date_range(self):
        requested = {"start": "2025-03-03", "end": "2025-03-10"}
        result = self.report(selection=requested)
        self.assertFalse(result["ppo"]["compatible"])
        self.assertIn("2025-03-03", result["ppo"]["reason"])
        requested["calendar"] = {"2025-03-03": None}
        self.assertTrue(self.report(selection=requested)["ppo"]["compatible"])
        requested["end"] = "2025-03-11"
        self.assertFalse(self.report(selection=requested)["ppo"]["compatible"])

    def test_no_candidates_and_forced_liquidations_leave_no_training_actions(self):
        rows = [dict(row, candidate=False) for row in self.rows]
        self.assertFalse(self.report(rows)["ppo"]["compatible"])
        result = self.report(selection={"intraday": True, "hours": ["09:00", "09:10"]})
        self.assertFalse(result["ppo"]["compatible"])
        self.assertIn("판단 가능", result["ppo"]["reason"])

    def test_feature_count_is_included_and_checked_against_tensor_limit(self):
        features = ROOT / "recipes" / "features.json"
        result = self.report(features=features)["ppo"]
        self.assertEqual(result["dimension"], 6)
        self.assertTrue(result["compatible"])
        inputs = spec(length=256, fields=("close", "volume"))
        inputs["inputs"][0].update(required=False, missing="zero", length=255)
        inputs["inputs"].append(dict(interval="5m", fields=["close"], length=1))
        result = self.report(project="ppo", inputs=inputs, features=features)["ppo"]
        self.assertFalse(result["compatible"])
        self.assertIn("512", result["reason"])
