"""Train and infer with alternate layouts, including multi-resolution PPO."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import compatibility, dataset, projects
from argos_research_lab.inference import fixed
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies, load_recipe

ROOT = Path(__file__).resolve().parents[1]


class CustomInputTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(root)))
        self.manager = TaskManager(root / "work", ROOT / "projects")
        self.studies = Studies(self.manager)
        self.catalog = projects.discover(self.manager.projects)
        self.rows = dataset.synthetic(["AAA", "BBB"], days=6, interval="5m")
        self.saved = self.studies.store.save(self.rows, mode="persistent")

    def run_policy(self, pid):
        manifest = projects.describe(self.manager.projects, pid)
        projects.trust(self.manager.workspace, self.manager.projects, pid, manifest["digest"])
        recipe = load_recipe(ROOT / "recipes" / (pid + ".json"))
        recipe["source"] = {"type": "saved", "id": self.saved}
        recipe["inputs"] = dict(schema=1, inputs=[
            dict(interval="5m", fields=["close", "high"], length=3, required=True),
            dict(interval="1h", fields=["volume"], length=1, required=True),
        ], account=["available_cash", "equity", "reserved_cash", "held"])
        report = compatibility.check(self.rows, self.catalog, selection=recipe["selection"],
                                     project=pid, inputs=recipe["inputs"])
        compatible = next(item for item in report if item["id"] == pid)
        self.assertTrue(compatible["compatible"], compatible["reason"])
        preview = self.studies.preview(recipe)
        self.assertEqual(compatible["spans"], preview["summary"]["counts"])
        self.assertEqual(compatible["dimension"], 7)
        self.assertEqual(preview["summary"]["dimension"], 7)
        self.assertEqual(preview["conditions"]["project"], manifest)
        self.assertEqual(preview["conditions"]["inputs"], recipe["inputs"])
        changed = deepcopy(recipe)
        changed["inputs"]["inputs"][0]["fields"].reverse()
        with self.assertRaises(ValueError):
            self.studies.execute(changed, expected=preview["fingerprint"])
        self.assertFalse(self.studies.registry.list())
        job = self.studies.execute(recipe, expected=preview["fingerprint"])
        self.assertEqual(job["status"], "succeeded")
        policy = self.manager.artifacts.load(job, "policy")["policy"]
        self.assertEqual(policy["spec"]["inputs"], dataset.input_spec(recipe["inputs"]))
        self.assertEqual(policy["spec"]["market_dim"], 7)
        self.assertEqual(policy["spec"]["account_fields"], recipe["inputs"]["account"][:-1])
        self.assertEqual(policy["spec"]["recurrent"], pid == "recurrent_ppo")
        with self.assertRaises(ValueError):
            self.studies.replay(job["id"], changed)
        replay = self.studies.replay(job["id"], recipe)[pid]
        result = fixed(self.studies, job["id"], recipe, mode="step", step=2)
        self.assertEqual(result["decision"]["actions"], replay["decisions"][2]["actions"])
        self.assertEqual(len(result["decision"]["inputs"]["AAA"]), 7)
        self.assertEqual(projects.require_trusted(self.manager.workspace, self.manager.projects, pid), manifest)

    def test_ppo(self):
        self.run_policy("ppo")

    def test_recurrent_ppo(self):
        self.run_policy("recurrent_ppo")

    def test_staged_ppo(self):
        self.run_policy("staged_ppo")
