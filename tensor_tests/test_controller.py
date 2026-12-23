"""Real tensor worker launches, not mocks of the optimizer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import projects
from argos_research_lab.inference import fixed
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies, load_recipe

ROOT = Path(__file__).resolve().parents[1]


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.path)))
        self.manager = TaskManager(self.path / "work", ROOT / "projects")
        self.studies = Studies(self.manager)

    def approved(self, pid):
        d = projects.describe(ROOT / "projects", pid)
        projects.trust(self.manager.workspace, ROOT / "projects", pid, d["digest"])
        return load_recipe(ROOT / "recipes" / (pid + ".json"))

    def test_tray_pauses_once_and_resumes_exact_registered_recipe(self):
        from argos_research_lab.desktop import Desktop
        app = Desktop(self.manager)
        recipe = self.approved("ppo")
        fingerprint = self.studies.preview(recipe)["fingerprint"]
        app.call("train", dict(recipe=recipe, expected=fingerprint))
        app.control("pause")
        app.running.join(90)
        first = app.call("status", {})
        self.assertEqual(first["state"], "done", first.get("error"))
        self.assertEqual(first["result"]["status"], "paused")
        self.assertEqual(first["result"]["detail"]["done"], 1)
        self.assertEqual(app.activity()["control"], "resume")
        app.control("resume")
        app.running.join(90)
        second = app.call("status", {})
        self.assertEqual(second["state"], "done", second.get("error"))
        self.assertEqual(second["result"]["status"], "succeeded")
        self.assertEqual(first["result"]["id"], second["result"]["id"])
        self.assertEqual(len(self.manager.registry.list()), 1)
        self.assertEqual(second["result"]["detail"]["learned"],
                         self.studies.execute(recipe)["detail"]["learned"])

    def test_recurrent_real_restart_step_and_timing(self):
        recipe = self.approved("recurrent_ppo")
        job = self.studies.execute(recipe, pause_after=1)
        self.assertEqual(job["status"], "paused")
        self.studies = Studies(TaskManager(self.manager.workspace, ROOT / "projects"))
        done = self.studies.execute(recipe, resume=(job["id"], job["revision"]))
        continuous = self.studies.execute(recipe)
        self.assertEqual(continuous["detail"]["learned"], done["detail"]["learned"])
        self.assertEqual(continuous["detail"]["validation"], done["detail"]["validation"])
        rid = done["id"]
        replay = self.studies.replay(rid, recipe)["recurrent_ppo"]
        step = fixed(self.studies, rid, recipe, mode="step", step=2)
        next_step = fixed(self.studies, rid, recipe, mode="step", step=3,
                          snapshot=json.loads(json.dumps(step["snapshot"])))
        self.assertEqual(next_step["decision"]["actions"], replay["decisions"][3]["actions"])
        self.assertEqual(next_step["decision"]["account"], replay["decisions"][3]["account"])
        self.assertEqual(len(fixed(self.studies, rid, recipe, mode="timing")["scenarios"]), 4)

    def test_priority_pause_and_checkpoint_corruption(self):
        recipe = self.approved("ppo")
        marker = self.path / "argos-observe-fixture.active"
        marker.touch()
        with self.assertRaises(ValueError):
            self.studies.execute(recipe)
        marker.unlink()
        job = self.studies.execute(recipe, on_progress=lambda *args: marker.touch())
        self.assertEqual(job["status"], "paused")
        marker.unlink()
        artifact = self.manager.workspace / "artifacts" / (job["id"] + ".checkpoint.json")
        artifact.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.studies.execute(recipe, resume=(job["id"], job["revision"]))
        self.assertEqual(self.manager.registry.get(job["id"])["status"], "failed")

    def test_resources_and_unregistered_code_blocked(self):
        recipe = load_recipe(ROOT / "recipes/ppo.json")
        with self.assertRaises(ValueError):
            self.studies.execute(recipe)
        recipe = self.approved("ppo")
        for override in ({"sampler": "shuffle"}, {"device": "auto"}, {"width": 9}):
            with self.assertRaises(ValueError):
                self.studies.execute({**recipe, "training": override})
        with self.assertRaises(ValueError):
            self.studies.execute({**recipe, "limits": {"ram_mb": 10**7}})
        self.assertFalse(self.manager.registry.list())

    def test_staged_policy_and_independent_validation_process(self):
        recipe = self.approved("staged_ppo")
        done = self.studies.execute(recipe)
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["detail"]["metrics"]["epochs"], 3)
        self.assertEqual(fixed(self.studies, done["id"], recipe)["training_steps"], 0)

    def test_time_stamped_news_is_part_of_the_torch_input(self):
        recipe = self.approved("ppo")
        recipe["features"] = str(ROOT / "recipes/features.json")
        preview = self.studies.preview(recipe)
        self.assertEqual(preview["summary"]["dimension"], 6)
        job = self.studies.execute(recipe, expected=preview["fingerprint"])
        policy = self.manager.artifacts.load(job, "policy")["policy"]
        self.assertEqual(policy["spec"]["market_dim"], 6)
        self.assertEqual(fixed(self.studies, job["id"], recipe)["training_steps"], 0)
