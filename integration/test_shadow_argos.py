"""Run with an adjacent ARGOS checkout. Synthetic, local, temporary only."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ARGOS = LAB.parent
sys.path.insert(0, str(ARGOS))

from app import argos_lab_shadow as shadow
from argos_research_lab import projects
from argos_research_lab.artifacts import digest
from argos_research_lab.inference import fixed
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import Studies, load_recipe


class Shadow(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.tmp)))
        self.env = dict(os.environ, TMP=str(self.tmp), TEMP=str(self.tmp), TMPDIR=str(self.tmp))
        self.workspace = self.tmp / "lab"
        self.manager = TaskManager(self.workspace, LAB / "projects")
        self.studies = Studies(self.manager)
        self.path = LAB / "recipes/shared-q.json"
        self.recipe = load_recipe(self.path)

    def invoke(self, cwd, *args):
        result = subprocess.run([sys.executable, "-B", *args], cwd=cwd, env=self.env,
                                capture_output=True, timeout=90)
        self.assertEqual(0, result.returncode, result.stderr[-500:])
        return result.stdout

    def trust(self, name):
        info = projects.describe(self.manager.projects, name)
        projects.trust(self.workspace, self.manager.projects, name, info["digest"])

    def inventory(self):
        return {p.relative_to(self.workspace): sha256(p.read_bytes()).hexdigest()
                for p in self.workspace.rglob("*") if p.is_file()}

    def test_shared_q_cli_step_and_resume_are_identical_and_read_only(self):
        job = self.studies.execute(self.recipe)
        rid = job["id"]
        expected = json.loads(self.invoke(LAB, "-m", "argos_research_lab", "--workspace", self.workspace,
                                          "evaluate", rid, "--recipe", self.path, "--mode", "step", "--step", "1"))
        # A normal Lab task manager would recover an orphan on startup. Shadow must not.
        pending = self.manager.registry.register({"testing": True}, 1)
        self.manager.registry.transition(pending["id"], 1, "running")
        before = self.inventory()
        info = shadow.inspect(self.workspace, rid)
        self.assertEqual("shadow", info["mode"])
        self.assertFalse(info["orders_enabled"])
        self.assertEqual(job["detail"]["policy"], info["policy"])
        self.assertEqual(job["spec"]["preprocessing"], info["preprocessing"])
        first = json.loads(self.invoke(ARGOS, "-m", "app.argos_lab_shadow", "--workspace", self.workspace,
                                       "step", rid, "--recipe", self.path, "--step", "0"))
        compared = shadow.step(self.workspace, rid, self.path, 1, snapshot=first["snapshot"])
        self.assertEqual(expected, compared)
        self.assertIn("inputs", compared["decision"])
        self.assertIn("account", compared["decision"])
        self.assertIn("memory", compared["snapshot"]["state"])
        self.assertEqual("running", self.manager.registry.get(pending["id"])["status"])
        self.assertEqual(before, self.inventory())

    def test_rejects_other_data_account_unapproved_code_and_forged_memory(self):
        job = self.studies.execute(self.recipe)
        rid = job["id"]
        snapshot = shadow.step(self.workspace, rid, self.recipe)["snapshot"]
        snapshot["state"]["memory"]["AAA"] = 99999
        snapshot["sha256"] = digest({k: v for k, v in snapshot.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            shadow.step(self.workspace, rid, self.recipe, 1, snapshot=snapshot)
        for change in (dict(account={"capital": 1000000}), dict(project="rogue"),
                       dict(inputs={"schema": 999}), dict(source={"type": "csv", "path": "do-not-read"}),
                       dict(source={**self.recipe["source"], "symbols": ["ZZZ"]})):
            with self.assertRaises(ValueError):
                shadow.step(self.workspace, rid, {**self.recipe, **change})

    def test_unsupported_version_is_read_only_and_corrupt_policy_is_rejected(self):
        original = self.studies.execute(self.recipe)
        payload = self.manager.artifacts.load(original, "policy")
        spec = deepcopy(original["spec"])
        spec["project"]["version"] = "99.0.0"
        unknown = self.manager.registry.register(spec, 1)
        rid = unknown["id"]
        self.manager.registry.transition(rid, 1, "running")
        policy = self.manager.artifacts.save(unknown, "policy", payload)
        self.manager.registry.transition(rid, 2, "succeeded", detail={"policy": policy})
        self.assertFalse(shadow.inspect(self.workspace, rid)["compatible"])
        with self.assertRaises(ValueError):
            shadow.step(self.workspace, rid, self.recipe)
        rid = original["id"]
        path = self.workspace / "artifacts" / f"{rid}.policy.json"
        correct = path.read_bytes()
        path.write_bytes(correct + b" ")
        with self.assertRaises(ValueError):
            shadow.step(self.workspace, rid, self.recipe)
        path.write_bytes(correct)
        self.assertEqual("shadow", shadow.inspect(self.workspace, rid)["mode"])
        self.assertEqual(2, len(self.manager.registry.list()))

    def test_older_q_and_legacy_export_remain_read_only_and_unchanged(self):
        self.trust("basic")
        queued = self.manager.register("basic", epochs=1)
        job = self.manager.run(queued["id"], queued["revision"])
        archive = self.tmp / "existing.json"
        self.invoke(ARGOS, "argos_lab.py", "--scenario", "normal", "--output", archive)
        original = archive.read_bytes()
        before = self.inventory()
        self.assertEqual("read_only", shadow.inspect_legacy(archive)["mode"])
        self.assertEqual("read_only", shadow.inspect(self.workspace, job["id"])["mode"])
        with self.assertRaises(ValueError):
            shadow.step(self.workspace, job["id"], self.recipe)
        self.assertEqual(original, archive.read_bytes())
        self.assertEqual(before, self.inventory())

    @unittest.skipUnless((ARGOS / "local/rl-env").is_dir(), "dedicated local torch runtime required")
    def test_edited_input_contract_must_match_policy_and_recipe(self):
        self.trust("ppo")
        recipe = load_recipe(LAB / "recipes/ppo.json")
        recipe["inputs"] = dict(schema=1, account=["equity", "held"], inputs=[
            dict(interval="5m", fields=["high", "close"], length=3, dimension=6)])
        rid = self.studies.execute(recipe)["id"]
        self.assertTrue(shadow.inspect(self.workspace, rid)["compatible"])
        expected = fixed(self.studies, rid, recipe, mode="step", step=1)
        self.assertEqual(digest(expected), digest(shadow.step(self.workspace, rid, recipe, 1)))
        recipe["inputs"]["inputs"][0]["fields"].reverse()
        with self.assertRaises(ValueError):
            shadow.step(self.workspace, rid, recipe, 1)

    @unittest.skipUnless((ARGOS / "local/rl-env").is_dir(), "dedicated local torch runtime required")
    def test_explicit_cpu_tensor_implementations_match_without_loading_project_source(self):
        for name in ("ppo", "recurrent_ppo", "staged_ppo"):
            with self.subTest(name=name):
                self.trust(name)
                recipe = load_recipe(LAB / f"recipes/{name}.json")
                job = self.studies.execute(recipe)
                rid = job["id"]
                expected = fixed(self.studies, rid, recipe, mode="step", step=1)
                before = self.inventory()
                self.assertTrue(shadow.inspect(self.workspace, rid)["compatible"])
                initial = shadow.step(self.workspace, rid, recipe, 0)
                observed = shadow.step(self.workspace, rid, recipe, 1, snapshot=initial["snapshot"])
                self.assertEqual(digest(expected), digest(observed))
                self.assertEqual(before, self.inventory())
