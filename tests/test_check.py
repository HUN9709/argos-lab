"""Project acceptance runs in temporary directories, with no broker or model runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import projects
from argos_research_lab.inspection import check
from argos_research_lab.runtime import TaskManager


ROOT = Path(__file__).resolve().parents[1]


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.temp)))
        self.projects = self.temp / "projects"
        self.projects.mkdir()
        self.manager = TaskManager(self.temp / "workspace", self.projects)

    def trust(self, name):
        info = projects.describe(self.projects, name)
        return projects.trust(self.manager.workspace, self.projects, name, info["digest"])

    def add(self, name, body):
        root = self.projects / name
        root.mkdir()
        (root / "manifest.json").write_text(json.dumps(dict(
            id=name, version="1.0.0", schema=1, entry="algorithm:Algorithm")), encoding="utf-8")
        (root / "algorithm.py").write_text(
            "from argos_research_lab.learning import RLAlgorithmBase, PolicyOutput\n"
            "class Algorithm(RLAlgorithmBase):\n" + body, encoding="utf-8")
        return root

    def test_new_project_cli_check_does_not_consume_research_budget(self):
        root = self.add("trial", "    def Reward(self, transition):\n"
                                 "        return 0.75 * super().Reward(transition)\n")
        info = self.trust("trial")
        command = [sys.executable, "-B", "-m", "argos_research_lab", "--workspace",
                   str(self.manager.workspace), "--projects", str(self.projects), "check", "trial"]
        response = subprocess.run(command, cwd=ROOT, timeout=45, capture_output=True,
                                  env=dict(os.environ, TEMP=str(self.temp), TMP=str(self.temp),
                                           TMPDIR=str(self.temp)))
        self.assertEqual(response.returncode, 0, response.stderr[-500:])
        report = json.loads(response.stdout)
        self.assertTrue(report["ok"] and report["temporary"])
        self.assertEqual(report["digest"], info["digest"])
        self.assertEqual(report["schema"], 1)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual((report["steps"], report["decisions"], report["input_dimension"]), (62, 16, 6))
        self.assertGreater(report["changed_weights"], 0)
        self.assertEqual(self.manager.registry.list(), [])
        self.assertEqual(set(p.name for p in root.iterdir()), {"algorithm.py", "manifest.json"})
        self.assertFalse(list(self.temp.glob("argos-lab-check-*")))
        self.assertFalse((self.manager.workspace / "artifacts").exists())

    def test_unreviewed_or_modified_source_fails_before_worker(self):
        source = self.add("trial", "    pass\n") / "algorithm.py"
        with patch("argos_research_lab.runtime.invoke", side_effect=AssertionError):
            with self.assertRaises(projects.ProjectError):
                check(self.manager, "trial")
            self.trust("trial")
            source.write_text(source.read_text(encoding="utf-8") + "# revised", encoding="utf-8")
            with self.assertRaises(projects.ProjectError):
                check(self.manager, "trial")

    def test_broken_or_duplicate_manifest_prevents_check(self):
        root = self.add("trial", "    pass\n")
        self.trust("trial")
        shutil.copytree(root, self.projects / "duplicate")
        with self.assertRaises(projects.ProjectError):
            check(self.manager, "trial")
        (root / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(projects.ProjectError):
            check(self.manager, "trial")

    def test_invalid_scores_actions_inputs_and_no_updates_do_not_pass(self):
        bodies = {
            "bad_shape": "    def GetInputSpec(self): return ('close',)\n",
            "bad_scores": "    def Execute(self, obs, memory): return PolicyOutput((0, float('nan')), 0)\n",
            "bad_actions": "    def GetActionSpec(self): return (False, True)\n",
            "no_update": "    def Reward(self, transition): return 0\n",
        }
        for name, body in bodies.items():
            self.add(name, body)
            self.trust(name)
            with self.subTest(name=name), self.assertRaises(ValueError):
                check(self.manager, name)
        self.assertEqual(self.manager.registry.list(), [])
        self.assertFalse(list(self.temp.glob("argos-lab-check-*")))

    def test_reference_q_examples_restore_and_replay(self):
        for name in ("basic", "trade_penalty", "linear_q", "monte_carlo"):
            with self.subTest(name=name):
                shutil.copytree(ROOT / "projects" / name, self.projects / name)
                self.trust(name)
                report = check(self.manager, name)
                self.assertTrue(report["ok"])
                self.assertGreater(report["changed_weights"], 0)
                self.assertEqual(len(report["replay_digest"]), 64)

    def test_tensor_check_rejects_external_data_or_wrong_recipe_before_runtime(self):
        shutil.copytree(ROOT / "projects/ppo", self.projects / "ppo")
        self.trust("ppo")
        with patch("argos_research_lab.training.probe", side_effect=AssertionError):
            for bad in ({"project": "basic"}, {"source": {"type": "csv"}},
                        {"source": {"type": "saved"}}, {"training": {"device": "cuda"}},
                        {"features": "private.json"}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check(self.manager, "ppo", bad)
