"""Full project inspection including interruption and fresh PyTorch workers."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import projects
from argos_research_lab.inspection import check
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import load_recipe


ROOT = Path(__file__).resolve().parents[1]


class TensorChecks(unittest.TestCase):
    def test_all_tensor_projects_use_short_synthetic_check(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(root)))
        manager = TaskManager(root / "lab", ROOT / "projects")
        for project in ("ppo", "recurrent_ppo", "staged_ppo"):
            with self.subTest(project=project):
                info = projects.describe(manager.projects, project)
                projects.trust(manager.workspace, manager.projects, project, info["digest"])
                recipe = load_recipe(ROOT / "recipes" / (project + ".json"))
                report = check(manager, project, recipe)
                self.assertEqual(report["schema"], 2)
                self.assertTrue(report["ok"] and all(report["checks"].values()))
                self.assertEqual(report["epochs"], 3 if project == "staged_ppo" else 2)
                self.assertGreater(report["steps"], 0)
                self.assertGreater(report["changed_weights"], 0)
                self.assertGreater(report["decisions"], 0)
                self.assertEqual(report["input_dimension"], 4)
                self.assertEqual(manager.registry.list(), [])
                self.assertFalse(list(root.glob("argos-lab-check-*")))
