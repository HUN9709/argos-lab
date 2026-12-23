"""Per-project environments using local fixture wheels. No package index required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from argos_research_lab import projects
from argos_research_lab.environments import Approvals, EnvironmentError
from argos_research_lab.inspection import check
from argos_research_lab.runtime import TaskManager


def wheel(folder, name, version, dependency=None):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{name}-{version}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    if dependency:
        metadata += f"Requires-Dist: {dependency}\n"
    info = f"{name}-{version}.dist-info"
    files = {
        name + ".py": f"version = {version!r}\n",
        info + "/METADATA": metadata,
        info + "/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = info + "/RECORD"
    files[record] = "".join(f"{path},,\n" for path in [*files, record])
    with ZipFile(archive, "w") as package:
        for path, value in files.items():
            package.writestr(path, value)
    return archive


def fixture(workspace, name, version):
    folder = workspace / "projects" / name
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(dict(
        schema=1, id=name, version="1.0.0", entry="algorithm:Algorithm")), encoding="utf-8")
    source = f"import sys\nassert {name!r} in sys.prefix and sys.prefix != sys.base_prefix\n"
    if version:
        wheel(workspace / "wheels", "labhelper", "1.0")
        wheel(workspace / "wheels", "labtestpkg", version, "labhelper==1.0")
        (folder / "requirements.txt").write_text("labtestpkg==" + version, encoding="utf-8")
        source += f"import labtestpkg\nassert labtestpkg.version == {version!r}\n"
    source += "from argos_research_lab.learning import RLAlgorithmBase\nclass Algorithm(RLAlgorithmBase): pass\n"
    (folder / "algorithm.py").write_text(source, encoding="utf-8")


class EnvironmentsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manager = TaskManager(self.root, self.root / "projects")
        self.env = self.manager.environments

    def project(self, name="first", version="1.0"):
        fixture(self.root, name, version)
        info = projects.describe(self.manager.projects, name)
        projects.trust(self.root, self.manager.projects, name, info["digest"])
        return info

    def install(self, name):
        plan = self.env.plan(name, "offline")
        return self.env.install(name, "offline", plan["approval"])

    def train(self, name):
        job = self.manager.register(name, epochs=2)
        result = self.manager.run(job["id"], job["revision"])
        self.assertEqual("succeeded", result["status"])
        return result["id"]

    def test_versions_are_isolated_and_comparable(self):
        first, second = self.project(), self.project("second", "2.0")
        for info in (first, second):
            self.assertFalse(self.env.status(info)["ready"])
            with self.assertRaises(EnvironmentError):
                self.manager.register(info["id"])
        self.assertFalse(self.env.root.exists())
        ids = []
        for info in (first, second):
            self.assertIn("labhelper==1.0", self.install(info["id"])["packages"])
            ids.append(self.train(info["id"]))
        self.assertEqual(2, len(self.manager.compare(ids)["results"]))
        self.assertTrue(check(self.manager, "first")["ok"])
        self.assertEqual(16, len(self.manager.evaluate(ids[0])["decisions"]))
        self.assertEqual(2, len(list(self.env.root.rglob("labtestpkg.py"))))

    def test_review_scope_and_expiry(self):
        self.project()
        prompts = Approvals(self.env)
        plan = prompts.preview("first", "offline")
        with patch("argos_research_lab.environments.monotonic", return_value=1e20):
            with self.assertRaises(EnvironmentError):
                prompts.apply("first", plan["token"], plan["key"], True)
        with self.assertRaises(EnvironmentError):
            prompts.apply("first", plan["token"], plan["key"], True)
        plan = prompts.preview("first", "offline")
        wheel(self.env.wheels, "newfile", "1.0")
        with self.assertRaises(EnvironmentError):
            prompts.apply("first", plan["token"], plan["key"], True)
        with self.assertRaises(EnvironmentError):
            self.env.install("first", "pypi", plan["approval"])
        self.assertFalse(self.env.root.exists())

    def test_incomplete_offline_supply_does_not_publish(self):
        project = self.project()
        next(self.env.wheels.glob("labhelper*.whl")).unlink()
        with self.assertRaises(EnvironmentError):
            self.install("first")
        self.assertFalse(self.env.status(project)["ready"])
        self.assertFalse(list(self.env.root.rglob("current.json")))

    def test_changed_file_blocks_replay_reinstall_checks_lock(self):
        info = self.project()
        self.install("first")
        rid = self.train("first")
        module = next(self.env.root.rglob("labtestpkg.py"))
        module.write_text("raise RuntimeError()", encoding="utf-8")
        self.assertEqual("changed", self.env.status(info)["state"])
        with self.assertRaises(EnvironmentError):
            self.manager.evaluate(rid)
        self.install("first")
        self.assertEqual(16, len(self.manager.evaluate(rid)["decisions"]))

    def test_pip_free_venv_without_custom_packages(self):
        self.project("built_in", None)
        with patch("argos_research_lab.environments._install", side_effect=AssertionError):
            rid = self.train("built_in")
            config = next(self.env.root.rglob("pyvenv.cfg"))
            config.write_text("broken", encoding="utf-8")
            self.assertEqual(16, len(self.manager.evaluate(rid)["decisions"]))
            self.assertEqual(2, len(list(self.env.root.rglob("pyvenv.cfg"))))
