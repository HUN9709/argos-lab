"""Project files and direct dependencies are one review unit, with no code loading."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from argos_research_lab import projects


class DirectPins(unittest.TestCase):
    def pins(self, data):
        return projects.dependencies({"requirements.txt": data})

    def test_utf8_comments_name_normalization_and_import_aliases(self):
        text = (
            "\ufeff# 기본 패키지\r\n  \r\nStable_Baselines3 == 2.6.0 # PPO\r\n"
            "scikit.learn==1.6.1\nPyYAML==6.0.2\nPillow==11.0.0\ncustom_pkg==1.0RC1\n"
        )
        snapshot = {"requirements.txt": text.encode()}
        self.assertEqual(projects.dependencies(snapshot), [
            "stable-baselines3==2.6.0", "scikit-learn==1.6.1", "pyyaml==6.0.2",
            "pillow==11.0.0", "custom-pkg==1.0rc1",
        ])
        self.assertEqual(projects.dependency_map(snapshot), {
            "stable-baselines3": "stable_baselines3", "scikit-learn": "sklearn",
            "pyyaml": "yaml", "pillow": "PIL", "custom-pkg": "custom_pkg",
        })
        self.assertEqual(projects.dependency_imports(snapshot), set(projects.dependency_map(snapshot).values()))

    def test_empty_optional_file_and_nontrivial_versions(self):
        self.assertEqual([], projects.dependencies({}))
        self.assertEqual([], self.pins(b""))
        self.assertEqual([], self.pins(b"# no extra packages"))
        for version in ("1", "1.0", "1.3.4", "1!2.5.0", "1.0rc1", "1.0.post1", "1.0.dev1", "2.3+local.1"):
            with self.subTest(version=version):
                pin = "custom==" + version
                self.assertEqual([pin], self.pins(pin.encode()))

    def test_rejects_pip_commands_unpinned_packages_and_invalid_encoding(self):
        for invalid in (
            "x", "x>=1.0", "x~=1.0", "x===1.0", "x==*", "x==1.*", "x[all]==1.0",
            "x==1.0; python_version>='3.12'", "x==1.0 --hash=sha256:abcd",
            "x @ https://invalid.example/x.whl", "file:///tmp/side.whl", "../other/pkg==1.0",
            "-r other.txt", "-e .", "--index-url https://invalid.example", "--trusted-host localhost",
            "# note\nx==1.0\\\n-y==1", ".invalid==1.0", "x==1.0\ry==1.0",
            "x==2.0 # \u202esecret", "x==1.0\u0000", "x==1.0#comment", "x==1.0 ; echo hello",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(projects.ProjectError):
                self.pins(invalid.encode())
        with self.assertRaises(projects.ProjectError):
            self.pins(b"# note \xff")

    def test_reserved_modules_and_duplicate_distribution_aliases(self):
        for name in ("os", "sys", "json", "torch", "wheel", "setuptools", "PIP", "app",
                     "modules", "argos-research-lab", "ARGOS_LAB", "algorithm", "sitecustomize",
                     "usercustomize", "import", "12some"):
            with self.subTest(name=name), self.assertRaises(projects.ProjectError):
                self.pins((name + "==1.0").encode())
        for conflict in ("A-b==1\nA.b==1", "opencv-python==1\nopencv-python-headless==1",
                         "scikit-learn==1\nsklearn==2", "Pillow==1\npil==2"):
            with self.subTest(conflict=conflict), self.assertRaises(projects.ProjectError):
                self.pins(conflict.encode())

    def test_bounded_file_and_package_count(self):
        pins = [f"pkg{x}==1" for x in range(64)]
        self.assertEqual(pins, self.pins("\n".join(pins).encode()))
        with self.assertRaises(projects.ProjectError):
            self.pins("\n".join([*pins, "overflow==1"]).encode())
        with self.assertRaises(projects.ProjectError):
            self.pins(b"#" * 16385)


class DependencyTrust(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.root, self.workspace = self.base / "projects", self.base / "workspace"
        self.folder = self.root / "trial"
        self.folder.mkdir(parents=True)
        self.manifest = self.folder / "manifest.json"
        self.source = self.folder / "algorithm.py"
        self.requirements = self.folder / "requirements.txt"
        self.manifest.write_bytes(
            b'{"schema":1,"id":"trial","version":"1.0.0","entry":"algorithm:Algorithm"}')
        self.source.write_bytes(
            b"from argos_research_lab.learning import RLAlgorithmBase\nclass Algorithm(RLAlgorithmBase): pass\n")

    def trust(self):
        desc = projects.describe(self.root, "trial")
        return projects.trust(self.workspace, self.root, "trial", desc["digest"])

    def test_optional_bytes_participate_in_review_and_worker_snapshot(self):
        digest = sha256()
        for path in (self.manifest, self.source):
            content = path.read_bytes()
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
        info = self.trust()
        self.assertEqual(digest.hexdigest(), info["digest"])
        for raw in (b"", b"sample==1", b"sample==2", b"sample==2\n# note\n", b"sample==2\r\n# note\r\n"):
            with self.subTest(raw=raw):
                self.requirements.write_bytes(raw)
                with self.assertRaises(projects.ProjectError):
                    projects.require_trusted(self.workspace, self.root, "trial")
                with self.assertRaises(projects.ProjectError):
                    projects.trust(self.workspace, self.root, "trial", info["digest"])
                with self.assertRaises(projects.ProjectError):
                    projects.verified_sources(self.root, info)
                info = self.trust()
                files = projects.verified_sources(self.root, info)
                self.assertEqual(raw, files["requirements.txt"])
                self.assertEqual(info["digest"], projects._digest(files))
        self.requirements.unlink()
        with self.assertRaises(projects.ProjectError):
            projects.require_trusted(self.workspace, self.root, "trial")
        self.assertEqual(digest.hexdigest(), self.trust()["digest"])

    def test_review_allows_declared_roots_without_running_imports_or_code(self):
        self.requirements.write_text("scikit-learn==1.6.1\nstable-baselines3==2.6.0", encoding="utf-8")
        self.source.write_bytes(b"raise RuntimeError('do not run')\nimport sklearn.metrics\n"
                                b"from stable_baselines3.common import utils\n" + self.source.read_bytes())
        desc = self.trust()
        self.assertEqual(desc, projects.require_trusted(self.workspace, self.root, "trial"))
        self.requirements.write_bytes(b"scikit-learn==1.6.1")
        with self.assertRaises(projects.ProjectError):
            self.trust()

    def test_malformed_pins_fail_closed_at_review_without_blocking_other_projects(self):
        self.requirements.write_text("--index-url https://invalid.example", encoding="utf-8")
        other = self.root / "other"
        other.mkdir()
        (other / "manifest.json").write_bytes(self.manifest.read_bytes().replace(b"trial", b"other"))
        (other / "algorithm.py").write_bytes(self.source.read_bytes())
        good = projects.describe(self.root, "other")
        self.assertEqual(good, projects.trust(self.workspace, self.root, "other", good["digest"]))
        with self.assertRaises(projects.ProjectError):
            projects.verified_sources(self.root, projects.describe(self.root, "trial"))
        with self.assertRaises(projects.ProjectError):
            self.trust()

    def test_unlisted_or_relative_imports_still_rejected(self):
        self.requirements.write_bytes(b"sample==1")
        initial = self.source.read_bytes()
        for line in (b"from .sample import x", b"import other", b"import sample, other",
                     b"from app import accounts", b"import argos_research_lab.desktop", b"import torch"):
            with self.subTest(line=line), self.assertRaises(projects.ProjectError):
                self.source.write_bytes(line + b"\n" + initial)
                self.trust()

    def test_alias_file_or_oversize_rejected_before_discovery(self):
        self.requirements.write_bytes(b"#" * 16385)
        with self.assertRaises(projects.ProjectError):
            projects.discover(self.root)
        self.requirements.write_bytes(b"sample==1")
        (self.base / "other.txt").hardlink_to(self.requirements)
        with self.assertRaises(projects.ProjectError):
            projects.discover(self.root)
