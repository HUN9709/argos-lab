import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from argos_research_lab.learning import RLAlgorithmBase
from argos_research_lab.projects import (
    ProjectError, describe, discover, load_algorithm, require_trusted, trust, verified_sources,
)


MANIFEST = {"schema": 1, "id": "basic", "version": "1.0.0", "entry": "algorithm:Algorithm"}
SOURCE = """from argos_research_lab.learning import RLAlgorithmBase
class Algorithm(RLAlgorithmBase):
    value = 42
"""


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "projects"
        self.workspace = self.base / "workspace"
        self.project = self.root / "basic"
        self.project.mkdir(parents=True)
        self.manifest = self.project / "manifest.json"
        self.source = self.project / "algorithm.py"
        self.manifest.write_text(json.dumps(MANIFEST), encoding="utf-8")
        self.source.write_text(SOURCE, encoding="utf-8")
        self.record = self.workspace / "trusted" / "basic.json"

    def authorize(self):
        info = describe(self.root, "basic")
        return trust(self.workspace, self.root, "basic", info["digest"])

    def test_only_worker_executes_plugin_and_no_path_or_bytecode_is_added(self):
        marker = self.base / "executed"
        self.source.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" + SOURCE,
            encoding="utf-8",
        )
        info, = discover(self.root)
        self.assertEqual(info, {**MANIFEST, "digest": info["digest"]})
        self.assertRegex(info["digest"], r"^[a-f0-9]{64}$")
        self.assertEqual(self.authorize(), info)
        self.assertEqual(require_trusted(self.workspace, self.root, "basic"), info)
        self.assertFalse(marker.exists())
        before = list(sys.path)
        instance = load_algorithm(self.root, info)
        self.assertTrue(marker.exists())
        self.assertIsInstance(instance, RLAlgorithmBase)
        self.assertEqual(sys.path, before)
        self.assertFalse((self.project / "__pycache__").exists())

    def test_snapshot_is_portable_and_independent_of_later_changes(self):
        info = self.authorize()
        snapshot = verified_sources(self.root, info)
        worker = self.base / "worker"
        (worker / "basic").mkdir(parents=True)
        for name, data in snapshot.items():
            (worker / "basic" / name).write_bytes(data)
        self.source.write_bytes(b"raise RuntimeError()")
        self.assertEqual(discover(worker), [info])
        self.assertEqual(load_algorithm(worker, info).value, 42)
        with self.assertRaises(ProjectError):
            load_algorithm(self.root, info)

    def test_unknown_and_untrusted_projects(self):
        with self.assertRaises(ProjectError):
            describe(self.root, "missing")
        self.authorize()
        with self.assertRaises(ProjectError):
            require_trusted(self.base / "another", self.root, "basic")

    def test_manifest_and_source_changes_invalidate_approval(self):
        for target in (self.source, self.manifest):
            with self.subTest(target=target.name):
                old = self.authorize()
                target.write_bytes(target.read_bytes() + b"\n")
                with self.assertRaises(ProjectError):
                    require_trusted(self.workspace, self.root, "basic")
                with self.assertRaises(ProjectError):
                    trust(self.workspace, self.root, "basic", old["digest"])
                with self.assertRaises(ProjectError):
                    load_algorithm(self.root, old)
                new = self.authorize()
                self.assertNotEqual(new["digest"], old["digest"])
                self.assertEqual(require_trusted(self.workspace, self.root, "basic"), new)

    def test_tampered_descriptor_and_record(self):
        info = self.authorize()
        for delta in ({"schema": True}, {"version": "2.0.0"}, {"digest": "0" * 64},
                      {"id": "other"}, {"entry": "other:Algorithm"}, {"path": "x"}):
            with self.subTest(delta=delta):
                changed = {**info, **delta}
                with self.assertRaises(ProjectError):
                    load_algorithm(self.root, changed)
                self.record.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(ProjectError):
                    require_trusted(self.workspace, self.root, "basic")
        self.record.write_text("{", encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.authorize()
        self.assertEqual(self.record.read_bytes(), b"{")

    def test_invalid_manifest(self):
        for delta in ({"schema": 1.0}, {"schema": True}, {"schema": 2}, {"extra": "x"},
                      {"id": "a/b"}, {"id": "BASIC"}, {"id": "../basic"}, {"id": "con"},
                      {"entry": "../algorithm:Algorithm"}, {"entry": "algorithm:Other"},
                      {"version": "v1"}, {"version": "01.0.0"}, {"version": "1.0.0\n"}):
            with self.subTest(delta=delta):
                self.manifest.write_text(json.dumps({**MANIFEST, **delta}), encoding="utf-8")
                with self.assertRaises(ProjectError):
                    discover(self.root)
        data = json.dumps(MANIFEST).encode()
        for raw in (b"", b"\xff", b"{}", b"[2]", b"[[[" * 600, b" " * 16385,
                    data[:-1] + b', "id": "basic"}', data.replace(b'"basic"', b'NaN')):
            with self.subTest(fragment=raw[:32]):
                self.manifest.write_bytes(raw)
                with self.assertRaises(ProjectError):
                    discover(self.root)

    def test_no_path_traversal(self):
        for name in ("../basic", "x/basic", "C:basic", "basic:stream", "aux", "", None):
            with self.subTest(name=name):
                with self.assertRaises(ProjectError):
                    require_trusted(self.workspace, self.root, name)
                with self.assertRaises(ProjectError):
                    describe(self.root, name)

    def test_duplicate_or_mismatched_id_blocks_previously_trusted_load(self):
        info = self.authorize()
        copy = self.root / "copy"
        shutil.copytree(self.project, copy)
        with self.assertRaisesRegex(ProjectError, "duplicate"):
            discover(self.root)
        with self.assertRaises(ProjectError):
            load_algorithm(self.root, info)
        (copy / "manifest.json").write_text(json.dumps({**MANIFEST, "id": "alternate"}), encoding="utf-8")
        with self.assertRaises(ProjectError):
            require_trusted(self.workspace, self.root, "basic")
        copy.rename(self.root / "alternate")
        self.assertEqual([p["id"] for p in discover(self.root)], ["alternate", "basic"])
        self.assertEqual(require_trusted(self.workspace, self.root, "basic"), info)
        with self.assertRaises(ProjectError):
            require_trusted(self.workspace, self.root, "alternate")

    def test_cache_and_extra_files_are_rejected(self):
        info = self.authorize()
        for name in ("algorithm.pyc", "other.py", "__pycache__"):
            with self.subTest(name=name):
                extra = self.project / name
                if name == "__pycache__":
                    extra.mkdir()
                else:
                    extra.write_bytes(b"bad")
                with self.assertRaises(ProjectError):
                    load_algorithm(self.root, info)
                if extra.is_dir():
                    extra.rmdir()
                else:
                    extra.unlink()

    def test_import_cache_never_supplies_project_class(self):
        info = self.authorize()
        poisoned = ModuleType("algorithm")
        poisoned.Algorithm = None
        with patch.dict(sys.modules, {"algorithm": poisoned}):
            self.assertEqual(load_algorithm(self.root, info).value, 42)

    def test_broken_source_and_unsupported_imports_fail_before_execution(self):
        marker = self.base / "executed"
        prefix = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        for body in ("class Algorithm(:", "pass", SOURCE * 2, "from . import sidecar\n" + SOURCE,
                     "import unknown_dependency\n" + SOURCE, "from app import broker\n" + SOURCE):
            with self.subTest(body=body[:25]):
                self.source.write_text(prefix + body, encoding="utf-8")
                with self.assertRaises(ProjectError):
                    self.authorize()
                self.assertFalse(marker.exists())

    def test_worker_validates_base_and_constructor(self):
        for body in ("class Algorithm: pass", SOURCE + "    def __init__(self, arg): pass\n",
                     SOURCE + "    def __new__(cls): return 0\n", SOURCE + "Algorithm = RLAlgorithmBase"):
            with self.subTest(body=body[-40:]):
                self.source.write_text(body, encoding="utf-8")
                with self.assertRaises(ProjectError):
                    load_algorithm(self.root, self.authorize())

    def test_hardlinked_sources_are_rejected(self):
        os.link(self.source, self.base / "alias.py")
        with self.assertRaises(ProjectError):
            discover(self.root)

    def test_link_or_windows_junction_in_any_component(self):
        self.authorize()
        original = Path.lstat
        for item in (self.base, self.root, self.project, self.manifest, self.source,
                     self.workspace, self.record.parent, self.record):
            for mode, attrs in ((stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT)):
                def fake_lstat(path):
                    if path == item:
                        return SimpleNamespace(st_mode=mode, st_file_attributes=attrs)
                    return original(path)
                with self.subTest(item=item.name, mode=mode), patch.object(Path, "lstat", fake_lstat):
                    with self.assertRaisesRegex(ProjectError, "links and reparse"):
                        require_trusted(self.workspace, self.root, "basic")


if __name__ == "__main__":
    unittest.main()
