"""LAB-10. Exercise the bundled v1 projects through the public command line."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from argos_research_lab.projects import ProjectError, discover, verified_sources


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ("basic", "trade_penalty", "linear_q", "monte_carlo")


class ExampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalog = self.tmp / "projects"
        shutil.copytree(ROOT / "projects" / "basic", self.catalog / "basic")

    def cli(self, *args):
        command = [sys.executable, "-B", "-m", "argos_research_lab",
                   "--projects", self.catalog, "--workspace", self.tmp / "runs", *args]
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=60,
                              env=dict(os.environ, TEMP=str(self.tmp), TMP=str(self.tmp), TMPDIR=str(self.tmp)))
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        return json.loads(proc.stdout)

    def test_only_plain_root_instructions_are_ignored(self):
        description, = discover(self.catalog)
        path = self.catalog / "AGENTS.md"
        path.write_bytes(b"not a project")
        self.assertEqual(discover(self.catalog), [description])
        self.assertEqual(set(verified_sources(self.catalog, description)), {"algorithm.py", "manifest.json"})
        os.link(path, self.tmp / "alias.md")
        with self.assertRaises(ProjectError):
            discover(self.catalog)

    def test_unrelated_root_files_and_per_project_instructions_rejected(self):
        for item in (self.catalog / "extra.md", self.catalog / "basic" / "AGENTS.md"):
            item.write_bytes(b"unexpected")
            with self.assertRaises(ProjectError):
                discover(self.catalog)
            item.unlink()

    def test_drop_in_examples_check_resume_and_fresh_process_comparison(self):
        runs, learned = [], set()
        for project in EXAMPLES:
            if project != "basic":
                shutil.copytree(ROOT / "projects" / project, self.catalog / project)
            entry = next(item for item in self.cli("projects") if item["id"] == project)
            self.cli("trust", project, "--digest", entry["digest"])
            check = self.cli("check", project)
            self.assertTrue(check["ok"] and all(check["checks"].values()))
            self.assertEqual((check["epochs"], check["steps"], check["decisions"]), (2, 62, 16))
            self.assertEqual(len(self.cli("list")), len(runs))
            queued = self.cli("register", project, "--seed", "42", "--epochs", "20", "--cost-bps", "10")
            rid = queued["id"]
            result = self.cli("run", rid, "--revision", str(queued["revision"]))
            self.assertEqual(result["status"], "succeeded")
            self.assertGreater(result["detail"]["metrics"]["changed_weights"], 0)
            learned.add(result["detail"]["learned"])
            replay = self.cli("replay", rid)
            self.assertEqual(self.cli("infer", rid, "--step", "7"), replay["decisions"][7])
            runs.append(rid)
        self.assertEqual(len(learned), len(EXAMPLES))
        comparison = self.cli("compare", *runs)
        self.assertEqual([row["project"] for row in comparison["results"]], list(EXAMPLES))
        self.assertEqual(comparison["baseline"]["return_pct"], 2.045)


if __name__ == "__main__":
    unittest.main()
