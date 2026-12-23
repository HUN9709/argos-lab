"""Run with the same full Python that built the installation. No accounts or quotes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from urllib.request import build_opener, ProxyHandler, Request

SRC = Path(__file__).resolve().parents[1]


def fingerprint(root):
    h = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.app = cls.folder / "독립 설치"
        cls.original = Path(os.environ["LAB_INSTALL"]).absolute()
        shutil.copytree(cls.original, cls.app, ignore=shutil.ignore_patterns("local", "__pycache__"))
        cls.exe = cls.app / "ArgosLab.exe"
        cls.env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
        cls.env.update(USERPROFILE=tmp.name, TEMP=tmp.name, TMP=tmp.name, PATH="")
        cls.recipe = cls.app / "recipes/shared-q.json"
        cls.source = [sys.executable, "-B", "-X", "utf8", "-m", "argos_research_lab"]

    def setUp(self):
        self.home = self.folder / self._testMethodName

    def cli(self, *args, source=False, bad=False, env=None):
        cmd = self.source if source else [self.exe]
        p = subprocess.run([*cmd, "--workspace", self.home, *args], env=env or self.env,
                           cwd=SRC if source else self.folder, capture_output=True, timeout=140)
        self.assertEqual(p.returncode, int(bad), p.stderr.decode("utf-8", "replace")[-300:])
        return json.loads(p.stderr if bad else p.stdout)

    def test_01_standalone_batch_reopen(self):
        self.assertEqual(self.cli("projects"), self.cli("projects", source=True))
        result = self.cli("batch", "plan", "--recipes", self.recipe, "--seeds", "7", "9")
        args = ["--id", result["id"]]
        done = self.cli("batch", "run", *args)
        self.assertEqual(done["completed"], 2)
        self.assertEqual(done, self.cli("batch", "run", *args))
        self.assertTrue(self.cli("batch", "compare", *args)["comparable"])
        self.assertEqual(len(self.cli("list")), 2)

    def test_02_readonly_shadow(self):
        job = self.cli("study", "--recipe", self.recipe, source=True)
        self.assertEqual(job["status"], "succeeded")
        rid = job["id"]
        before = fingerprint(self.home / "artifacts")
        for step in ("0", "3"):
            args = (rid, "--recipe", self.recipe, "--step", step)
            src = self.cli("evaluate", *args, "--mode", "step", source=True)
            self.assertEqual(src, self.cli("evaluate", *args, "--mode", "step"))
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "app.argos_lab_shadow",
                                     "--workspace", self.home, "step", *args], cwd=SRC.parent,
                                    capture_output=True, timeout=40, env=self.env)
            self.assertEqual(result.returncode, 0, result.stderr[-400:])
            self.assertEqual(src, json.loads(result.stdout))
        self.assertEqual(before, fingerprint(self.home / "artifacts"))
        self.assertEqual(job, self.cli("show", rid, source=True))

    def test_03_local_window(self):
        open_local = build_opener(ProxyHandler({})).open
        with subprocess.Popen([self.exe, "--workspace", self.home, "ui", "--no-browser"],
                              cwd=self.folder, env=self.env, stdout=subprocess.PIPE) as proc:
            url, token = proc.stdout.readline().decode().strip().split("/#")
            def post(cmd):
                request = Request(url+"/api", json.dumps(dict(cmd=cmd)).encode(),
                                  {"Content-Type":"application/json", "Origin":url, "X-Lab":token})
                with open_local(request, timeout=10) as response:
                    return json.load(response)
            try:
                with open_local(url+"/", timeout=10) as response:
                    self.assertIn(b"ARGOS", response.read())
                self.assertGreaterEqual(len(post("info")["projects"]), 4)
            finally:
                post("exit")
                self.assertEqual(proc.wait(timeout=10), 0)

    def test_04_rollback_and_corruption(self):
        job = self.cli("study", "--recipe", self.recipe)
        rid = job["id"]
        original = self.cli("history", rid)
        file = self.home / "artifacts" / (rid+".policy.json")
        saved = file.read_bytes()
        try:
            file.write_bytes(saved[:-5])
            self.assertIn("error", self.cli("evaluate", rid, "--recipe", self.recipe, bad=True))
        finally:
            file.write_bytes(saved)
        self.assertEqual(original, self.cli("history", rid, source=True))
        self.assertEqual(self.cli("evaluate", rid, "--recipe", self.recipe)["refits"], 0)

    def test_05_tensor_worker(self):
        env = dict(self.env, ARGOS_LAB_PYTHON=os.environ["ARGOS_LAB_PYTHON"])
        project = next(p for p in self.cli("projects") if p["id"] == "ppo")
        self.cli("trust", "ppo", "--digest", project["digest"])
        recipe = self.app / "recipes/ppo.json"
        stopped = self.cli("study", "--recipe", recipe, "--pause-after", "1", env=env)
        self.assertEqual(stopped["status"], "paused")
        job = self.cli("study", "--recipe", recipe, "--resume", stopped["id"],
                       "--revision", str(stopped["revision"]), env=env)
        self.assertEqual(job["status"], "succeeded")
        args = ["evaluate", job["id"], "--recipe", recipe, "--mode", "step", "--step", "2"]
        self.assertEqual(self.cli(*args, env=env), self.cli(*args, env=env, source=True))

    def test_06_open_previous_registry_and_go_back(self):
        old = Path(os.environ["LAB_PREVIOUS"]).absolute()

        def previous(*args):
            process = subprocess.run([*self.source, "--workspace", self.home, *args],
                                     env=self.env, cwd=old, timeout=30, capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr[-350:])
            return json.loads(process.stdout)

        basic = next(p for p in previous("projects") if p["id"] == "basic")
        previous("trust", "basic", "--digest", basic["digest"])
        reg = previous("register", "basic", "--epochs", "2")
        rid = reg["id"]
        previous("run", rid, "--revision", str(reg["revision"]))
        replay = previous("replay", rid)
        history = previous("history", rid)
        self.assertEqual(history, self.cli("history", rid))
        self.assertIn("error", self.cli("replay", rid, bad=True))
        new = self.cli("study", "--recipe", self.recipe)
        self.assertEqual(history, previous("history", rid))
        self.assertEqual(replay, previous("replay", rid))
        self.assertEqual({rid, new["id"]}, {item["id"] for item in previous("list")})


if __name__ == "__main__":
    unittest.main(verbosity=2)
