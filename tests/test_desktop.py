"""Loopback acceptance tests for the optional Lab UI. No browser or provider."""
import csv
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from argos_research_lab import dataset
from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager


ROOT = Path(__file__).resolve().parents[1]


class DesktopTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.temp)))
        self.workspace = self.temp / "workspace"
        self.manager = TaskManager(self.workspace, ROOT / "projects")
        self.httpd = self.enterContext(server(self.manager))
        self.address = urlsplit(self.httpd.url)
        self.assertEqual(self.address.hostname, "127.0.0.1")
        self.thread = Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.recipe = {"source": {"interval": "5m", "days": 1}, "training": {"epochs": 1, "seed": 7}}
        self.recipe_file = self.temp / "recipe.json"
        self.recipe_file.write_text(json.dumps(self.recipe), encoding="utf-8")

    def stop(self):
        self.httpd.shutdown()
        self.thread.join(5)
        worker = self.httpd.session.running
        if worker:
            worker.join(10)
            self.assertFalse(worker.is_alive())

    def cli(self, *args):
        result = subprocess.run([sys.executable, "-B", "-m", "argos_research_lab",
                                 "--workspace", str(self.workspace), *args], cwd=ROOT, timeout=30,
                                env=dict(os.environ, TEMP=str(self.temp), TMP=str(self.temp),
                                         TMPDIR=str(self.temp)), capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        return json.loads(result.stdout)

    def request(self, body=None, *, route="/api", expected=200, override=None):
        headers = {"Origin": "http://" + self.address.netloc, "Content-Type": "application/json",
                   "X-Lab": self.address.fragment}
        for key, value in (override or {}).items():
            if value is None:
                headers.pop(key, None)
            else:
                headers[key] = value
        payload = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
        conn = HTTPConnection(self.address.hostname, self.address.port, timeout=10)
        try:
            conn.request("GET" if body is None else "POST", route, payload, headers)
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, expected)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertEqual(response.getheader("X-Content-Type-Options"), "nosniff")
            self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
            self.assertNotIn(self.address.fragment.encode(), raw)
            return json.loads(raw) if response.getheader("Content-Type").startswith("application/json") else raw
        finally:
            conn.close()

    def wait(self, state="done"):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            task = self.request({"cmd": "status"})
            if task["state"] != "running":
                self.assertEqual(task["state"], state, task.get("error"))
                return task.get("result", task)
            sleep(.01)
        self.fail("Lab task did not stop")

    def work(self, cmd, state="done", **args):
        started = self.request(dict(cmd=cmd, **args))
        self.assertEqual(started["state"], "running")
        return self.wait(state)

    def test_cli_and_window_match_preview_training_replay_and_net_metrics(self):
        preview = self.work("preview", recipe=self.recipe)
        self.assertEqual(preview, self.cli("preview", "--recipe", self.recipe_file))
        job = self.work("train", recipe=self.recipe, expected=preview["fingerprint"])
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["spec"], preview["conditions"])
        replay = self.work("replay", recipe=self.recipe, id=job["id"])
        self.assertEqual(replay["fingerprint"], preview["fingerprint"])
        exported = self.cli("portfolio", job["id"], "--recipe", self.recipe_file)
        self.assertEqual(replay["policy"], exported["shared_q"])
        self.assertEqual(replay["hold"], exported["hold"])
        score = self.cli("evaluate", job["id"], "--recipe", self.recipe_file)
        self.assertEqual(replay["metrics"], score["metrics"])
        self.assertEqual(score["training_steps"], 0)
        self.assertEqual(score["refits"], 0)
        self.assertEqual(score, self.work("score", recipe=self.recipe, id=job["id"]))

    def test_changed_recipe_is_rejected_before_training(self):
        preview = self.work("preview", recipe=self.recipe)
        modified = dict(self.recipe, account={"fee_bps": 25})
        self.work("train", state="failed", recipe=modified, expected=preview["fingerprint"])
        self.assertEqual(self.manager.registry.list(), [])

    def test_static_files_and_session_host_origin_boundaries(self):
        for route in ("/", "/lab.css", "/lab.js"):
            body = self.request(route=route, override={"X-Lab": None})
            self.assertTrue(body)
        self.request(route="/api", expected=404)
        self.request(route="/", override={"Host": "example.invalid"}, expected=404)
        self.request({"cmd": "info"}, route="/", expected=403)
        for headers in ({"Host": "example.invalid"}, {"Origin": "https://example.invalid"},
                        {"Origin": None}, {"Origin": "null"}, {"X-Lab": None}, {"X-Lab": "wrong"},
                        {"X-Lab": "é"}, {"Content-Type": "text/plain"}, {"Content-Type": None}):
            with self.subTest(headers=headers):
                self.request({"cmd": "info"}, override=headers, expected=403)
        self.assertEqual(self.request({"cmd": "status"})["state"], "idle")

    def test_trust_requires_authorized_session_and_reviewed_fingerprint(self):
        reviewed = self.request({"cmd": "review", "id": "basic"})
        self.assertIn("Algorithm", reviewed["source"])
        action = dict(cmd="trust", id="basic", digest=reviewed["project"]["digest"])
        self.request(action, override={"X-Lab": "invalid"}, expected=403)
        self.request(dict(action, digest="0" * 64), expected=400)

        def trusted():
            return next(p["trusted"] for p in self.request({"cmd": "info"})["projects"]
                        if p["id"] == "basic")

        self.assertFalse(trusted())
        self.assertEqual(self.request(action), reviewed["project"])
        self.assertTrue(trusted())
        self.assertEqual(self.manager.registry.list(), [])

    def test_malformed_commands_cannot_change_state(self):
        for payload in (b'{"cmd":"info","cmd":"exit"}', b"{", b"[]", b"{}"):
            self.request(payload, expected=400)
        self.request(b"", expected=413)
        self.request(b"", expected=413, override={"Content-Length": str(256 * 1024 + 1)})
        self.assertEqual(self.request({"cmd": "status"})["state"], "idle")

    def test_busy_blocks_second_job_but_status_is_available(self):
        entered, release = Event(), Event()

        def wait_for_test(recipe):
            entered.set()
            self.assertTrue(release.wait(8))
            return {"ok": True}

        with patch.object(self.httpd.session.studies, "preview", side_effect=wait_for_test):
            try:
                self.request({"cmd": "preview", "recipe": self.recipe})
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.request({"cmd": "status"})["cmd"], "preview")
                self.request({"cmd": "train", "recipe": self.recipe, "expected": "0"*64}, expected=400)
                self.assertEqual(self.request({"cmd": "info"})["jobs"], [])
            finally:
                release.set()
            self.assertEqual(self.wait(), {"ok": True})
        self.assertIn("conditions", self.work("preview", recipe=self.recipe))

    def test_imports_accept_local_basename_only_even_in_batch(self):
        rows = dataset.synthetic(interval="5m", days=1)
        path = self.httpd.session.imports / "input.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.assertIn("fingerprint", self.work("preview", recipe={
            "source": {"type": "csv", "path": path.name}}))
        outside = self.workspace / "outside.csv"
        outside.write_bytes(path.read_bytes())
        for filename in ("../outside.csv", str(path), str(outside), "input.json", "absent.csv"):
            self.work("preview", state="failed", recipe={"source": {"type": "csv", "path": filename}})
        self.work("batch_plan", state="failed", recipes=[{"features": str(self.recipe_file)}], seeds=[42])
        self.assertFalse(self.manager.registry.list())

    def test_cli_batch_and_browser_share_the_same_saved_ids(self):
        plan = self.work("batch_plan", recipes=[self.recipe], seeds=[1, 2])
        self.assertEqual(plan, self.cli("batch", "status", "--id", plan["id"]))
        complete = self.cli("batch", "run", "--id", plan["id"])
        self.assertEqual(complete, self.work("batch_status", id=plan["id"]))
        self.assertEqual(complete, self.work("batch_run", id=plan["id"]))
        self.assertEqual(len(self.manager.registry.list()), 2)
        self.assertEqual(self.work("batch_compare", id=plan["id"]),
                         self.cli("batch", "compare", "--id", plan["id"]))
