"""Tray actions must stay scoped to the active Lab session."""
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import patch, Mock
import tempfile

from argos_research_lab import tray
from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager
from argos_research_lab.study import load_recipe


ROOT = Path(__file__).resolve().parents[1]


class TrayTests(TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.tmp)))
        self.http = self.enterContext(server(TaskManager(self.tmp / "lab", ROOT / "projects")))
        self.app = self.http.session

    def wait(self):
        self.app.running.join(12)
        task = self.app.call("status", {})
        self.assertEqual(task["state"], "done", task.get("error"))
        return task["result"]

    def test_duplicate_does_not_serve_another_window(self):
        icon = Mock()
        icon.start.return_value = False
        with patch.object(self.http, "serve_forever") as serve:
            tray.run(self.http, True, factory=lambda key, send: icon)
        serve.assert_not_called()
        icon.close.assert_called_once()

    def test_open_same_session_and_stop(self):
        handles, opens = Queue(), Queue()
        icon = Mock()
        def factory(key, send):
            handles.put((key, send))
            return icon
        def launch(url):
            opens.put(url)
            return True
        worker = Thread(target=tray.run, args=(self.http, False),
                        kwargs={"factory":factory, "opener":launch}, daemon=True)
        worker.start()
        key, action = handles.get(timeout=2)
        try:
            self.assertEqual(key, tray.workspace_key(self.app.manager.workspace))
            self.assertTrue(opens.empty())
            for _ in range(2):
                action("open")
                self.assertEqual(opens.get(timeout=2), self.http.url)
        finally:
            action("exit")
            worker.join(4)
        self.assertFalse(worker.is_alive())
        icon.close.assert_called_once()
        self.assertTrue(self.app.closing)
        self.assertNotIn(self.http.url.split("#")[-1], str(icon.update.call_args_list))

    def test_batch_pause_resume_at_item_boundary(self):
        recipe = load_recipe(ROOT/"recipes/shared-q.json")
        self.app.call("batch_plan", dict(recipes=[recipe], seeds=[4, 5]))
        bid = self.wait()["id"]
        held = Event()
        proceed = Event()
        execute = self.app.studies.execute
        def controlled(*args, **kwargs):
            held.set()
            self.assertTrue(proceed.wait(5))
            return execute(*args, **kwargs)
        with patch.object(self.app.studies, "execute", controlled):
            self.app.call("batch_run", {"id":bid})
            self.assertTrue(held.wait(5))
            self.app.control("pause")
            self.assertTrue(self.app.activity()["pausing"])
            proceed.set()
            halfway = self.wait()
        self.assertEqual(halfway["completed"], 1)
        self.app.call("batch_list", {})
        self.wait()
        self.assertEqual(self.app.activity()["control"], "resume")
        self.app.control("resume")
        done = self.wait()
        self.assertEqual(done["completed"], 2)
        self.assertEqual(halfway["items"][0]["run_id"], done["items"][0]["run_id"])
        self.assertIsNone(self.app.activity()["control"])

    def test_finish_drains_existing_work_and_refuses_new_jobs(self):
        running, finish, shutdown = Event(), Event(), Event()
        def study(*_):
            running.set()
            return finish.wait(5)
        http = Mock()
        http.shutdown.side_effect = shutdown.set
        with patch.object(self.app, "_execute", study):
            self.app.call("train", dict(recipe={}))
            self.assertTrue(running.wait(3))
            self.assertIsNone(self.app.activity()["control"])
            self.app.finish(http)
            self.app.finish(http)
            self.assertFalse(shutdown.is_set())
            with self.assertRaises(ValueError):
                self.app.call("preview", {})
            finish.set()
            self.assertTrue(shutdown.wait(3))
            self.assertTrue(self.wait())
            http.shutdown.assert_called_once()

    def test_invalid_request_and_expired_control(self):
        for action in ("pause", "resume", "exit", "order"):
            with self.assertRaises(ValueError):
                self.app.control(action)
        with self.assertRaises(ValueError):
            self.app.call("train", dict(recipe=[]))
        self.assertFalse(self.app.activity()["busy"])

    def test_gpu_missing_and_worker_peak_are_distinct(self):
        state = dict(self.app.activity(), cmd="train", busy=True, total=4, done=2, vram=3*1048576)
        self.assertIn("2/4", tray.label(state))
        self.assertIn("최대 VRAM 3 MiB", tray.label(state))
        self.assertNotIn("전체", tray.label(state))
        self.assertIn("전체 0%", tray.label(state, 0))
        with patch.dict(tray.os.environ, {"SystemRoot":str(self.tmp)}):
            self.assertIsNone(tray.gpu_percent())
        with patch.object(Path, "is_file", return_value=True), patch.dict(tray.os.environ, {"SystemRoot":str(self.tmp)}):
            with patch.object(tray.subprocess, "run", return_value=Mock(stdout=b"N/A")):
                self.assertIsNone(tray.gpu_percent())
            with patch.object(tray.subprocess, "run", return_value=Mock(stdout=b"61\n")):
                self.assertEqual(tray.gpu_percent(), 61)
