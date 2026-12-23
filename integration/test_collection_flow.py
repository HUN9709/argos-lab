"""Lab HTTP → quote host → market store → training, over loopback only."""
from contextlib import contextmanager, nullcontext
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from argos_research_lab.desktop import server
from argos_research_lab.runtime import TaskManager

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent))
from app import argos_lab_dataset_host as host


class CollectionFlow(unittest.TestCase):
    @contextmanager
    def app(self):
        with server(TaskManager(self.workspace, LAB / "projects")) as httpd:
            self.addr = urlsplit(httpd.url)
            self.assertEqual("127.0.0.1", self.addr.hostname)
            worker = Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            worker.start()
            try:
                yield
            finally:
                self.api("exit")
                worker.join(5)
                self.assertFalse(worker.is_alive())

    def api(self, cmd, expected_http=200, **args):
        headers = {"Origin": "http://" + self.addr.netloc, "X-Lab": self.addr.fragment,
                   "Content-Type": "application/json"}
        conn = HTTPConnection(self.addr.hostname, self.addr.port, timeout=5)
        try:
            conn.request("POST", "/api", json.dumps(dict(cmd=cmd, **args)).encode(), headers)
            response = conn.getresponse()
            payload = response.read()
            self.assertNotIn(b"fixture-only", payload)
            self.assertEqual(expected_http, response.status, payload[:250])
            return json.loads(payload)
        finally:
            conn.close()

    def wait(self, cmd, target):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            result = self.api(cmd)
            if result["state"] != "running":
                self.assertEqual(target, result["state"], result)
                return result
            sleep(.01)
        self.fail(f"timeout waiting for {cmd}")

    def work(self, cmd, **args):
        self.assertEqual("running", self.api(cmd, **args)["state"])
        return self.wait("status", "done")["result"]

    def test_collect_reopen_reuse_check_train_and_replay(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory())) / "lab"
        connect = socket.socket.connect

        def loopback(sock, address):
            self.assertEqual((self.addr.hostname, self.addr.port), address)
            return connect(sock, address)

        self.enterContext(patch.object(socket.socket, "connect", loopback))
        self.enterContext(patch.object(host, "_exclusive", return_value=nullcontext()))
        stub = SimpleNamespace(enabled=True, read=lambda: ("fixture-only-key", "fixture-only-secret"))
        vault = self.enterContext(patch.object(host, "_vault", return_value=stub))
        kr = host.quotes.kr
        self.enterContext(patch.object(kr.kiwoom.KiwoomMock, "_pace", return_value=None))
        response = dict(return_code=0, token="fixture-only-token", token_type="Bearer", expires_dt="20990101000000")
        auth = self.enterContext(patch.object(kr.kiwoom, "_request", return_value=(response, {})))

        def page(token, symbol, day, size, key):
            self.assertEqual(("fixture-only-token", 5, ""), (token, size, key))
            return [dict(stk_cd=symbol, cntr_tm=day.replace("-", "") + f"09{t:02d}00",
                         open_pric="+100", high_pric="140", low_pric="-99", cur_prc=str(100 + t),
                         trde_qty="7") for t in range(25, -1, -5)], ""

        chart = self.enterContext(patch.object(kr, "_chart", side_effect=page))
        calendar = {f"2025-03-0{i}": ["09:00", "09:30"] for i in (4, 5, 6)}
        query = dict(provider="kiwoom_kr", symbols=["005930", "000660"], start="2025-03-04",
                     end="2025-03-06", interval="5m", max_pages=6, calendar=calendar, mode="persistent")
        with self.app():
            review = self.api("dataset_plan", query=query)
            self.assertEqual((36, 6), (review["expected_rows"], review["estimated_pages"]))
            self.api("collect_start", token=review["token"], fingerprint=review["fingerprint"],
                     confirmed=False, expected_http=400)
            vault.assert_not_called()
            review = self.api("dataset_plan", query=query)
            grant = dict(token=review["token"], fingerprint=review["fingerprint"], confirmed=True)
            self.api("collect_start", **grant)
            result = self.wait("collect_status", "complete")
            self.api("collect_start", **grant, expected_http=400)
            ref = result["dataset_id"]
            self.assertEqual((6, 36), (result["pages"], result["report"]["count"]))
            self.assertEqual([ref], [d["id"] for d in self.api("info")["datasets"]])

        with self.app():
            review = self.api("dataset_plan", query=dict(query, saved=[ref]))
            self.assertEqual((0, 36), (review["estimated_pages"], review["stored_rows"]))
            self.api("collect_start", token=review["token"], fingerprint=review["fingerprint"], confirmed=True)
            result = self.wait("collect_status", "complete")
            self.assertEqual((0, ref), (result["pages"], result["dataset_id"]))
            check = self.api("dataset_check", id=ref)
            self.assertEqual(calendar, check["meta"]["calendar"])
            compatible = {row["id"] for row in check["algorithms"] if row["compatible"]}
            self.assertLessEqual({"shared_q", "ppo", "recurrent_ppo", "staged_ppo"}, compatible)
            recipe = dict(source=dict(type="saved", id=ref), selection=check["selection"],
                          training=dict(epochs=1, seed=4))
            preview = self.work("preview", recipe=recipe)
            job = self.work("train", expected=preview["fingerprint"], recipe=recipe)
            self.assertEqual(("succeeded", ref), (job["status"], job["detail"]["saved"]))

        with self.app():
            replay = self.work("replay", id=job["id"], recipe=recipe)
            self.assertEqual(preview["fingerprint"], replay["fingerprint"])
            self.assertEqual("shared_q", replay["name"])
            vault.assert_called_once_with("kiwoom_kr")
            self.assertEqual((1, 6), (auth.call_count, chart.call_count))
        self.assertFalse(any(b"fixture-only" in path.read_bytes()
                             for path in self.workspace.rglob("*") if path.is_file()))
