"""Network-free integration of the standalone Lab host and ARGOS HTTP adapters."""
from contextlib import closing, nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent))
from app import argos_lab_dataset_host as host
from argos_research_lab.collection import Collection
from argos_research_lab.feeds import collect, plan
from argos_research_lab.storage import Storage


DAY = "2025-03-04"
LEDGER = "a" * 32
TOKEN = dict(return_code=0, token="test-only-token", token_type="Bearer", expires_dt="20990101000000")


def query(provider="kiwoom_kr", **kwargs):
    return plan(provider, ["005930" if provider == "kiwoom_kr" else "AAPL"], DAY, DAY, **kwargs)


def chart(at):
    return dict(cntr_tm="20250304" + at, bus_dt="20250304", open_pric="+101", high_pric="-102",
                low_pric="100", cur_prc="101", trde_qty="6")


class DatasetHost(unittest.TestCase):
    def setUp(self):
        # Isolate the default profile, vault, and every network adapter before opening a bridge.
        self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(self.tmp)))
        self.db = self.tmp / "ARGOS" / "paper.sqlite3"
        self.db.parent.mkdir()
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE account(id INTEGER PRIMARY KEY, account_id TEXT)")
            db.execute("INSERT INTO account VALUES(1,?)", (LEDGER,))
        self.targets = []

        def fake_read(vault):
            self.targets.append(vault.target)
            if "/alpaca/" in vault.target:
                return "1234PK" + "A" * 16, "T" * 32
            return "1234" + "A" * 32, "T" * 32

        self.enterContext(patch.object(host.CredentialStore, "read", fake_read))
        if os.name == "nt":
            # Exercise the real kernel guard under an isolated name. Tests should
            # not block the user's Lab or another concurrently running suite.
            acquire, prefix = host._exclusive, "test-" + uuid4().hex + "-"
            self.enterContext(patch.object(host, "_exclusive", lambda name: acquire(prefix + name)))
        else:
            self.enterContext(patch.object(host, "_exclusive", return_value=nullcontext()))
            self.enterContext(patch.object(sys, "platform", "win32"))
        self.calls, self.responses, self.continuations = [], [], []
        modules = (host.quotes.kr.kiwoom, host.quotes.ku, host.quotes.ap)
        for module in modules:
            self.enterContext(patch.object(module, "HTTPSConnection", self.transport))
        self.enterContext(patch.object(host.quotes.kr.kiwoom, "_context", return_value=None))
        self.enterContext(patch.object(host.quotes.ap, "_context", return_value=None))
        self.enterContext(patch.object(host.quotes.ap, "_next_call", 0))

    def transport(self, domain, **kwargs):
        conn = MagicMock()

        def request(method, path, body=None, headers=None):
            api = headers.get("api-id") if headers else None
            self.calls.append((domain, method, path.split("?")[0], api))
            response = conn.getresponse.return_value.__enter__.return_value
            response.status, data, *cursor = self.responses.pop(0)
            if api:
                self.continuations.append((headers["cont-yn"], headers["next-key"]))
            fields = {"api-id": api}
            if cursor:
                fields.update({"cont-yn": "Y", "next-key": cursor[0]})
            response.read.return_value = json.dumps(data).encode()
            response.getheader.side_effect = fields.get

        conn.request.side_effect = request
        return conn

    def run_collection(self, p):
        with host.open_bridge(p, fingerprint=p["fingerprint"], cancel=Event()) as bridge:
            self.assertFalse(hasattr(bridge, "client"))
            self.assertFalse(hasattr(bridge, "account"))
            result = collect(p, bridge, store=Storage(self.tmp / "lab"), mode="persistent")
            self.assertNotIn("test-only-token", json.dumps(result))
            self.assertNotIn("T" * 32, json.dumps(result))
        self.assertEqual("guard", collect(p, bridge)["report"]["state"])
        return result

    def test_kr_readonly_profile_and_one_checked_chart(self):
        before = self.db.read_bytes()
        p = query(interval="5m", calendar={DAY: ["09:00", "09:05"]})
        self.responses = [(200, TOKEN), (200, dict(return_code=0, stk_cd="005930",
                                                 stk_min_pole_chart_qry=[chart("090000")]))]
        result = self.run_collection(p)
        self.assertEqual("complete", result["report"]["state"])
        self.assertEqual(int(datetime.fromisoformat(DAY + "T09:05+09:00").timestamp()), result["rows"][0]["ts"])
        self.assertEqual(before, self.db.read_bytes())
        scope = host.open_scope(self.db, readonly=True)
        binding = host.policy.fingerprint("feed.v1", scope.context("feed").namespace("history"), LEDGER)
        self.assertEqual(["ARGOS/KiwoomMock/" + binding], self.targets)
        self.assertEqual([("mockapi.kiwoom.com", "POST", "/oauth2/token", None),
                          ("mockapi.kiwoom.com", "POST", "/api/dostk/chart", "ka10080")], self.calls)

    def test_kiwoom_us_paper_exchange_and_chart_only(self):
        candle = dict(chart("093000"), cur_prc="-100.0123")
        self.responses = [(200, TOKEN), (200, dict(return_code=0, list=[dict(stk_cd="AAPL", stex_tp="ND")])),
                          (200, dict(return_code=0, stk_cd="AAPL", result_list=[candle]))]
        result = self.run_collection(query("kiwoom_us"))
        self.assertEqual("partial", result["report"]["state"])
        self.assertEqual(1000123, result["rows"][0]["close"])
        self.assertEqual([host.USKeys(self.db, "kiwoom").target], self.targets)
        self.assertEqual([("mockapi.kiwoom.com", "POST", "/oauth2/token", None),
                          ("mockapi.kiwoom.com", "POST", "/api/us/stkinfo", "usa10098"),
                          ("mockapi.kiwoom.com", "POST", "/api/us/chart", "usa06011")], self.calls)

    def test_kr_collection_preview_to_paged_persistent_storage_and_reuse(self):
        calendar = {DAY: ["09:00", "09:03"]}
        request = dict(provider="kiwoom_kr", symbols=["005930"], start=DAY, end=DAY,
                       max_pages=2, calendar=calendar, mode="persistent")
        def page(*times):
            return dict(return_code=0, stk_cd="005930", stk_min_pole_chart_qry=[chart(t) for t in times])
        self.responses = [(200, TOKEN), (200, page("090200", "090100"), "test-cursor"),
                          (200, page("090100", "090000"))]
        delays = []
        clock = SimpleNamespace(monotonic=lambda: 0, sleep=delays.append)
        self.enterContext(patch.object(host.quotes.kr.kiwoom, "time", clock))
        store = Storage(self.tmp / "lab")
        with closing(Collection(store, None)) as worker:
            review = worker.preview(request)
            self.assertEqual([], self.targets)
            worker.start(review["token"], review["fingerprint"], True)
            worker._worker.join(10)
            job = worker.status()
            self.assertEqual("complete", job["state"], job)
            self.assertEqual(1, job["report"]["duplicates"])
            self.assertEqual([1.05], delays)
            self.assertEqual([("N", ""), ("Y", "test-cursor")], self.continuations)
            self.assertNotIn("test-cursor", json.dumps(job))
            with store.open(job["dataset_id"]) as rows:
                self.assertEqual(3, len(rows))
            review = worker.preview(dict(request, saved=[job["dataset_id"]]))
            self.assertEqual(0, review["missing_rows"])
            worker.start(review["token"], review["fingerprint"], True)
            worker._worker.join(10)
            self.assertEqual("complete", worker.status()["state"])
            self.assertEqual(1, len(self.targets))
            self.assertEqual(3, len(self.calls))

    def test_kiwoom_us_continuation_reuses_token_observes_limit_and_pacing(self):
        def pages():
            return [(200, TOKEN), (200, dict(return_code=0, list=[dict(stk_cd="AAPL", stex_tp="ND")])),
                    (200, dict(return_code=0, stk_cd="AAPL", result_list=[chart("093100")]), "next-chart"),
                    (200, dict(return_code=0, stk_cd="AAPL", result_list=[chart("093000")]))]
        delays = []
        clock = SimpleNamespace(monotonic=lambda: 0, sleep=delays.append)
        self.enterContext(patch.object(host.quotes.ku, "time", clock))
        self.responses = pages()
        result = self.run_collection(query("kiwoom_us", max_pages=2))
        self.assertEqual("limit", result["report"]["state"])
        self.assertEqual([], result["rows"])
        self.assertEqual(1, len(self.responses))
        self.responses = pages()
        result = self.run_collection(query("kiwoom_us", max_pages=3))
        self.assertEqual(2, len(result["rows"]))
        self.assertEqual(3, result["report"]["pages"])
        self.assertEqual([1.05], delays)
        self.assertEqual([("N", ""), ("N", ""), ("Y", "next-chart")], self.continuations[-3:])
        self.assertNotIn("next-chart", json.dumps(result))

    def test_alpaca_paper_calendar_and_iex_only(self):
        bar = dict(t=DAY + "T14:30:00Z", o=100, h=101, l=99, c=100.2244, v=2)
        self.responses = [(200, [dict(date=DAY, open="09:30", close="16:00")]),
                          (200, dict(symbol="AAPL", bars=[bar]))]
        result = self.run_collection(query("alpaca"))
        self.assertEqual("partial", result["report"]["state"])
        self.assertEqual(1002244, result["rows"][0]["close"])
        self.assertEqual([host.USKeys(self.db, "alpaca").target], self.targets)
        self.assertEqual([("paper-api.alpaca.markets", "GET", "/v2/calendar", None),
                          ("data.alpaca.markets", "GET", "/v2/stocks/AAPL/bars", None)], self.calls)

    def test_guard_precedes_profile_and_token_and_revokes_on_cancel(self):
        p = query()
        stop = Event()
        stop.set()
        with patch.object(host, "_vault", side_effect=AssertionError):
            for plan_data, event in [(dict(p, symbols=["005380"]), Event()), (p, stop)]:
                with self.assertRaisesRegex(host.HostError, "guard"), host.open_bridge(
                        plan_data, fingerprint=p["fingerprint"], cancel=event):
                    self.fail()
        stop.clear()
        with host.open_bridge(p, fingerprint=p["fingerprint"], cancel=stop) as bridge:
            stop.set()
            self.assertEqual("guard", collect(p, bridge)["report"]["state"])
        self.assertEqual([], self.calls)

    def test_missing_profile_and_unavailable_key_never_contact_provider(self):
        p = query()
        with patch.object(host.CredentialStore, "read", side_effect=host.KeyErrorLocal("private")):
            with self.assertRaisesRegex(host.HostError, "^auth$"), host.open_bridge(
                    p, fingerprint=p["fingerprint"], cancel=Event()):
                self.fail()
        with patch.dict(os.environ, LOCALAPPDATA=str(self.tmp / "absent")):
            with self.assertRaisesRegex(host.HostError, "profile"), host.open_bridge(
                    p, fingerprint=p["fingerprint"], cancel=Event()):
                self.fail()
            self.assertFalse((self.tmp / "absent").exists())
        self.assertEqual([], self.targets)
        self.assertEqual([], self.calls)

    def test_rate_limit_does_not_retry_or_store_auth_payload(self):
        self.responses = [(200, TOKEN), (429, {"message": "private"})]
        result = self.run_collection(query())
        self.assertEqual("rate", result["report"]["state"])
        self.assertIsNone(result["report"]["saved"])
        self.assertEqual(2, len(self.calls))
        self.assertNotIn("private", json.dumps(result))

    @unittest.skipUnless(os.name == "nt", "Windows named mutex")
    def test_other_collectors_do_not_overlap_and_lease_is_released(self):
        provider = "test-" + uuid4().hex
        with host._exclusive(provider):
            with self.assertRaisesRegex(host.HostError, "busy"), host._exclusive(provider):
                self.fail()
        with host._exclusive(provider):
            pass
