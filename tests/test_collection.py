"""Dataset Manager quote jobs with no network, profile or credential access."""
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from argos_research_lab.collection import Collection
from argos_research_lab.market_data import INTERVALS
from argos_research_lab.storage import Storage

DAY = "2025-03-04"


def query(**changes):
    return {**dict(provider="kiwoom_kr", symbols=["005930"], start=DAY, end=DAY, max_pages=6,
                   interval="5m", calendar={DAY: ["09:00", "09:15"]}), **changes}


class CollectionTests(unittest.TestCase):
    def setUp(self):
        connect = self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.addCleanup(connect.assert_not_called)
        self.store = Storage(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.entered, self.fetched, self.exited, self.saved, self.rows = [], [], [], [], []
        self.handler = self.bars
        self.service = Collection(self.store, self.remember, self.on_saved, open_bridge=self.bridge)
        self.addCleanup(self.service.close)

    def remember(self, rows, plan):
        self.rows = rows
        return self.store.save(rows, "temporary")

    def on_saved(self, ref, plan, report):
        self.saved.append((ref, plan["calendar"], report["count"]))

    @contextmanager
    def bridge(self, plan, *, fingerprint, cancel):
        self.entered.append((plan, fingerprint, cancel))
        try:
            yield SimpleNamespace(provider=plan["provider"], fingerprint=fingerprint, fetch=self.handler)
        finally:
            self.exited.append(fingerprint)

    def bars(self, symbol, day, interval, exchange, opening, closing, limit):
        self.fetched.append((symbol, day, interval, exchange, limit))
        price = 101 if exchange == "KRX" else 101.2345
        rows = [dict(symbol=symbol, start_ts=t, open=101, close=price, high=102, low=99, volume=8)
                for t in range(opening, closing, INTERVALS[interval])]
        return dict(state="ok", pages=1 if exchange == "KRX" else 2, duplicates=0, rows=rows)

    def start(self, review):
        self.assertEqual("running", self.service.start(review["token"], review["fingerprint"], True)["state"])

    def wait(self, state):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = self.service.status()
            if result["state"] not in ("running", "cancelling"):
                self.assertEqual(state, result["state"], result)
                return result
            time.sleep(.005)
        self.fail("collector did not finish")

    def test_pending_confirmation_is_single_use_replaced_and_expiring(self):
        self.assertEqual("idle", self.service.status()["state"])
        stale = self.service.preview(query())
        fresh = self.service.preview(query(mode="persistent"))
        self.assertNotEqual(fresh["token"], stale["token"])
        with self.assertRaises(ValueError):
            self.start(stale)
        with self.assertRaises(ValueError):
            self.start(fresh)
        for invalid in (False, 1, "yes"):
            preview = self.service.preview(query())
            with self.assertRaises(ValueError):
                self.service.start(preview["token"], preview["fingerprint"], invalid)
        preview = self.service.preview(query())
        with self.assertRaises(ValueError):
            self.service.start(preview["token"], "f"*64, True)
        preview = self.service.preview(query())
        with patch("argos_research_lab.collection.monotonic", return_value=float("inf")):
            with self.assertRaises(ValueError):
                self.start(preview)
        self.assertEqual([], self.entered)

    def test_approved_scope_does_not_use_mutated_browser_fields_or_expose_rows(self):
        request = query()
        review = self.service.preview(request)
        request["symbols"][0] = "000660"
        review["calendar"].clear()
        review["mode"] = "persistent"
        self.start(review)
        result = self.wait("complete")
        plan, fingerprint, _ = self.entered[0]
        self.assertEqual(["005930"], plan["symbols"])
        self.assertEqual(fingerprint, review["fingerprint"])
        self.assertEqual([fingerprint], self.exited)
        self.assertEqual((1, 1, 1), (result["done"], result["total"], result["pages"]))
        self.assertTrue(result["dataset_id"].startswith("tmp-"))
        self.assertEqual([(result["dataset_id"], query()["calendar"], 3)], self.saved)
        self.assertEqual([], self.store.info()["items"])
        self.assertEqual(3, len(self.rows))
        body = json.dumps(result)
        for key in ('"rows"', '"open"', '"volume"', '"resume"', review["token"]):
            self.assertNotIn(key, body)
        with self.assertRaises(ValueError):
            self.start(review)
        self.assertEqual(1, len(self.entered))

    def test_partial_budget_resume_by_saved_id_then_no_host_for_full_coverage(self):
        request = query(mode="cache", symbols=["005930", "000660"], max_pages=1)
        review = self.service.preview(request)
        self.assertTrue(review["exceeds_budget"])
        self.start(review)
        result = self.wait("limit")
        self.assertEqual(1, result["pages"])
        self.assertEqual(3, result["report"]["missing_rows"])
        self.assertEqual([dict(symbol="005930", day=DAY, missing=3)], result["report"]["gaps"])
        request.update(mode="persistent", saved=[result["dataset_id"]])
        follow = self.service.preview(request)
        self.assertEqual(3, follow["stored_rows"])
        self.start(follow)
        result = self.wait("complete")
        self.assertEqual(6, result["report"]["count"])
        self.assertEqual(["000660", "005930"], [f[0] for f in self.fetched])
        ref = result["dataset_id"]
        request.update(saved=[ref])
        full = self.service.preview(request)
        self.assertEqual(0, full["estimated_pages"])
        self.start(full)
        replay = self.wait("complete")
        self.assertEqual((0, ref), (replay["pages"], replay["dataset_id"]))
        self.assertEqual(2, len(self.entered))
        with self.assertRaises(ValueError):
            self.service.preview(query(saved=[ref], interval="1m"))

    def test_kiwoom_us_and_alpaca_scale_separate_provenance_and_exchange(self):
        request = query(provider="kiwoom_us", symbols=["AAPL"], exchange="NASDAQ", interval="1m",
                        calendar={DAY: ["09:30", "09:33"]}, mode="persistent")
        self.start(self.service.preview(request))
        result = self.wait("complete")
        with self.store.open(result["dataset_id"]) as rows:
            self.assertEqual(1012345, rows[0]["close"])
        self.assertEqual("USD", result["report"]["currency"])
        request.update(provider="alpaca")
        with self.assertRaises(ValueError):
            self.service.preview(dict(request, saved=[result["dataset_id"]]))
        self.start(self.service.preview(request))
        alpaca = self.wait("complete")
        self.assertEqual(2, alpaca["pages"])
        self.assertNotEqual(result["report"]["provenance"], alpaca["report"]["provenance"])

    def test_gap_is_explicit_and_repaired_only_with_a_new_grant(self):
        def missing(*args):
            batch = self.bars(*args)
            batch["rows"].pop()
            return batch
        self.handler = missing
        self.start(self.service.preview(query(mode="cache")))
        result = self.wait("partial")
        self.assertEqual(1, result["report"]["missing_rows"])
        self.assertEqual(1, len(self.fetched))
        self.handler = self.bars
        self.start(self.service.preview(query(saved=[result["dataset_id"]])))
        self.assertEqual(2, self.wait("complete")["report"]["duplicates"])
        self.assertEqual(2, len(self.entered))

    def test_concurrent_requests_and_cancellation_drop_inflight_session(self):
        active, allowed = Event(), Event()
        def slow(*args):
            if self.fetched:
                active.set()
                allowed.wait(3)
            return self.bars(*args)
        self.handler = slow
        review = self.service.preview(query(symbols=["000660", "005930", "035420"]))
        self.start(review)
        try:
            self.assertTrue(active.wait(2))
            progress = self.service.status()
            self.assertEqual((1, 3, "005930"), (progress["done"], progress["total"], progress["symbol"]))
            with self.assertRaises(ValueError):
                self.start(review)
            with self.assertRaises(ValueError):
                self.service.preview(query())
            self.assertEqual("cancelling", self.service.cancel()["state"])
            self.assertTrue(self.entered[0][2].is_set())
        finally:
            allowed.set()
        result = self.wait("cancelled")
        self.assertEqual(2, result["pages"])
        self.assertEqual(3, result["report"]["count"])
        self.assertEqual({"000660"}, {r["symbol"] for r in self.rows})
        self.assertEqual(1, len(self.exited))
        self.service.close()
        with self.assertRaises(ValueError):
            self.service.preview(query())

    def test_provider_failure_no_leaks_and_no_retry(self):
        for code in ("rate", "unexpected-private-cursor"):
            def failure(*args):
                return dict(state=code, pages=1, raw="secret-response")
            self.handler = failure
            self.start(self.service.preview(query()))
            result = self.wait("failed")
            self.assertNotIn("unexpected-private-cursor", json.dumps(result))
            self.assertNotIn("secret-response", json.dumps(result))
            self.assertIsNone(result["dataset_id"])
        def denied(*args):
            error = ValueError("secret-token")
            error.code = "profile"
            raise error
        self.handler = denied
        self.start(self.service.preview(query()))
        result = self.wait("failed")
        self.assertIn("프로필", result["message"])
        self.assertNotIn("secret-token", json.dumps(result))
        self.assertEqual(3, len(self.entered))
        self.assertEqual([], self.saved)

    def test_budget_storage_failure_and_invalid_inputs(self):
        for changes in ({"provider": "live"}, {"secret": "x"}, {"mode": "file"},
                        {"max_pages": 1001}, {"symbols": ["005930", "005930"]}, {"saved": "id"}):
            with self.assertRaises(ValueError):
                self.service.preview(query(**changes))
        self.assertEqual([], self.entered)
        self.store.configure(max_bytes=1, free_bytes=0)
        self.start(self.service.preview(query(mode="persistent")))
        result = self.wait("failed")
        self.assertIn("저장소", result["message"])
        self.assertIsNone(result["dataset_id"])
        self.assertEqual([], self.store.info()["items"])
