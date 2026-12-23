"""Existing ARGOS parser integration. No actual sockets, vaults, tokens or accounts."""

from datetime import datetime
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent))
from app import argos_lab_quotes as host
from argos_research_lab.feeds import collect, plan
from argos_research_lab.storage import Storage


DAY = "2025-03-04"


def chart(at="090000", **changes):
    row = dict(cntr_tm="20250304" + at, open_pric="+101", high_pric="-102", low_pric="99",
               cur_prc="101", trde_qty="7")
    return {**row, **changes}


def domestic(*rows, symbol="005930", cursor=""):
    return dict(body=dict(stk_cd=symbol, stk_min_pole_chart_qry=list(rows)), next=cursor)


def request(provider="kiwoom_kr", **options):
    code = "005930" if provider == "kiwoom_kr" else "AAPL"
    return plan(provider, [code], DAY, DAY, **options)


def fixture(provider, pages, **options):
    return collect(request(provider, **options), host.fixture(provider, pages))


def calendar():
    return dict(body=[dict(date=DAY, open="09:30", close="16:00")])


def alpaca(at="14:30", price=100.3333, token=None):
    bar = dict(t=DAY + "T" + at + ":00Z", o=101, h=102, l=99, c=price, v=3)
    return dict(body=dict(symbol="AAPL", bars=[bar], next_page_token=token))


class QuoteIntegration(unittest.TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch.object(socket.socket, "connect", side_effect=AssertionError))
        self.addCleanup(self.connect.assert_not_called)

    def test_domestic_pagination_overlap_close_clock_and_no_cursor_retention(self):
        pages = [domestic(chart("090200"), chart("090100"), cursor="opaque-example"),
                 domestic(chart("090100"), chart())]
        with patch.object(host.kr, "_bar", wraps=host.kr._bar) as parse:
            result = fixture("kiwoom_kr", pages)
        self.assertEqual(4, parse.call_count)
        self.assertEqual(2, result["report"]["pages"])
        self.assertEqual(1, result["report"]["duplicates"])
        self.assertEqual(3, len(result["rows"]))
        self.assertEqual("partial", result["report"]["state"])
        self.assertEqual(387, result["report"]["missing_rows"])
        self.assertEqual(int(datetime.fromisoformat(DAY + "T09:01+09:00").timestamp()),
                         result["rows"][0]["ts"])
        self.assertNotIn("opaque-example", json.dumps(result))

    def test_domestic_conflicting_overlap_wrong_symbol_and_cursor_cycle(self):
        for pages in ([domestic(chart("090100"), cursor="n"), domestic(chart("090100", trde_qty=9))],
                      [domestic(chart(), symbol="005380")],
                      [domestic(chart("090200"), cursor="n"), domestic(chart("090100"), cursor="n")]):
            result = fixture("kiwoom_kr", pages)
            self.assertEqual([], result["rows"])
            self.assertIn(result["report"]["state"], ("response", "pagination"))

    def test_kiwoom_us_uses_venue_lookup_and_eastern_candle_parser(self):
        venue = dict(body={"list": [dict(stk_cd="AAPL", stex_tp="ND")]})
        page = dict(body=dict(stk_cd="AAPL", result_list=[
            chart("093000", bus_dt="20250304", cur_prc="-100.0315")]))
        with patch.object(host.ku, "_candle", wraps=host.ku._candle) as parse:
            result = fixture("kiwoom_us", [venue, page])
        self.assertEqual(1, parse.call_count)
        row, = result["rows"]
        self.assertEqual(1000315, row["close"])
        self.assertEqual(int(datetime.fromisoformat(DAY + "T14:31+00:00").timestamp()), row["ts"])
        self.assertEqual("exchange", fixture("kiwoom_us", [venue, page], exchange="NYSE")["report"]["state"])

    def test_iex_pages_original_precision_calendar_and_rate_limit(self):
        pages = [calendar(), alpaca(token="next-example"), alpaca("14:31")]
        with patch.object(host.ap, "_bar", wraps=host.ap._bar) as parse:
            result = fixture("alpaca", pages)
        self.assertEqual(2, parse.call_count)
        self.assertEqual(1003333, result["rows"][0]["close"])
        self.assertEqual(3, result["report"]["pages"])
        self.assertEqual("response", fixture("alpaca", [calendar(), alpaca(price=100.12345)])["report"]["state"])
        mismatch = fixture("alpaca", pages, calendar={DAY: ["09:30", "13:00"]})
        self.assertEqual("calendar", mismatch["report"]["state"])
        self.assertEqual("limit", fixture("alpaca", pages, max_pages=2)["report"]["state"])
        self.assertEqual("rate", fixture("alpaca", [calendar(), dict(status=429)])["report"]["state"])

    def test_mid_chain_stop_and_retry_do_not_skip_or_leak_provider_tokens(self):
        query = request()
        first = domestic(chart("090100"), cursor="private-cursor")
        for code, reason in ((401, "auth"), (403, "permission"), (429, "rate")):
            bridge = host.fixture("kiwoom_kr", [first, dict(status=code)])
            result = collect(query, bridge)
            self.assertEqual(reason, result["report"]["state"])
            self.assertEqual(2, result["report"]["pages"])
            self.assertNotIn("private-cursor", json.dumps(result))
            retry = collect(query, host.fixture("kiwoom_kr", [first, domestic(chart())]),
                            resume=result["resume"])
            self.assertEqual(2, len(retry["rows"]))
            self.assertIsNone(retry["resume"])

    def test_same_us_venue_cannot_reuse_other_feed(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = Storage(root)
        result = collect(request("alpaca"), host.fixture("alpaca", [calendar(), alpaca()]),
                         store=store, mode="cache")
        receipt = result["report"]["saved"]
        other = request("kiwoom_us")["provenance"]
        for saved in (receipt, dict(receipt, provenance=other)):
            with self.assertRaises(ValueError):
                request("kiwoom_us", saved=[saved], store=store)

    def test_approval_precedes_any_owner_or_key_access(self):
        for provider in ("alpaca", "kiwoom_kr", "kiwoom_us"):
            p = request(provider)
            for args in ({}, {"confirmed": True}, {"confirmed": 1, "fingerprint": p["fingerprint"]},
                         {"confirmed": True, "fingerprint": "0" * 64}):
                owner = Mock()
                with self.assertRaises(ValueError), host.approved(p, feed=owner, us=owner, **args):
                    self.fail("no user confirmation")
                self.assertEqual([], owner.mock_calls)
            edited = dict(p, symbols=["OTHER"])
            with self.assertRaises(ValueError), host.approved(edited, confirmed=True, fingerprint=p["fingerprint"]):
                self.fail("changed request")

    def test_approved_domestic_test_double_has_no_account_methods_and_expires(self):
        # Uninitialized adapter shell. Replace the HTTP layer before use.
        adapter = object.__new__(host.kr.kiwoom.KiwoomMock)
        owner = SimpleNamespace(active="idle", closed=False, backfill=False, lock=RLock(),
                                vault=SimpleNamespace(enabled=True, read=Mock(side_effect=AssertionError)),
                                client=adapter, factory=host.kr.kiwoom.KiwoomMock)
        p = request()
        with patch.object(host.kr, "_page", return_value=([chart()], "")) as page:
            with host.approved(p, confirmed=True, fingerprint=p["fingerprint"], feed=owner) as bridge:
                self.assertFalse(hasattr(bridge, "account"))
                self.assertFalse(hasattr(bridge, "client"))
                self.assertEqual("guard", bridge.fetch("005380", DAY, "1m", "KRX", 0, 1, 1)["state"])
                result = collect(p, bridge)
                self.assertEqual(1, len(result["rows"]))
                self.assertTrue(owner.backfill)
            self.assertEqual("guard", collect(p, bridge)["report"]["state"])
            self.assertFalse(owner.backfill)
            page.assert_called_once()
            owner.vault.read.assert_not_called()

    def test_approved_us_client_injection_checks_cancellation_and_only_reads_market_paths(self):
        adapter = object.__new__(host.ap.AlpacaUS)
        adapter._get = Mock(side_effect=[calendar()["body"], alpaca(price="100.0001")["body"]])
        owner = SimpleNamespace(active="idle", closed=False, enabled=True, lock=RLock(), context_busy=False,
                                adapters={"alpaca": host.ap.AlpacaUS}, _guard=lambda: True,
                                _client=Mock(return_value=adapter))
        p = request("alpaca")
        cancel = Event()
        with host.approved(p, confirmed=True, fingerprint=p["fingerprint"], us=owner, cancel=cancel) as bridge:
            self.assertEqual(1, len(collect(p, bridge)["rows"]))
            cancel.set()
            self.assertEqual("guard", collect(p, bridge)["report"]["state"])
        self.assertEqual(["calendar", "bars"], [call.args[0] for call in adapter._get.call_args_list])
        self.assertFalse(owner.context_busy)

    def test_cli_saved_page_inspection_prints_only_summary(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        query, path = root / "query.json", root / "pages.json"
        query.write_text(json.dumps(dict(provider="kiwoom_kr", symbols=["005930"], start=DAY, end=DAY)))
        path.write_text(json.dumps([domestic(chart())]))
        cmd = [sys.executable, "-B", "-m", "argos_research_lab", "--workspace", str(root / "lab"),
               "feed", str(query), "--responses", str(path)]
        result = subprocess.run(cmd, cwd=LAB, capture_output=True, timeout=20)
        self.assertEqual(0, result.returncode, result.stderr[-500:])
        report = json.loads(result.stdout)
        self.assertEqual(1, report["count"])
        self.assertNotIn("rows", report)
        self.assertNotIn("open_pric", str(report))
