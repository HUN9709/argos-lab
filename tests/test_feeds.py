"""LAB-07 independent planner, quota, saved coverage and 99-symbol replay."""

from collections import defaultdict
from pathlib import Path
import tempfile
import unittest

from argos_research_lab import dataset, portfolio
from argos_research_lab.artifacts import digest
from argos_research_lab.feeds import collect, plan
from argos_research_lab.market_data import FIELDS, synthetic
from argos_research_lab.storage import Storage


DAY = "2025-03-04"


class Synthetic:
    provider = "kiwoom_kr"

    def __init__(self, rows):
        self.groups = defaultdict(list)
        self.calls = []
        for row in rows:
            item = {k: row[k] for k in FIELDS}
            self.groups[row["symbol"]].append(dict(item, symbol=row["symbol"], start_ts=row["ts"] - 300))

    def fetch(self, symbol, day, interval, exchange, start, end, limit):
        self.calls.append((symbol, day))
        return dict(rows=[r for r in self.groups[symbol] if start <= r["start_ts"] < end],
                    state="ok", pages=1, duplicates=0)


def local(symbols=("005930",), **options):
    return plan("kiwoom_kr", list(symbols), DAY, DAY, interval="5m",
                calendar={DAY: ["09:00", "09:15"]}, **options)


def series(symbols=("005930",)):
    return synthetic(list(symbols), days=1, start=DAY, interval="5m",
                     calendar={DAY: ["09:00", "09:15"]})


class FeedTests(unittest.TestCase):
    def test_calendar_and_provider_contracts(self):
        kr = local()
        self.assertEqual(("KRW", 3, 1), (kr["currency"], kr["missing_rows"], kr["estimated_pages"]))
        query = plan("alpaca", ["AAPL"], DAY, "2025-03-06", calendar={
            DAY: None, "2025-03-05": ["09:30", "13:00"]}, fx=1410, fee_bps=5, tax_bps=1, max_pages=2)
        self.assertEqual(("iex", "raw", "USD", 10000), tuple(query[k] for k in
                         ("feed", "adjustment", "currency", "price_scale")))
        self.assertEqual(210 + 390, query["expected_rows"])
        self.assertEqual(4, query["estimated_pages"])
        self.assertTrue(query["exceeds_budget"])
        self.assertIsNone(query["feed_cost"])
        self.assertIsNone(query["history_available"])
        self.assertEqual("unverified", query["entitlement"])

    def test_invalid_plans_and_mutated_conditions_never_query(self):
        for kwargs in ({"max_pages": True}, {"max_pages": 1001}, {"fee_bps": -2}, {"fx": 1350}):
            with self.assertRaises(ValueError):
                local(**kwargs)
        for provider, symbol, interval in (("kiwoom_us", "AAPL", "5m"),
                                           ("kiwoom_kr", "AAPL", "1m"), ("real", "AAPL", "1m")):
            with self.assertRaises(ValueError):
                plan(provider, [symbol], DAY, DAY, interval=interval)
        query = local()
        query["max_pages"] += 1
        source = Synthetic(series())
        with self.assertRaises(ValueError):
            collect(query, source)
        self.assertEqual([], source.calls)

    def test_saved_coverage_only_requests_incomplete_sessions(self):
        store = Storage(Path(self.enterContext(tempfile.TemporaryDirectory())))
        saved = collect(local(), Synthetic(series()), store=store, mode="persistent")["report"]["saved"]
        names = ["005930", "000660"]
        source = Synthetic(series(names))
        query = local(names, store=store, saved=[saved])
        self.assertEqual((3, 3, 1), tuple(query[k] for k in ("stored_rows", "missing_rows", "estimated_pages")))
        result = collect(query, source, store=store)
        self.assertEqual([("000660", DAY)], source.calls)
        self.assertEqual(6, result["report"]["count"])
        self.assertEqual("complete", result["report"]["state"])
        self.assertEqual(1, len(store.info()["items"]))
        complete = local(store=store, saved=[saved])
        self.assertEqual(0, collect(complete, source, store=store)["report"]["pages"])

    def test_ordinary_saved_rows_cannot_be_relabelled_as_verified_feed(self):
        store = Storage(Path(self.enterContext(tempfile.TemporaryDirectory())))
        fake = dict(id=store.save(series()), provenance=local()["provenance"])
        with self.assertRaises(ValueError):
            local(store=store, saved=[fake])

    def test_gaps_overlap_and_conflict_are_not_silently_filled(self):
        store = Storage(Path(self.enterContext(tempfile.TemporaryDirectory())))
        result = collect(local(), Synthetic(series()[:1]), store=store, mode="cache")
        self.assertEqual("partial", result["report"]["state"])
        self.assertEqual(2, result["report"]["missing_rows"])
        query = local(store=store, saved=[result["report"]["saved"]])
        fixed = collect(query, Synthetic(series()), store=store)
        self.assertEqual((1, 3), (fixed["report"]["duplicates"], len(fixed["rows"])))
        broken = series()
        broken[0]["volume"] += 1
        rejected = collect(query, Synthetic(broken), store=store)
        self.assertEqual("response", rejected["report"]["state"])
        self.assertEqual(result["rows"], rejected["rows"])

    def test_cached_resume_reopens_only_registered_versions_and_detects_damage(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        names = ["005930", "000660"]
        source = Synthetic(series(names))
        query = local(names)
        half = collect(query, source, store=Storage(root), max_requests=1, mode="cache")
        self.assertEqual("limit", half["report"]["state"])
        self.assertEqual([], half["resume"]["rows"])
        done = collect(query, source, store=Storage(root), resume=half["resume"], mode="cache")
        self.assertEqual(6, len(done["rows"]))
        self.assertIsNone(done["resume"])
        self.assertEqual(2, len(source.calls))
        half["resume"]["offset"] = 2
        with self.assertRaises(ValueError):
            collect(query, source, store=Storage(root), resume=half["resume"], mode="cache")

    def test_99_symbols_once_vs_six_chunks_same_counts_fingerprint_and_ledger(self):
        names = [f"{i:06d}" for i in range(1, 100)]
        calendar = {f"2025-03-0{i}": ["09:00", "09:15"] for i in (4, 5, 6)}
        rows = synthetic(names, days=3, start=DAY, interval="5m", calendar=calendar)
        query = plan("kiwoom_kr", names, DAY, "2025-03-06", interval="5m", calendar=calendar, max_pages=300)
        single = collect(query, Synthetic(rows))
        source = Synthetic(rows)
        split = collect(query, source, max_requests=53)
        chunks = 1
        while split["resume"]:
            split = collect(query, source, max_requests=53, resume=split["resume"])
            chunks += 1
        self.assertEqual(6, chunks)
        self.assertEqual(297, len(set(source.calls)))
        self.assertEqual(891, single["report"]["count"])
        self.assertEqual(single["report"]["sha256"], split["report"]["sha256"])
        self.assertEqual(single["rows"], split["rows"])
        outcomes = []
        for result in (single, split):
            data = dataset.build(result["rows"], {"calendar": calendar})
            policy = portfolio.simulate(data["test"], "hold")
            self.assertGreater(len(policy["ledger"]), 0)
            outcomes.append(digest(policy))
        self.assertEqual(*outcomes)
