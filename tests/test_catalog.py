"""Dataset Manager contracts across the desktop, local store, and CLI."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import feeds, market_data
from argos_research_lab.catalog import Catalog
from argos_research_lab.desktop import Desktop
from argos_research_lab.runtime import TaskManager
from argos_research_lab.storage import Storage, StorageError


LAB = Path(__file__).resolve().parents[1]
HEADER = "symbol,ts,open,high,low,close,volume\n"
ARGOS = "symbol,date,time,interval,open,high,low,close,volume\n"
ROW = "005930,2025-03-04T09:01:00+09:00,101,103,98,100,99\n"


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.temp)))
        self.workspace = self.temp / "연구 공간"
        self.ui = Desktop(TaskManager(self.workspace, LAB / "projects"))
        self.catalog = self.ui.catalog
        self.store = self.catalog.store
        self.store.configure(free_bytes=0)
        self.addCleanup(self.store.close)
        self.addCleanup(self.ui.collection.close)

    def items(self, catalog=None):
        catalog = catalog or self.catalog
        return {entry["id"]: entry for entry in catalog.items(catalog.store.info())}

    def synthetic(self, mode="temporary", **kwargs):
        source = dict(type="synthetic", symbols=["AAA", "BBB"], days=3, interval="5m", mode=mode)
        return self.ui.call("dataset_create", {"source": {**source, **kwargs}})["id"]

    def csv(self, contents, kind="argos_csv", name="국내 시세.csv", mode="temporary"):
        (self.ui.imports / name).write_text(contents, encoding="utf-8-sig")
        return self.ui.call("dataset_create", {"source": dict(type=kind, path=name, mode=mode)})

    def test_temporary_dataset_available_for_study_until_discard_or_restart(self):
        ref = self.synthetic()
        self.assertTrue(ref.startswith("tmp-"))
        self.assertEqual("temporary", self.items()[ref]["mode"])
        self.assertEqual([], self.store.info()["items"])
        self.assertNotIn(ref, self.items(Catalog(Storage(self.workspace))))
        recipe = {"source": {"type": "saved", "id": ref}}
        preview = self.ui.studies.preview(recipe)
        self.assertEqual(468, preview["summary"]["rows"])
        self.assertTrue(self.ui.call("dataset_discard", {"id": ref})["released"])
        self.assertEqual({}, self.items())
        with self.assertRaises(StorageError):
            self.ui.studies.preview(recipe)
        ref = self.synthetic()
        self.store.close()
        with self.assertRaises(StorageError):
            self.catalog.check(ref, [])

    def test_discard_guards_active_paused_and_durable_versions(self):
        temp, saved = self.synthetic(), self.synthetic("persistent")
        for attr, value in (("task", {"state": "running"}), ("pending", ("resume", {}))):
            with patch.object(self.ui, attr, value), self.assertRaises(ValueError):
                self.ui.call("dataset_discard", {"id": temp})
        with self.assertRaises(StorageError):
            self.catalog.discard(saved)
        self.assertEqual({temp, saved}, set(self.items()))

    def test_daily_metadata_survives_restart_and_cache_promotion(self):
        options = dict(symbols=["MSFT", "AAPL"], market="US", exchange="NASDAQ", interval="1d",
                       calendar={"2025-03-05": None})
        ref = self.synthetic("cache", **options)
        self.assertEqual("cache", self.items()[ref]["mode"])
        self.assertEqual(ref, self.synthetic("persistent", **options))
        self.assertEqual(ref, self.synthetic("cache", **options))
        saved = self.items(Catalog(Storage(self.workspace)))
        self.assertEqual([ref], list(saved))
        item = saved[ref]
        self.assertEqual("persistent", item["mode"])
        self.assertEqual("synthetic", item["provider"])
        self.assertEqual("America/New_York", item["timezone"])
        self.assertEqual(["AAPL", "MSFT"], item["symbols"])
        self.assertEqual({"AAPL": 3, "MSFT": 3}, item["counts"])
        self.assertEqual(("2025-03-04", "2025-03-07", 3, 6),
                         (item["start"], item["end"], item["days"], item["count"]))
        self.assertEqual(options["calendar"], item["calendar"])

    def test_cleaning_cache_retires_metadata_and_ref(self):
        empty = self.store.info()["bytes"]
        ref = self.synthetic("cache")
        self.store.configure(max_bytes=empty + 32768)
        self.assertEqual([ref], self.store.cleanup())
        restarted = Catalog(Storage(self.workspace))
        self.assertEqual({}, self.items(restarted))
        self.assertNotIn(ref, restarted._metadata())
        with self.assertRaises(StorageError):
            restarted.check(ref, [])

    def test_cli_created_version_becomes_described_on_first_check(self):
        recipe = self.temp / "recipe.json"
        recipe.write_text(json.dumps(dict(source=dict(type="synthetic", mode="persistent",
                                                      symbols=["XYZ"], interval="5m", days=3),
                                          training=dict(epochs=1))), encoding="utf-8")
        run = subprocess.run([sys.executable, "-B", "-m", "argos_research_lab", "--workspace",
                              str(self.workspace), "study", "--recipe", str(recipe)],
                             cwd=LAB, env=dict(os.environ, TEMP=str(self.temp), TMP=str(self.temp),
                                               TMPDIR=str(self.temp)), capture_output=True, timeout=45)
        self.assertEqual(0, run.returncode, run.stderr[-500:])
        ref = json.loads(run.stdout)["detail"]["saved"]
        self.assertIn(ref, self.items())
        checked = self.ui.call("dataset_check", {"id": ref})
        self.assertTrue(any(item["compatible"] for item in checked["algorithms"]))
        self.assertEqual("saved", checked["meta"]["provider"])
        self.assertEqual(["XYZ"], self.items(Catalog(Storage(self.workspace)))[ref]["symbols"])

    def test_lab_csv_and_argos_start_times_identify_the_same_bar(self):
        original = self.csv(HEADER + ROW, "csv", mode="cache")
        history = self.csv(ARGOS + "005930,2025-03-04,09:00,1m,101,103,98,100,99\n"
                           "005930,2025-03-04,15:30,1m,100,100,100,100,40\n", mode="persistent")
        self.assertEqual(original["id"], history["id"])
        self.assertEqual((1, 1), (history["count"], history["excluded"]))
        with self.store.open(history["id"]) as rows:
            bar, = rows
            self.assertEqual("005930", bar["symbol"])
            self.assertEqual(int(datetime.fromisoformat("2025-03-04T00:01:00Z").timestamp()), bar["ts"])
            self.assertEqual(bar["ts"], bar["available"])
            self.assertEqual(99, bar["volume"])
        saved = self.items(Catalog(Storage(self.workspace)))
        self.assertEqual(1, saved[history["id"]]["excluded"])
        self.assertNotIn("국내 시세.csv", json.dumps(saved, ensure_ascii=False))

    def test_argos_five_minute_and_daily_times(self):
        for start, interval, close in (("09:00", "5m", "09:05"), ("15:25", "5m", "15:30"),
                                       ("00:00", "1d", "15:30")):
            with self.subTest(interval=interval, start=start):
                ref = self.csv(ARGOS + f"005930,2025-03-04,{start},{interval},101,103,98,100,99\n")["id"]
                with self.store.open(ref) as rows:
                    bar, = rows
                    self.assertEqual(interval, bar["interval"])
                    self.assertEqual(int(datetime.fromisoformat(f"2025-03-04T{close}+09:00").timestamp()),
                                     bar["ts"])

    def test_reject_invalid_argos_and_lab_csv_without_catalog_entry(self):
        for text in ("AAPL,2025-03-04,09:00,1m", "005930,2025-03-08,09:00,1m",
                     "005930,2025-03-04,09:01,5m", "005930,2025-03-04,09:00,1d",
                     "005930,2025-03-04,08:59,1m", "005930,2025-03-04,15:30,1m",
                     "005930,2025-03-04,09:00,1h", "005930,2025-03-04,09:00,1m,unexpected"):
            with self.subTest(row=text), self.assertRaises(ValueError):
                self.csv(ARGOS + text + ",101,103,98,100,99\n", mode="persistent")
        for kind, data in (("argos_csv", HEADER + ROW),
                           ("argos_csv", ARGOS + "005930,2025-03-04,09:00,1m,110,103,98,100,99\n"),
                           ("argos_csv", ARGOS + "005930,2025-03-04,09:00,5m,101,103,98,100,99\n"
                            "005930,2025-03-04,09:01,1m,101,103,98,100,99\n"),
                           ("csv", HEADER + ROW.replace("+09:00", "")), ("csv", HEADER)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.csv(data, kind, mode="persistent")
        self.assertEqual({}, self.items())

    def test_desktop_rejects_absolute_parent_nested_and_linked_imports(self):
        outside = self.workspace / "private.csv"
        outside.write_text(HEADER + ROW, encoding="utf-8")
        linked = self.ui.imports / "alias.csv"
        linked.hardlink_to(outside)
        for name in ("../private.csv", str(outside), "subdir/market.csv", "data.json", linked.name):
            for kind in ("csv", "argos_csv"):
                with self.subTest(name=name, kind=kind), self.assertRaises(ValueError):
                    self.ui.call("dataset_create", {"source": dict(type=kind, path=name)})
        with self.assertRaises(ValueError):
            self.ui.call("dataset_check", {"id": self.synthetic(), "features": "../signals.json"})

    def test_reject_invalid_source_and_large_synthetic_before_generation(self):
        with patch.object(market_data, "synthetic", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                self.synthetic(days=10000, interval="1m")
        for source in (dict(type="saved", id="tmp-none"), dict(type="kiwoom_kr"),
                       dict(type="synthetic", days=True), dict(type="synthetic", mode="invalid", days=1)):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.catalog.create(source)
        self.assertEqual({}, self.items())

    def test_reject_missing_validation_split_despite_complete_available_sessions(self):
        ref = self.synthetic(calendar={"2025-03-05": None})
        selection = dict(train_end="2025-03-04", validation_end="2025-03-05")
        checked = self.catalog.check(ref, [], selection=selection)
        self.assertFalse(checked["algorithms"][0]["compatible"])
        selection["validation_end"] = "2025-03-06"
        checked = self.catalog.check(ref, [], selection=selection)
        self.assertTrue(checked["algorithms"][0]["compatible"])

    def test_incomplete_fetch_keeps_requested_scope_and_omits_private_fields(self):
        rows = market_data.synthetic(["005930"], days=3, interval="5m")
        available = dict(symbols=["005930"], start="2025-03-04", end="2025-03-06")
        for missing in (dict(symbols=["005930", "000660"]), dict(start="2025-03-03"),
                        dict(end="2025-03-07")):
            with self.subTest(missing=missing):
                request = feeds.plan("kiwoom_kr", interval="5m", **{**available, **missing})
                request["token"] = "token-private"
                report = dict(missing_rows=request["expected_rows"] - len(rows), state="partial",
                              gaps=[], payload="raw-private")
                ref = self.catalog.keep_temporary(rows, request)
                self.catalog.on_saved(ref, request, report)
                checked = self.catalog.check(ref, [])
                expected = {key: request[key] for key in ("start", "end", "symbols")}
                self.assertEqual(expected, checked["meta"]["requested"])
                self.assertFalse(checked["algorithms"][0]["compatible"])
                self.assertNotIn("private", json.dumps(checked))
                narrowed = self.catalog.check(ref, [], selection=available)
                self.assertTrue(narrowed["algorithms"][0]["compatible"])
                self.catalog.discard(ref)

    def test_feed_origin_survives_reimport_and_restart(self):
        symbols = ["005930"]
        rows = market_data.synthetic(symbols, days=3, interval="5m")
        request = feeds.plan("kiwoom_kr", symbols, "2025-03-04", "2025-03-06", interval="5m")
        ref = self.store.save(rows, "cache")
        self.catalog.on_saved(ref, request, dict(state="complete", missing_rows=0, gaps=[]))
        self.assertEqual(ref, self.synthetic("persistent", symbols=symbols))
        meta = self.items(Catalog(Storage(self.workspace)))[ref]
        self.assertEqual(("kiwoom_kr", "KRW", 1, request["provenance"]),
                         (meta["provider"], meta["currency"], meta["scale"], meta["provenance"]))
