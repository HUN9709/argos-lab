"""LAB-03 immutable datasets, deduplication, capacity and rollback."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from argos_research_lab.storage import Storage, StorageError, canonical_rows


def bar(ts, symbol="AAA", **changes):
    row = dict(symbol=symbol, ts=ts, seq=0, open=20, high=22, low=18, close=21, volume=55)
    row.update(changes)
    return row


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Lab #1"
        self.store = Storage(self.root)
        self.store.configure(free_bytes=0)

    def ids(self):
        return [item["id"] for item in self.store.info()["items"]]

    def read(self, ref):
        with self.store.open(ref) as rows:
            return list(rows)

    def test_defaults_config_and_invalid_limits(self):
        store = Storage(self.root / "defaults")
        info = store.info()
        self.assertEqual((30 * 10**9, 5 * 10**9, "oldest", 0),
                         (info["max_bytes"], info["free_bytes"], info["on_full"], info["bytes"]))
        store.configure(max_bytes=500, free_bytes=72, on_full="stop")
        for case in ({"free_bytes": -1}, {"max_bytes": True}, {"max_bytes": 0}, {"on_full": "purge"}):
            with self.assertRaises(StorageError):
                store.configure(**case)
        restarted = Storage(self.root / "defaults")
        self.assertEqual(dict(max_bytes=500, free_bytes=72, on_full="stop"), restarted.configure())

    def test_stable_reference_preserves_revisions_and_returns_copies(self):
        rows = [bar(1, "BBB"), bar(2), bar(1, seq=3, close=19), bar(1), bar(1)]
        expected = [bar(1), bar(1, seq=3, close=19), bar(1, "BBB"), bar(2)]
        self.assertEqual(expected, canonical_rows(rows))
        ref = self.store.save(rows)
        self.assertEqual(ref, self.store.save(list(reversed(rows)), "persistent"))
        self.assertEqual(ref, self.store.save(rows, "cache"))
        rows[1]["ts"] = 3
        with self.store.open(ref) as copy:
            copy[0]["close"] = 16
        self.assertEqual(expected, self.read(ref))
        self.assertEqual([ref], self.ids())
        self.assertEqual("persistent", self.store.info()["items"][0]["mode"])

    def test_supplement_only_adds_missing_rows_and_preserves_original(self):
        first = self.store.save([bar(1), bar(3)], "persistent")
        size = self.store.info()["raw_bytes"]
        self.assertEqual(first, self.store.supplement(first, [bar(3)]))
        full = self.store.supplement(first, [bar(2), bar(1)])
        self.assertEqual([bar(1), bar(3)], self.read(first))
        self.assertEqual([bar(1), bar(2), bar(3)], self.read(full))
        self.assertEqual(size * 3 // 2, self.store.info()["raw_bytes"])
        self.assertEqual([first, full], self.ids())
        self.assertTrue(all(v["mode"] == "persistent" for v in self.store.info()["items"]))

    def test_eviction_oldest_market_time_not_import_order_and_no_last_access_bias(self):
        day4, day2, day3 = [self.store.save([bar(ts)]) for ts in (4, 2, 3)]
        self.store.configure(max_bytes=self.store.info()["bytes"])
        self.read(day2)
        day1 = self.store.save([bar(1)])
        self.assertEqual([day4, day3, day1], self.ids())
        day5 = self.store.save([bar(5)])
        self.assertEqual([day4, day3, day5], self.ids())
        with self.assertRaises(StorageError):
            self.read(day1)

    def test_protected_permanent_and_concurrent_readers_survive_cleanup(self):
        permanent = self.store.save([bar(1)], "persistent")
        pinned, active, victim = [self.store.save([bar(ts)]) for ts in (2, 3, 4)]
        self.store.protect(pinned)
        other = Storage(self.root)
        other.configure(max_bytes=other.info()["bytes"])
        with self.store.open(active), other.open(active):
            self.assertTrue(other.info()["items"][2]["active"])
            fresh = other.save([bar(5)])
            self.assertEqual([permanent, pinned, active, fresh], self.ids())
            self.assertNotIn(victim, self.ids())
        self.assertFalse(other.info()["items"][2]["active"])
        self.assertEqual([], list(other.root.glob("*.lease")))
        other.protect(pinned, False)
        last = self.store.save([bar(6)])
        self.assertEqual([permanent, active, fresh, last], self.ids())

    def test_oversized_or_insufficient_reclaim_rolls_back_all_changes(self):
        ids = [self.store.save([bar(ts)]) for ts in (1, 2, 3)]
        self.store.protect(ids[1])
        self.store.protect(ids[2])
        before = self.store.info()["bytes"]
        self.store.configure(max_bytes=before)
        for rows in ([bar(4), bar(5)], [bar(6, annotation="a" * 1000)]):
            with self.assertRaises(StorageError):
                self.store.save(rows)
            self.assertEqual(ids, self.ids())
            self.assertEqual(before, self.store.info()["bytes"])
            self.assertEqual([bar(1)], self.read(ids[0]))

    def test_stop_policy_and_explicit_fifo_cleanup(self):
        ids = [self.store.save([bar(ts)]) for ts in (1, 2, 3)]
        self.store.configure(max_bytes=self.store.info()["bytes"] // 3, on_full="stop")
        with self.assertRaises(StorageError):
            self.store.save([bar(4)])
        self.assertEqual(ids, self.ids())
        self.store.configure(on_full="oldest")
        self.assertEqual(ids[:2], self.store.cleanup())
        self.assertEqual(ids[2:], self.ids())

    def test_volume_floor_checks_growth_including_sqlite_pages(self):
        old = self.store.save([bar(1)])
        self.store.configure(free_bytes=1000)
        with patch("argos_research_lab.storage.shutil.disk_usage", return_value=SimpleNamespace(free=1000)):
            fresh = self.store.save([bar(2)])
            self.assertNotIn(old, self.ids())
            with self.assertRaises(StorageError):
                self.store.save([bar(3, note="x" * 90_000)])
            self.assertEqual([fresh], self.ids())

    def test_large_duplicate_versions_cannot_exceed_physical_quota_by_metadata(self):
        empty = self.store.info()["db_bytes"]
        self.store.save([bar(ts) for ts in range(250)], "persistent")
        info = self.store.info()
        self.assertGreater(info["bytes"], info["raw_bytes"])
        self.assertEqual(info["bytes"], self.store.path.stat().st_size - empty)
        self.store.configure(max_bytes=info["bytes"])
        with self.assertRaises(StorageError):
            self.store.save([bar(ts) for ts in range(249)])
        self.assertEqual(1, len(self.ids()))

    def test_shared_rows_survive_eviction_of_a_referencing_version(self):
        small = self.store.save([bar(1)])
        newer = self.store.supplement(small, [bar(2)])
        self.store.configure(max_bytes=self.store.info()["bytes"])
        fresh = self.store.save([bar(1), bar(3)])
        self.assertEqual([fresh], self.ids())
        self.assertNotIn(newer, self.ids())
        self.assertEqual([bar(1), bar(3)], self.read(fresh))

    def test_integrity_failure_blocks_read_and_rotation(self):
        first = self.store.save([bar(1)])
        self.store.configure(max_bytes=self.store.info()["bytes"])
        with closing(sqlite3.connect(self.store.path)) as db, db:
            db.execute("UPDATE payload SET data=?", (b'{}',))
        with self.assertRaises(StorageError):
            self.read(first)
        with self.assertRaises(StorageError):
            self.store.save([bar(2)])
        self.assertEqual([first], self.ids())

    def test_malformed_rows_identifiers_and_unknown_policy_are_rejected(self):
        for rows in ([], [None], [{"symbol": "A"}], [bar(True)], [bar(2**70)],
                     [bar(1, volume=float("nan"))], [bar(2, close={1, 2})]):
            with self.assertRaises(StorageError):
                self.store.save(rows)
        with self.assertRaises(StorageError):
            self.store.save([bar(1)], "unknown")
        with self.assertRaises(StorageError):
            self.store.protect("../../other")
        with self.assertRaises(StorageError):
            self.store.discard("a" * 64)
        self.assertEqual([], self.ids())
