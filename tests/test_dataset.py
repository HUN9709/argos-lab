import csv
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab.dataset import (
    DatasetError, build, input_spec, policy_input, preview, read_csv, synthetic, training_copy,
)


def group(interval="1m", fields=("close",), **kwargs):
    return {"interval": interval, "fields": list(fields), **kwargs}


def declaration(*groups, account=()):
    return {"schema": 1, "inputs": list(groups), "account": list(account)}


def higher(row):
    return {**row, "high": row["high"] + 2000, "close": row["close"] + 2000}


def stamps(rows):
    return {datetime.fromtimestamp(row["ts"], timezone.utc).isoformat() for row in rows}


class DatasetTest(unittest.TestCase):
    def test_csv_preserves_codes_and_offsets_and_is_identical_to_saved_rows(self):
        rows = synthetic(["005930"], days=3, interval="5m")
        self.assertEqual(rows[0]["ts"], 1741046700)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(reversed(rows[1:]))
                writer.writerow({**rows[0], "ts": "2025-03-04T09:05:00+09:00"})
            loaded = read_csv(path)
            self.assertEqual(loaded[-1], rows[0])
            self.assertEqual(build(loaded), build(json.loads(json.dumps(rows))))

    def test_csv_is_strict(self):
        headers = "symbol,ts,open,high,low,close,volume"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            for text in (headers + ",ts\n", headers + "\nAAA,123\n", headers + ",answer\n",
                         headers + "\nAAA,2025-03-04T09:05:00,1,1,1,1,2\n",
                         headers + "\nAAA,1741046700,1,0,1,1,2\n"):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(DatasetError):
                        read_csv(path)

    def test_market_exchange_symbol_and_hours_are_independent(self):
        rows = synthetic(days=3, interval="5m")
        combined = rows + synthetic(["AAA"], days=3, market="US", interval="5m")
        query = dict(market="KR", exchange="KRX", source="5m", decision="1h",
                     session="regular", symbols=["AAA"], hours=["10:00", "13:00"])
        result = build(combined, query)
        self.assertEqual(result, build(rows, query))
        first = result["train"][0]
        self.assertEqual(first["candidates"], ["AAA"])
        self.assertEqual(first["open_ts"], 1741050000)
        self.assertEqual(first["ts"] - first["open_ts"], 3600)
        selected = [r for r in rows if r["symbol"] == "AAA" and first["open_ts"] < r["ts"] <= first["ts"]]
        self.assertEqual(first["bars"]["AAA"], {
            "open": selected[0]["open"], "close": selected[-1]["close"],
            "high": max(r["high"] for r in selected), "low": min(r["low"] for r in selected),
            "volume": sum(r["volume"] for r in selected),
        })
        with self.assertRaises(DatasetError):
            build(combined)
        with self.assertRaises(DatasetError):
            build(rows, {"exchange": "NYSE"})

    def test_new_york_dst_both_directions_and_premarket(self):
        for start, expected in (("2025-03-07", ["2025-03-07T15:30", "2025-03-10T14:30"]),
                                ("2025-10-31", ["2025-10-31T14:30", "2025-11-03T15:30"])):
            rows = synthetic(["AAPL"], days=3, market="US", interval="1h", start=start)
            check = stamps(rows)
            for timestamp in expected:
                self.assertIn(timestamp + ":00+00:00", check)
            data = build(rows)
            for split in ("train", "validation", "test"):
                self.assertEqual(data[split][0]["open_ts"] + 3600, data[split][0]["ts"])
        pre = synthetic(["AAPL"], days=3, market="US", exchange="NYSE", session="pre", interval="1h")
        self.assertEqual(build(pre)["summary"]["selection"]["session"], "pre")
        with self.assertRaises(DatasetError):
            synthetic(market="US", start="2025-03-09", calendar={"2025-03-09": ["02:30", "04:30"]})

    def test_holiday_short_day_and_partial_final_hour(self):
        rules = {"2025-03-05": None, "2025-03-06": ["09:00", "11:30"]}
        rows = synthetic(["AAA"], days=3, interval="5m", calendar=rules)
        result = build(rows, dict(calendar=rules, decision="1h", horizon=0))
        middle = result["validation"]
        self.assertEqual({f["day"] for f in middle}, {"2025-03-06"})
        self.assertEqual(len(middle), 3)
        self.assertEqual(middle[-1]["ts"] - middle[-1]["open_ts"], 1800)
        self.assertTrue(middle[-1]["session_end"])
        with self.assertRaises(DatasetError):
            build(rows)  # Missing days are not assumed to be holidays.

    def test_multiscale_never_uses_same_day_final_close_in_the_morning(self):
        rows = synthetic(["AAA"], days=4)
        spec = declaration(group("1m", length=2), group("5m"), group("1h"), group("1d"))
        result = build(rows, spec=spec)
        last_of_day_one, next_morning = result["train"][:2]
        self.assertEqual(last_of_day_one["day"], "2025-03-04")
        self.assertEqual(next_morning["day"], "2025-03-05")
        self.assertEqual(next_morning["raw"]["AAA"][-1], rows[389]["close"])
        changed = rows.copy()
        changed[779] = higher(rows[779])
        updated = build(changed, spec=spec)
        self.assertEqual(result["train"], updated["train"])
        self.assertNotEqual(result["validation"][0]["raw"], updated["validation"][0]["raw"])

    def test_progressive_train_and_frozen_holdout_do_not_leak(self):
        rows = synthetic(["AAA"], days=4, interval="5m")
        original = build(rows)
        changed = rows.copy()
        changed[22] = higher(changed[22])
        new = build(changed)
        self.assertEqual(new["train"][:22], original["train"][:22])
        self.assertNotEqual(new["train"][22]["inputs"], original["train"][22]["inputs"])
        cutoff = original["validation"][0]["ts"]
        shocked = build([higher(r) if r["ts"] >= cutoff else r for r in rows])
        self.assertEqual(original["preprocessing"], shocked["preprocessing"])
        self.assertEqual(original["train"], shocked["train"])
        self.assertNotEqual(original["validation"], shocked["validation"])

    def test_same_timestamp_sequence_and_late_correction(self):
        rows = synthetic(["AAA"], days=3, interval="5m")
        spec = declaration(group("5m", length=3))
        late = dict(higher(rows[1]), received=rows[2]["ts"], available=rows[2]["ts"], seq=1)
        original = build(rows, spec=spec)
        corrected = build([late, *reversed(rows)], spec=spec)
        self.assertEqual(corrected["train"][0], original["train"][0])
        self.assertEqual(corrected["train"][1]["raw"]["AAA"][0], late["close"])
        earlier = build(rows + [late], {"cutoff_seq": 1}, spec)
        self.assertEqual(earlier["train"][0]["raw"]["AAA"][1], late["close"])
        with self.assertRaises(DatasetError):
            build(rows + [higher(rows[1])])

    def test_pending_correction_invalidates_previous_value_until_ready(self):
        rows = synthetic(["AAA"], days=3, interval="5m")
        late = dict(higher(rows[1]), received=rows[2]["ts"], available=rows[3]["ts"])
        optional = declaration(group("5m"), group("5m", length=3, required=False))
        result = build(rows + [late], spec=optional)
        self.assertEqual(result["train"][2]["raw"]["AAA"][2], 0)
        self.assertTrue(result["train"][2]["missing"]["AAA"][2])
        self.assertEqual(result["train"][3]["raw"]["AAA"][1], late["close"])
        with self.assertRaises(DatasetError):
            build(rows + [late], spec=declaration(group("5m", length=3)))

    def test_gaps_never_change_interval_or_pull_a_future_value_backward(self):
        rows = synthetic(["AAA"], days=3)
        del rows[3]
        with self.assertRaises(DatasetError):
            build(rows)
        spec = declaration(group(), group(length=2, required=False, missing="carry"))
        first = build(rows, spec=spec)["train"][0]
        self.assertEqual(first["raw"]["AAA"], [rows[3]["close"], rows[2]["close"], rows[3]["close"]])
        self.assertEqual(first["missing"]["AAA"], [False, True, False])
        self.assertEqual(first["bars"], {})
        self.assertEqual(first["candidates"], [])

    def test_explicit_periods_horizon_purge_reset_and_warmup(self):
        rows = synthetic(["AAA"], days=5, interval="5m")
        cfg = dict(start="2025-03-05", end="2025-03-10", train_end="2025-03-05",
                   validation_end="2025-03-06", horizon=3, warmup=2)
        data = build(rows, cfg)
        self.assertEqual(data["summary"]["counts"], {"train": 75, "validation": 75, "test": 156})
        self.assertEqual(data["summary"]["purged"], {"train": 3, "validation": 3, "test": 0})
        for name in ("train", "validation", "test"):
            frames = data[name]
            self.assertEqual([f["reset"] for f in frames[:3]], [True, False, False])
            self.assertEqual([f["warmup"] for f in frames[:3]], [True, True, False])
        self.assertEqual(data["train"][-1]["ts"], rows[155 - 3]["ts"])
        with self.assertRaises(DatasetError):
            build(rows, {**cfg, "train_end": "2025-03-06"})

    def test_intraday_preserves_close_and_liquidation_across_boundaries(self):
        calendar = {"2025-03-06": ["09:00", "12:00"]}
        rows = synthetic(["AAA"], days=4, interval="5m", calendar=calendar)
        data = build(rows, {"intraday": True, "calendar": calendar})
        self.assertEqual(data["summary"]["purged"], dict(train=0, validation=0, test=0))
        previous_day = ""
        for name in ("train", "validation", "test"):
            part = data[name]
            self.assertLess(previous_day, part[0]["day"])
            previous_day = part[-1]["day"]
            self.assertTrue(part[-2]["liquidate"])
            self.assertTrue(part[-1]["session_end"])
            for earlier, later in zip(part, part[1:]):
                self.assertEqual(earlier["liquidate"], later["session_end"])
                self.assertEqual(earlier["session_end"], later["reset"])
        with self.assertRaises(DatasetError):
            build(rows[:-1], {"intraday": True, "calendar": calendar})

    def test_account_snapshot_is_dynamic_and_rejects_future_state(self):
        rows = synthetic(["AAA"], days=3, interval="5m")
        spec = declaration(group("5m"), account=["cash", "held", "available_cash"])
        frame = build(rows, spec=spec)["train"][0]
        account = dict(ts=frame["ts"], cash=10000, positions={"AAA": 2}, available_cash=9000)
        before = deepcopy(frame)
        self.assertEqual(policy_input(frame, "AAA", account, spec)[1:], [10000, 2, 9000])
        self.assertEqual(frame, before)
        with self.assertRaises(DatasetError):
            policy_input(frame, "AAA", {**account, "ts": frame["ts"] + 1}, spec)
        with self.assertRaises(DatasetError):
            policy_input(frame, "AAA", {**account, "cash": float("inf")}, spec)

    def test_training_copy_preview_never_expose_holdout_or_shared_references(self):
        data = build(synthetic(["AAA"], days=3, interval="5m"))
        display = preview(data)
        self.assertEqual(display["frames"], data["train"][:3])
        with self.assertRaises(DatasetError):
            preview(data, split="test")
        training = training_copy(data)
        self.assertEqual(training, data["train"])
        training[0]["inputs"]["AAA"].clear()
        display["frames"][0]["bars"].clear()
        self.assertTrue(data["train"][0]["inputs"]["AAA"])
        self.assertTrue(data["train"][0]["bars"])

    def test_frozen_artifact_applies_only_to_new_period_without_refit(self):
        past = synthetic(["AAA"], days=3, interval="5m")
        later = synthetic(["AAA"], days=2, interval="5m", start="2026-01-05")
        spec = declaration(group("5m", length=2))
        frozen = json.loads(json.dumps(build(past, spec=spec)["preprocessing"]))
        data = build(later, frozen=frozen)
        self.assertEqual(data["train"], [])
        self.assertEqual(data["validation"], [])
        self.assertEqual(data["preprocessing"], frozen)
        first = data["test"][0]
        self.assertEqual(first["inputs"]["AAA"][0], (later[0]["close"] - frozen["mean"][0]) / frozen["scale"][0])
        with self.assertRaises(DatasetError):
            training_copy(data)
        with self.assertRaises(DatasetError):
            build(past, frozen=frozen)
        with self.assertRaises(DatasetError):
            build(later, spec=declaration(group("5m")), frozen=frozen)
        with self.assertRaises(DatasetError):
            build(later, frozen={**frozen, "mean": [1.0, 2.0]})

    def test_20_symbol_permutation_exact_duplicates_and_noncandidate(self):
        names = [f"S{i:02}" for i in range(20)]
        rows = synthetic(names, days=3, interval="1h")
        original = build(rows, {"symbols": names})
        self.assertEqual(build([*reversed(rows), *rows[:4]], {"symbols": names[::-1]}), original)
        extra = [dict(higher(r), candidate=False) for r in synthetic(["X"], days=3, interval="1h")]
        extended = build(rows + extra)
        for split in ("train", "validation", "test"):
            for a, b in zip(original[split], extended[split]):
                self.assertEqual(a["candidates"], b["candidates"])
                for symbol in names:
                    self.assertEqual(a["inputs"][symbol], b["inputs"][symbol])

    def test_replay_never_refits_or_exposes_training_market_values(self):
        rows = synthetic(["AAA"], days=5, interval="5m")
        cfg = dict(train_end="2025-03-05", validation_end="2025-03-06")
        original = build(rows, cfg)
        frozen = original["preprocessing"]
        with patch("argos_research_lab.dataset._fit", side_effect=AssertionError("no refit")):
            replay = build(rows, cfg, frozen=frozen, replay=True)
            self.assertEqual(replay["summary"], original["summary"])
            for split in ("validation", "test"):
                self.assertEqual(replay[split], original[split])
            self.assertEqual(set(replay["train"][0]), {"ts", "day"})
            with self.assertRaises(DatasetError):
                training_copy(replay)
            with self.assertRaises(DatasetError):
                preview(replay)
            with self.assertRaises(DatasetError):
                build(rows, {**cfg, "train_end": "2025-03-04"}, frozen=frozen, replay=True)
            with self.assertRaises(DatasetError):
                build(rows, cfg, replay=True)

    def test_invalid_declarations_intervals_and_prices(self):
        for bad in (group(length=True), group(dimension=2), group(dtype="int"),
                    group("3m"), group("1m", ["answer"]), group(required=True, missing="zero")):
            with self.subTest(group=bad), self.assertRaises(DatasetError):
                input_spec(declaration(bad))
        rows = synthetic(["AAA"], days=3, interval="5m")
        for changes in ({"ts": True}, {"received": rows[0]["ts"] - 1}, {"available": 0},
                        {"candidate": 1}, {"volume": -1}, {"answer": 2}, {"close": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(DatasetError):
                build([{**rows[0], **changes}, *rows[1:]])
        with self.assertRaises(DatasetError):
            build(rows, {"decision": "1m"})
        with self.assertRaises(DatasetError):
            build(rows, {"symbols": ["AAA", "AAA"]})


if __name__ == "__main__":
    unittest.main()
