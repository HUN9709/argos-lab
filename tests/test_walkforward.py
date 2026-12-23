"""LAB-06. Calendar-aligned rolling and expanding experimental windows."""

from copy import deepcopy
import unittest

from argos_research_lab import dataset, portfolio
from argos_research_lab.evaluation import evaluate
from argos_research_lab.market_data import synthetic
from argos_research_lab.walkforward import aggregate, windows


def performance(d, value, baseline=0, fills=1):
    return {"day": f"2025-03-{d:02}", "return_pct": value, "baseline_pct": baseline,
            "excess_pct": value - baseline, "fills": fills}


class WalkForwardTests(unittest.TestCase):
    def test_rolling_and_expanding_follow_same_calendar_with_separate_fit(self):
        rows = synthetic(["AAA"], days=11, interval="1h", start="2025-03-03")
        selection = {"symbols": ["AAA"]}
        rolling = windows(rows, selection, 3, 2, 2)
        expanding = windows(rows, selection, 3, 2, 2, mode="expanding")
        self.assertEqual(3, len(rolling))
        self.assertEqual(["2025-03-03", "2025-03-05", "2025-03-07"], [w["start"] for w in rolling])
        self.assertEqual(["2025-03-03"] * 3, [w["start"] for w in expanding])
        self.assertEqual([w["end"] for w in rolling], [w["end"] for w in expanding])
        fits = set()
        for i, window in enumerate(expanding):
            parts = dataset.build(rows, window)
            train, val, test = [parts[k] for k in ("train", "validation", "test")]
            self.assertLess(train[-1]["ts"], val[0]["ts"])
            self.assertLess(val[-1]["ts"], test[0]["ts"])
            self.assertEqual(3 + 2 * i, len({f["day"] for f in train}))
            self.assertEqual(parts["preprocessing"]["fit_end"], train[-1]["ts"])
            fits.add(parts["preprocessing"]["sha256"])
        self.assertEqual(len(expanding), len(fits))
        self.assertEqual({"symbols": ["AAA"]}, selection)

    def test_closed_short_and_us_dst_sessions_keep_local_days_and_full_folds(self):
        calendar = {"2025-03-07": None, "2025-03-10": ["09:30", "13:00"]}
        rows = synthetic(["AAA"], days=9, start="2025-03-05", market="US", interval="1h", calendar=calendar)
        folds = windows(rows, {"calendar": calendar}, 2, 2, 2, step_days=2)
        self.assertEqual(2, len(folds))  # never add a partial last test
        parts = dataset.build(rows, folds[0])
        self.assertEqual("2025-03-06", folds[0]["train_end"])
        self.assertEqual("2025-03-10", parts["validation"][0]["day"])
        self.assertEqual(4, sum(f["day"] == "2025-03-10" for f in parts["validation"]))
        self.assertEqual("2025-03-12", parts["test"][0]["day"])

    def test_future_price_change_does_not_affect_earlier_fits(self):
        rows = synthetic(["AAA"], days=9, interval="1h")
        folds = windows(rows, {}, 3, 2, 2)
        first = dataset.build(rows, folds[0])
        end = first["test"][-1]["ts"]
        edited = deepcopy(rows)
        for row in edited:
            if row["ts"] > end:
                for name in ("open", "close", "low", "high"):
                    row[name] *= 2
        self.assertEqual(first, dataset.build(edited, folds[0]))

    def test_integrated_frozen_q_and_benchmark_across_overlapping_folds(self):
        rows = synthetic(days=8, interval="1h")
        results = []
        for window in windows(rows, None, 3, 2, 2, step_days=1):
            data = dataset.build(rows, window)
            weights = portfolio.train_shared_q(dataset.training_copy(data), epochs=1)
            test = data["test"]
            evaluated = portfolio.simulate(test, "shared_q", weights=weights)
            hold = portfolio.simulate(test, "hold")
            results.append(evaluate(test, evaluated, hold))
        report = aggregate(results)
        self.assertEqual("exploration", report["scope"])
        self.assertEqual((2, 1, 3), (report["folds"], report["duplicates"], len(report["daily"])))
        self.assertEqual(sum(row["fills"] for row in report["daily"]), report["trades"])

    def test_overlap_uses_first_origin_without_averaging_per_fold_percentages(self):
        results = [{"daily": [performance(3, 10, 1), performance(4, -10, 2)]},
                   {"daily": [performance(4, 99, 99, 1000), performance(5, 20, 3)]}]
        report = aggregate(results)
        self.assertAlmostEqual(18.8, report["return_pct"])
        self.assertAlmostEqual(6.1106, report["baseline_pct"])
        self.assertAlmostEqual(-10, report["max_drawdown_pct"])
        self.assertEqual(3, report["trades"])
        self.assertAlmostEqual(18.8 - 6.1106, report["excess_pct"])
        self.assertEqual(-10, report["daily"][1]["return_pct"])

    def test_invalid_settings_and_insufficient_sessions(self):
        rows = synthetic(["AAA"], days=6, interval="1h")
        for options in ({"mode": "future"}, {"step_days": 0}, {"step_days": True}):
            with self.assertRaises(ValueError):
                windows(rows, None, 2, 2, 2, **options)
        with self.assertRaises(ValueError):
            windows(rows, None, 3, 2, 2)
        with self.assertRaises(ValueError):
            windows(rows, {"train_end": "2025-03-05"}, 2, 2, 2)

    def test_no_reversed_folds_invalid_performance_or_duplicate_days_in_one_fold(self):
        p, q = performance(3, 0), performance(4, 0)
        for folds in ([], [{"daily": []}], [{"daily": [q, p]}], [{"daily": [p, p]}],
                      [{"daily": [q]}, {"daily": [p]}], [{"daily": [dict(p, excess_pct=7)]}],
                      [{"daily": [dict(p, fills=-1)]}], [{"daily": [performance(3, float("nan"))]}]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                aggregate(folds)
