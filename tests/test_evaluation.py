from copy import deepcopy
from datetime import date, timedelta
import math
import unittest

from argos_research_lab.dataset import build, synthetic
from argos_research_lab.evaluation import daily_stats, evaluate, statistics_review, timing
from argos_research_lab.portfolio import simulate


def tape(prices):
    return [dict(ts=(i + 1) * 60, day=(date(2025, 3, 4) + timedelta(days=i)).isoformat(),
                 candidates=["A"], bars={"A": dict(open=p, close=p, volume=100)})
            for i, p in enumerate(prices)]


def positions(mapping):
    return lambda f, a: {"A": mapping[f["ts"]]} if f["ts"] in mapping else {}


def assess(frames, policy, config=None, **kwargs):
    return evaluate(frames, simulate(frames, policy, config), simulate(frames, "hold", config), config, **kwargs)


class EvaluationTests(unittest.TestCase):
    def test_exact_reconstruction_and_overnight_attribution(self):
        frames = tape([10000, 10000, 10100, 9900])
        decisions = positions({60: 3, 120: 1})
        report = assess(frames, decisions, sizes={"A": "large"},
                        regimes={f["day"]: ("down" if i == 3 else "up") for i, f in enumerate(frames)})
        self.assertTrue(report["reconciled"])
        self.assertEqual(report["fees"], 50)
        self.assertEqual(report["taxes"], 40)
        self.assertEqual(report["costs"], 90)
        self.assertEqual(report["contribution"], {"symbol": {"A": 10}, "size": {"large": 10},
                                                  "regime": {"up": 210, "down": -200}})
        self.assertEqual(report["turnover"], 50200)
        self.assertEqual(report["trades"], 2)
        self.assertEqual(report["mean_delay_seconds"], 60)
        self.assertEqual(report["return_pct"], .01)
        self.assertAlmostEqual(report["daily"][-1]["return_pct"], -20000 / 100210)
        self.assertAlmostEqual(report["max_drawdown_pct"], -20000 / 100210)
        self.assertAlmostEqual(report["post_trade"]["buy"]["next_close_signed_bps"], 100)
        self.assertGreater(report["post_trade"]["sell"]["next_close_signed_bps"], 0)
        self.assertGreater(report["exposure_pct"], 0)
        self.assertLess(report["turnover_pct"], 51)

    def test_exact_replication_returns_zero_excess_with_changing_candidates(self):
        rows = synthetic(["A", "B"], interval="5m")
        frames = build(rows)["test"]
        frames[0]["candidates"] = ["B"]
        frames[1]["candidates"] = ["A"]
        baseline = simulate(frames, "hold")
        actions = {d["ts"]: d["actions"] for d in baseline["decisions"]}
        clone = simulate(frames, lambda f, a: actions[f["ts"]])
        report = evaluate(frames, clone, baseline)
        self.assertEqual(report["excess_pct"], 0)
        self.assertTrue(all(day["excess_pct"] == 0 for day in report["daily"]))
        self.assertIsNone(report["sharpe"])
        self.assertIsNone(report["contribution"]["size"])
        self.assertIsNone(report["contribution"]["regime"])
        with self.assertRaises(ValueError):
            evaluate(frames, clone, simulate(frames, "all_hold"))

    def test_corporate_actions_missing_quotes_and_cash_transfers(self):
        frames = tape([10000, 10000, 5000, 5000, 5050])
        frames[2]["corporate_actions"] = [dict(id="sp", kind="split", symbol="A", numerator=2)]
        frames[2]["bars"] = {}
        frames[3]["corporate_actions"] = [dict(id="div", kind="dividend", symbol="A", amount=75)]
        frames[4]["corporate_actions"] = frames[3]["corporate_actions"]
        report = assess(frames, "hold")
        self.assertEqual(report["contribution"]["symbol"]["A"], -10 + 150 + 100)
        self.assertEqual(report["return_pct"], .24)
        self.assertEqual(report["post_trade"]["buy"]["n"], 0)

    def test_partial_fills_costs_liquidity_and_delays(self):
        frames = tape([10000] * 6)
        frames[2]["bars"]["A"]["ask_volume"] = 0
        frames[3]["bars"]["A"]["ask_volume"] = 1
        report = assess(frames, positions({60: 2}), dict(delay_seconds=60, slip_bps=1))
        self.assertEqual(report["reasons"]["unfilled"], {"latency": 1, "liquidity": 1})
        self.assertEqual(report["partial"], 1)
        self.assertEqual(report["trades"], 2)
        self.assertEqual(report["delay_histogram"], {"180": 1, "240": 1})
        self.assertEqual(report["slippage"], 2)
        self.assertEqual(report["costs"], 22)
        self.assertEqual(report["contribution"]["symbol"]["A"], -22)

    def test_no_trade_is_distinct_from_zero_profit_and_insufficient_evidence(self):
        frames = tape([10000] * 5)
        report = assess(frames, "cash")
        self.assertEqual(report["no_trade_reason"], "no_entry")
        self.assertIsNone(report["mean_delay_seconds"])
        self.assertIsNone(report["sharpe"])
        self.assertEqual(report["trades"], 0)
        rejected = assess(frames, lambda f, a: {"X": 1})
        self.assertEqual(rejected["no_trade_reason"], "orders_not_filled")
        self.assertEqual(rejected["reasons"]["rejected"], {"not_selected": 4})
        for frame in frames:
            frame["candidates"] = []
        self.assertEqual(assess(frames, "hold")["no_trade_reason"], "no_candidates")

    def test_tampering_cannot_be_hidden_in_terminal_gain_or_benchmark(self):
        frames = tape([10000, 10000, 10100, 9900])
        result, benchmark = simulate(frames, "rule"), simulate(frames, "hold")
        for mutate in (
            lambda r: r["ledger"][-1].update(cash=0),
            lambda r: r["summary"].update(equity=999999),
            lambda r: r["curve"][0].update(exposure=0.1),
            lambda r: r["decisions"][1]["account"].update(cash=0),
            lambda r: r["ledger"].clear(),
        ):
            changed = deepcopy(result)
            mutate(changed)
            with self.assertRaises(ValueError):
                evaluate(frames, changed, benchmark)
        benchmark["ledger"].clear()
        with self.assertRaises(ValueError):
            evaluate(frames, result, benchmark)

    def test_daily_compounding_and_sharpe_denominator(self):
        rows = [dict(day="2025-03-04", return_pct=10, baseline_pct=5, excess_pct=5),
                dict(day="2025-03-05", return_pct=-10, baseline_pct=5, excess_pct=-15)]
        report = daily_stats(rows, annual_days=100, risk_free_pct=10)
        self.assertAlmostEqual(report["return_pct"], -1)
        self.assertAlmostEqual(report["baseline_pct"], 10.25)
        self.assertAlmostEqual(report["excess_pct"], -11.25)
        self.assertAlmostEqual(report["max_drawdown_pct"], -10)
        self.assertAlmostEqual(report["sharpe"], -1 / math.sqrt(200))
        with self.assertRaises(ValueError):
            daily_stats(rows + [rows[0]])
        with self.assertRaises(ValueError):
            daily_stats([{**rows[0], "excess_pct": 10}])

    def test_warmup_excluded_from_returns_and_ordinals(self):
        frames = tape([10000, 10000, 10100, 10300, 10500])
        frames[0]["warmup"] = True
        self.assertEqual(assess(frames, "rule")["daily"][0]["day"], frames[1]["day"])

    def test_timing_factorial_fresh_policy_and_fixed_lot(self):
        frames = tape([10000 + i * 100 for i in range(10)])
        calls = []

        def factory():
            calls.append(True)
            return positions({180: 100, 420: 0})

        report = timing(frames, factory, {"fee_bps": 0, "tax_bps": 0}, hold_steps=2)
        self.assertEqual(len(calls), 4)
        scenarios = report["scenarios"]
        self.assertEqual(set(scenarios), {"immediate_fixed", "learned_fixed", "immediate_learned",
                                          "learned_learned"})
        self.assertEqual([r["trades"] for r in scenarios.values()], [2] * 4)
        self.assertEqual(scenarios["immediate_fixed"]["return_pct"], .2)
        self.assertEqual(scenarios["learned_fixed"]["return_pct"], .2)
        self.assertEqual(scenarios["immediate_learned"]["return_pct"], .6)
        self.assertEqual(scenarios["learned_learned"]["return_pct"], .4)
        combined = timing(frames, factory, separable=False)
        self.assertEqual(len(calls), 5)
        self.assertEqual(list(combined["scenarios"]), ["learned_learned"])
        self.assertIsNone(combined["lot"])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.frames = tape([10000 + 100 * i for i in range(20)])
        self.plan = dict(family=["candidate"], seeds=[7, 19], blocks=[2, 3],
                         min_days=12, min_trades=1, min_edge_bps=1, max_drawdown_pct=5,
                         max_delay_seconds=120, costs_confirmed=True, latency_recorded=True,
                         stress={"candidate": True})

    def reports(self, policy="hold", frames=None):
        frames = self.frames if frames is None else frames
        result = evaluate(frames, simulate(frames, policy), simulate(frames, "cash"))
        return {"candidate": {7: result, 19: deepcopy(result)}}

    def review(self, policy="hold", frames=None, **plan):
        return statistics_review(self.reports(policy, frames), {**self.plan, **plan})["comparisons"][0]

    def test_too_few_days_seeds_do_not_multiply_dates(self):
        report = statistics_review(self.reports(frames=self.frames[:11]), self.plan)
        self.assertEqual(report["days"], 11)
        self.assertEqual(report["comparisons"][0]["status"], "inconclusive")
        self.assertEqual(report["comparisons"][0]["reasons"], ["insufficient_days"])
        self.assertFalse(report["promoted"])

    def test_sufficient_sample_no_trades_risk_activity_and_stress_fail(self):
        self.assertEqual(self.review("cash")["status"], "below_threshold")
        self.assertIn("insufficient_activity", self.review("cash")["reasons"])
        self.assertIn("delay_limit", self.review(max_delay_seconds=59)["reasons"])
        self.assertIn("risk_limit", self.review(max_drawdown_pct=0)["reasons"])
        self.assertIn("cost_stress", self.review(stress={"candidate": False})["reasons"])

    def test_unknown_costs_missing_observations_and_ambiguous_interval(self):
        self.assertEqual(self.review(costs_confirmed=False)["status"], "inconclusive")
        self.assertIn("unknown_latency", self.review(latency_recorded=False)["reasons"])
        self.assertIn("missing_stress", self.review(stress={})["reasons"])
        report = self.review(frames=tape([10000, 10100] * 10))
        self.assertEqual(report["status"], "inconclusive")
        self.assertIn("uncertain_edge", report["reasons"])
        self.assertEqual(self.review(min_edge_bps=30)["status"], "below_threshold")

    def test_all_seeds_paired_moving_blocks_and_holm_control(self):
        runs = self.reports()
        runs["second"] = deepcopy(runs["candidate"])
        config = {**self.plan, "family": ["candidate", "second"], "stress": {"candidate": True, "second": True}}
        report = statistics_review(runs, config)
        self.assertEqual(report, statistics_review(runs, config))
        self.assertFalse(report["promoted"])
        for item in report["comparisons"]:
            self.assertEqual(item["status"], "supported")
            self.assertEqual(len(item["blocks"]), 2)
            self.assertGreater(item["ci95_bps"][0], config["min_edge_bps"])
            self.assertEqual(item["p_holm"], 2 * item["p_one_sided"])
            self.assertEqual(len(item["daily"]), 20)

    def test_best_seed_only_changed_dates_or_unregistered_family_refused(self):
        reports = self.reports()
        with self.assertRaises(ValueError):
            statistics_review(reports, {**self.plan, "family": ["candidate", "other"]})
        reports["candidate"][19]["daily"][0]["day"] = "2025-02-28"
        with self.assertRaises(ValueError):
            statistics_review(reports, self.plan)
        del reports["candidate"][19]
        with self.assertRaises(ValueError):
            statistics_review(reports, self.plan)


if __name__ == "__main__":
    unittest.main()
