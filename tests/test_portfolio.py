"""LAB-04 acceptance examples. No live feeds, credentials or market orders."""
from copy import deepcopy
import json
import unittest

from argos_research_lab.portfolio import Portfolio, compare, simulate, train_shared_q


def quote(price, volume=100, **changes):
    return dict({"open": price, "close": price, "high": price,
                 "low": price, "volume": volume}, **changes)


def tick(ts, price=10000, volume=100, *, candidates=None, bars=None, **kwargs):
    return dict(ts=ts, day=kwargs.pop("day", "2026-01-02"),
                bars={"A": quote(price, volume)} if bars is None else bars,
                candidates=["A"] if candidates is None else candidates, **kwargs)


def restart(portfolio):
    return Portfolio.restore(json.loads(json.dumps(portfolio.save(), allow_nan=False)))


class AccountingTests(unittest.TestCase):
    def test_462_partial_sale_restart_and_gap(self):
        def sequence(reopen):
            account = Portfolio()
            order = account.Step(tick(1), {"A": 3})
            self.assertEqual(order["cash"], 100000)
            self.assertEqual(order["equity"], 100000)
            self.assertEqual(order["reserved_cash"], 30030)
            self.assertEqual(order["available_cash"], 69970)
            if reopen:
                account = restart(account)
            bought = account.advance(tick(2))
            self.assertEqual(bought["positions"], {"A": 3})
            self.assertEqual(bought["cash"], 69970)
            self.assertEqual(bought["cost_basis"], {"A": 30030})
            account.submit({"A": 0})
            sold = account.Step(tick(3, 10100, 2, session_end=True), {})
            self.assertEqual(sold["cash"], 90110)
            self.assertEqual(sold["positions"], {"A": 1})
            self.assertEqual(sold["pending"]["A"]["qty"], 1)
            self.assertEqual(sold["equity"], 100210)
            self.assertEqual(account.summary()["fees"], 50)
            self.assertEqual(account.summary()["taxes"], 40)
            if reopen:
                account = restart(account)
            account.Step(tick(3, 10100, 2, session_end=True), {})  # 중복 통지
            carried = account.Step(tick(4, 9900, 0, day="2026-01-05"), {"A": "cancel"})
            self.assertEqual(carried["equity"], 100010)
            self.assertEqual(carried["cash"], 90110)
            self.assertFalse(carried["pending"])
            self.assertEqual([r["pnl"] for r in account.ledger if r["kind"] == "gap"], [-200])
            return account.save()

        self.assertEqual(sequence(True), sequence(False))

    def test_partial_buy_cancel_and_expiry_release_exact_reserve(self):
        p = Portfolio(dict(ttl_seconds=5))
        p.Step(tick(1), {"A": 4})
        partial = p.advance(tick(2, volume=2))
        self.assertEqual(partial["reserved_cash"], 20020)
        self.assertEqual(partial["cash"], 79980)
        self.assertEqual(partial["equity"], 99980)
        self.assertEqual(p.submit({"A": "cancel"})["reserved_cash"], 0)
        p.Step(tick(3), {"A": 4})
        expired = p.advance(tick(9))
        self.assertEqual(expired["reserved_cash"], 0)
        self.assertEqual(expired["positions"], {"A": 2})
        self.assertEqual(p.ledger[-1]["kind"], "expired")

    def test_first_eligible_quote_and_side_volume(self):
        p = Portfolio(dict(delay_seconds=2, participation_bps=5000, slip_bps=10))
        p.Step(tick(10), {"A": 3})
        p.Step(tick(12), {})
        self.assertEqual(p.ledger[-1]["reason"], "latency")
        p.Step(tick(13, bars={}), {})
        self.assertEqual(p.ledger[-1]["reason"], "missing")
        p.Step(tick(14, bars={"A": quote(10000, 4, ask=10010, ask_volume=1)}), {})
        trade = p.ledger[-1]
        self.assertEqual((trade["price"], trade["qty"], trade["delay"]), (10021, 1, 4))
        self.assertEqual(p.summary()["slippage"], 11)
        self.assertEqual(p.summary()["cash"], 100000 - 10021 - 10)

    def test_adjacent_events_and_positive_latency_at_exact_cutoff(self):
        adjacent = [tick(100, open_ts=50), tick(150, 10050, open_ts=100),
                    tick(200, 10100, open_ts=150), tick(250, 10200, open_ts=200)]
        result = simulate(adjacent, "hold")
        self.assertEqual(result["ledger"][-1]["price"], 10050)
        self.assertEqual(result["ledger"][-1]["executed_at"], 100)
        self.assertEqual(result["ledger"][-1]["ts"], 150)
        delayed = simulate(adjacent, "hold", dict(delay_seconds=50))
        self.assertEqual(delayed["ledger"][-1]["price"], 10200)
        self.assertEqual(delayed["ledger"][-1]["executed_at"], 200)

    def test_unfilled_remainder_expires_before_close_snapshot(self):
        p = Portfolio({"ttl_seconds": 20})
        p.Step(tick(100), {"A": 3})
        before_decision = p.advance(tick(150, volume=1, open_ts=100))
        self.assertEqual(before_decision["positions"], {"A": 1})
        self.assertFalse(before_decision["pending"])
        self.assertEqual(before_decision["available_cash"], 89990)
        self.assertEqual([row["kind"] for row in p.ledger], ["submitted", "partial", "expired"])

    def test_price_gap_does_not_bypass_cap_and_missing_marks_are_flagged(self):
        p = Portfolio({"max_position_bps": 2000})
        p.Step(tick(100), {"A": 2})
        p.Step(tick(200, 11000), {})
        self.assertEqual(p.account()["positions"], {"A": 1})
        p.Step(tick(300, 11000), {})
        self.assertEqual(p.ledger[-1]["reason"], "position_limit")
        p.Step(tick(400, bars={}), {})
        self.assertEqual(p.account()["stale_marks"], ["A"])
        self.assertEqual(p.account()["positions"], {"A": 1})

    def test_pending_and_holdings_survive_removal_and_unsuccessful_sell(self):
        p = Portfolio()
        p.Step(tick(1), {"A": 1})
        p.Step(tick(2, volume=0, candidates=[]), {})
        self.assertEqual(p.account()["pending"]["A"]["qty"], 1)
        p.Step(tick(3, candidates=[]), {"A": 3})
        self.assertEqual(p.ledger[-1]["reason"], "not_selected")
        p.Step(tick(4, candidates=[]), {"A": 0})
        state = p.advance(tick(5, volume=0, candidates=[]))
        self.assertEqual(state["positions"], {"A": 1})
        self.assertEqual(state["pending"]["A"]["side"], "sell")
        state["positions"].clear()
        state["pending"]["A"]["qty"] = 900
        self.assertEqual(p.account()["positions"], {"A": 1})
        self.assertEqual(p.account()["pending"]["A"]["qty"], 1)

    def test_intraday_exit_is_reserved_before_close_and_failure_survives(self):
        for session_mode, status in (("intraday", "liquidation_failed"), ("carry", "carry")):
            p = Portfolio(dict(session_mode=session_mode))
            p.Step(tick(1), {"A": 2})
            p.Step(tick(2, liquidate=True), {})
            end = p.advance(tick(3, 10050, 1, session_end=True))
            self.assertEqual(p.ledger[-1]["kind"], status)
            if session_mode == "intraday":
                self.assertEqual(end["positions"], {"A": 1})
                self.assertEqual(end["pending"]["A"]["side"], "sell")
                self.assertEqual(restart(p).summary()["liquidation_failures"], 1)
            else:
                self.assertEqual(end["positions"], {"A": 2})
                self.assertFalse(end["pending"])
                self.assertEqual(p.summary()["liquidation_failures"], 0)

    def test_split_and_net_dividend_are_accounted_exactly_once(self):
        split = dict(kind="split", symbol="A", id="S", numerator=2)
        dividend = dict(kind="dividend", symbol="A", id="D", amount=20)
        p = Portfolio()
        p.Step(tick(1), {"A": 2})
        p.Step(tick(2), {"A": 0})
        p.Step(tick(3, 5000, day="2026-01-05", corporate_actions=[split, dividend]), {})
        self.assertEqual(p.account()["positions"], {"A": 4})
        self.assertEqual(p.account()["cost_basis"], {"A": 20020})
        self.assertFalse(p.account()["pending"])
        self.assertEqual(p.account()["equity"], 100060)
        p = restart(p)
        p.Step(tick(4, 5000, day="2026-01-05", corporate_actions=[dividend]), {})
        self.assertEqual(p.summary()["realized_pnl"], 80)
        self.assertEqual(p.summary()["equity"], 100060)
        before = p.save()
        for bad in (dict(dividend, amount=100), dict(split, id="reverse", denominator=3)):
            with self.assertRaises(ValueError):
                p.advance(tick(5, corporate_actions=[bad]))
            self.assertEqual(before, p.save())

    def test_colliding_budget_is_deterministic_and_never_double_spent(self):
        def run(symbols):
            p = Portfolio(dict(capital=35000))
            actions = {s: 3 for s in symbols}
            state = p.Step(tick(1, candidates=symbols, bars={s: quote(10000) for s in symbols}), actions)
            self.assertEqual(state["reserved_cash"], 30030)
            p.Step(tick(2, candidates=[], bars={s: quote(10100) for s in symbols}), {})
            self.assertEqual(p.account()["positions"], {"A": 2, "B": 1})
            self.assertEqual(p.account()["cash"], 4670)
            return p.save()

        self.assertEqual(run(["A", "B"]), run(["B", "A", "B"]))

    def test_bad_actions_and_conflicting_retransmission(self):
        p = Portfolio()
        for target in (True, -1, 1.0, "BUY", None):
            with self.assertRaises(ValueError):
                p.Step(tick(1), {"A": target})
        self.assertIsNone(p.account()["ts"])
        p.Step(tick(1), {"A": 1})
        with self.assertRaises(ValueError):
            p.Step(tick(1), {"A": 2})
        with self.assertRaises(ValueError):
            p.advance(tick(1, 11000))
        with self.assertRaises(ValueError):
            p.advance(tick(0))
        saved = p.save()
        saved["state"]["cash"] += 1
        with self.assertRaises(ValueError):
            Portfolio.restore(saved)


class BenchmarkTests(unittest.TestCase):
    def test_warmup_no_trades_or_metrics_and_symbol_reset(self):
        frames = [tick(1, 9000, warmup=True, reset=True), tick(2, 11000),
                  tick(3, 12000, reset=True), tick(4, 11500)]
        result = simulate(frames, "rule")
        self.assertEqual([p["ts"] for p in result["curve"]], [2, 3, 4])
        self.assertEqual(result["ledger"][0]["ts"], 2)
        self.assertEqual(result["decisions"][0]["memory_before"], {"A": 9000})
        self.assertEqual(result["decisions"][0]["actions"], {"A": 1})
        self.assertEqual(result["decisions"][1]["memory_before"], {})
        self.assertEqual(result["decisions"][1]["account"]["positions"], {"A": 1})
        calls = []

        def strategy(frame, account):
            calls.append((frame["ts"], frame.get("reset", False)))
            return {"A": 20} if frame.get("warmup") else {}

        custom = simulate(frames, strategy)
        self.assertEqual(calls, [(1, True), (2, False), (3, True)])
        self.assertEqual(custom["ledger"], [])
        self.assertEqual(custom["summary"]["equity"], 100000)

    def test_final_training_frame_includes_delayed_fill_after_warmup(self):
        frames = [tick(1, 9000, warmup=True), tick(2), tick(3, volume=0),
                  tick(4, bars={"A": quote(10000, high=10100, close=10100)})]
        q = train_shared_q(frames, epochs=1)
        # 상승 상태의 매수 하나만 갱신. 마지막 체결 순손익 90원 = 9bp.
        self.assertEqual([i for i, w in enumerate(q) if w], [9])
        self.assertAlmostEqual(q[9], 1.8)
        frames[1]["reset"] = True
        q = train_shared_q(frames, epochs=1)
        self.assertEqual([i for i, w in enumerate(q) if w], [5])
        self.assertAlmostEqual(q[5], 1.8)

    def test_intraday_liquidation_succeeds_only_with_available_next_open(self):
        frames = [tick(1), tick(2, liquidate=True), tick(3, 12000, open_ts=2, session_end=True)]
        liquidated = simulate(frames, "hold", {"session_mode": "intraday"})
        self.assertFalse(liquidated["summary"]["positions"])
        self.assertEqual(liquidated["summary"]["liquidation_failures"], 0)
        self.assertEqual(liquidated["ledger"][-1]["side"], "sell")
        self.assertEqual(liquidated["ledger"][-1]["price"], 12000)
        frames[-1]["bars"]["A"]["volume"] = 0
        failed = simulate(frames, "hold", {"session_mode": "intraday"})
        self.assertEqual(failed["summary"]["liquidation_failures"], 1)
        self.assertEqual(failed["summary"]["positions"], {"A": 1})

    def test_forced_exit_cost_is_attributed_to_last_actual_q_choice(self):
        frames = [tick(1), tick(2, liquidate=True), tick(3, 11000, session_end=True)]
        q = train_shared_q(frames, {"session_mode": "intraday"}, epochs=1)
        self.assertEqual([i for i, w in enumerate(q) if w], [5])
        # 1000 closing gain less 10 + 11 commission and 22 sell tax.
        self.assertAlmostEqual(q[5], 0.2 * 95.7)

    def test_controls_use_same_candidate_and_first_possible_fill(self):
        frames = [tick(1, candidates=[]), tick(2), tick(3, volume=0), tick(4, 10500), tick(5, 11000)]
        original = deepcopy(frames)
        results = compare(frames, weights=[0, 1] * 6)
        self.assertEqual(frames, original)
        self.assertEqual(set(results), {"cash", "rule", "shared_q", "hold", "all_hold"})
        self.assertTrue(results["all_hold"]["reference_only"])
        self.assertEqual(results["cash"]["summary"]["return_pct"], 0)
        self.assertEqual(results["hold"]["ledger"], results["shared_q"]["ledger"])
        self.assertEqual(results["hold"]["summary"], results["shared_q"]["summary"])
        self.assertEqual(results["hold"]["ledger"][-1]["executed_at"], 4)
        self.assertEqual(results["hold"]["summary"]["return_pct"], 0.49)
        for i, f in enumerate(frames):
            f["bars"]["MOON"] = quote(100 * 4**i)
        expanded = compare(frames, weights=[0, 1] * 6)
        for key in ("cash", "rule", "shared_q", "hold"):
            self.assertEqual(results[key], expanded[key])
        self.assertNotEqual(results["all_hold"], expanded["all_hold"])

    def test_custom_strategy_sees_the_predecision_account_only(self):
        def strategy(frame, account):
            if frame["ts"] == 1:
                self.assertFalse(account["positions"])
                account["cash"] = 10000000
                frame["bars"]["A"]["close"] = 5
                return {"A": 1}
            self.assertEqual(account["positions"], {"A": 1})
            return {"A": 0}

        frames = [tick(1), tick(2, 10200), tick(3, 10500)]
        result = simulate(frames, strategy)
        self.assertEqual(result["summary"]["cash"], 100259)
        self.assertEqual(result["summary"]["trades"], 2)
        self.assertEqual(result["decisions"][0]["account"]["cash"], 100000)
        frames[-1] = tick(3, 8900)
        self.assertEqual(result["decisions"], simulate(frames, strategy)["decisions"])

    def test_training_and_symbol_memory_are_invariant_to_order_and_duplicates(self):
        def market(codes):
            return [tick(t, bars={s: quote(1000 + int(s)*10 + 5*(t % 4)) for s in codes},
                         candidates=codes) for t in range(1, 16)]

        symbols = [str(i) for i in range(20)]
        frames = market(symbols)
        permuted = market(symbols[::-1] + ["0", "1"])
        q = train_shared_q(frames, seed=7, epochs=4)
        self.assertEqual(len(q), 12)
        self.assertNotEqual(q, [0] * 12)
        self.assertEqual(q, train_shared_q(permuted, seed=7, epochs=4))
        base = simulate(frames, "shared_q", weights=q)
        self.assertEqual(base, simulate(permuted, "shared_q", weights=q))
        self.assertEqual(base["decisions"][1]["memory_before"],
                         {s: frames[0]["bars"][s]["close"] for s in symbols})
        self.assertEqual(base, json.loads(json.dumps(base, allow_nan=False)))

    def test_bad_config_or_unsupported_evaluation(self):
        for config in ({"capital": 0}, {"lot": True}, {"slip_bps": -1}, {"unexpected": 1},
                       {"session_mode": "unlimited"}, {"participation_bps": 10001}):
            with self.assertRaises(ValueError):
                Portfolio(config)
        for strategy in ("unknown", "shared_q"):
            with self.assertRaises(ValueError):
                simulate([tick(1), tick(2)], strategy)
        with self.assertRaises(ValueError):
            train_shared_q([tick(2), tick(1)])
