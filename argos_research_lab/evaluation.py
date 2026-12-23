"""LAB-06. Read-only evaluation of simulated accounts. No policy updates or deployment."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
from random import Random
from statistics import fmean, median, stdev

from .artifacts import digest
from .portfolio import Portfolio, normalize_config, simulate


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(x):
    _check(type(x) in (float, int) and isfinite(x), "expected a finite measurement")
    return x


def _drawdown(values):
    peak = worst = 0
    for value in values:
        peak = max(peak, value)
        if peak:
            worst = min(worst, 100 * (value / peak - 1))
    return worst


def daily_stats(daily, *, annual_days=252, risk_free_pct=0.0):
    """Percent units. Compound each account separately. Sample SD of daily returns."""
    _check(type(annual_days) is int and annual_days > 0, "annualization must be positive")
    _number(risk_free_pct)
    dates = [row["day"] for row in daily]
    _check(dates and dates == sorted(set(dates)), "expected strictly increasing common days")
    curve, baseline, returns = [1.0], 1.0, []
    for row in daily:
        r, b = _number(row["return_pct"]), _number(row["baseline_pct"])
        _check(min(r, b) >= -100 and isclose(r - b, _number(row["excess_pct"]), abs_tol=1e-9),
               "invalid paired daily returns")
        curve.append(_number(curve[-1] * (1 + r / 100)))
        baseline = _number(baseline * (1 + b / 100))
        returns.append(r)
    sd = stdev(returns) if len(returns) > 1 else 0
    sharpe = sqrt(annual_days) * (fmean(returns) - risk_free_pct / annual_days) / sd if sd else None
    return dict(return_pct=(curve[-1] - 1) * 100, baseline_pct=(baseline - 1) * 100,
                excess_pct=(curve[-1] - baseline) * 100, max_drawdown_pct=_drawdown(curve),
                sharpe=sharpe, annual_days=annual_days, risk_free_pct=risk_free_pct)


def _replicate(frames, result, config):
    """Replay recorded actions only. A mutable policy is never called a second time."""
    book = Portfolio(config)
    decisions = result["decisions"]
    _check(len(decisions) == len(frames) - 1 and len(result["curve"]) == len(frames),
           "incomplete account timeline")
    for i, frame in enumerate(frames):
        if result["strategy"] == "all_hold":
            frame = {**frame, "candidates": sorted(frame["bars"])}
        account = book.advance(frame)
        if i < len(decisions):
            proposal = decisions[i]
            _check(proposal["step"] == i and proposal["ts"] == frame["ts"]
                   and digest(proposal["account"]) == digest(account), "pre-action account differs")
            book.submit(proposal["actions"])
    _check(digest(book.ledger) == digest(result["ledger"]) and digest(book.summary()) == digest(result["summary"]),
           "replayed ledger or final balances differ")


def _audit(frames, result, config):
    """Reconstruct money and holdings independently from fills and corporate events."""
    capital = cash = config["capital"]
    events = defaultdict(list)
    for event in result["ledger"]:
        events[event["ts"]].append(event)
    held, flows, marks = Counter(), Counter(), {}
    totals, closes, contributions = Counter(), {}, {}
    for frame, point in zip(frames, result["curve"], strict=True):
        ts, bars = frame["ts"], frame["bars"]
        day = frame.get("day", str(ts // 86400))
        for event in events.pop(ts, ()):
            symbol, kind = event["symbol"], event["kind"]
            if kind == "dividend":
                _check(event["qty"] == held[symbol], "inconsistent dividend position")
                flows[symbol] += event["amount"]
                cash += event["amount"]
            elif kind == "split":
                _check(event["before"] == held[symbol], "inconsistent split")
                if held[symbol]:
                    marks[symbol] = max(1, marks[symbol] * held[symbol] // event["qty"])
                    held[symbol] = event["qty"]
            elif kind in ("filled", "partial"):
                qty, price = event["qty"], event["price"]
                buy = event["side"] == "buy"
                gross = qty * price
                fee = gross * config["fee_bps"] // 10000
                tax = 0 if buy else gross * config["tax_bps"] // 10000
                bar = bars[symbol]
                reference = bar.get("ask" if buy else "bid", bar["open"])
                slip = qty * abs(reference - price)
                at = frame.get("open_ts", ts)
                _check((fee, tax, slip, at, at - event["submitted"]) ==
                       (event["fee"], event["tax"], event["slippage"], event["executed_at"], event["delay"]),
                       "execution costs or timing differ")
                flow = (-gross if buy else gross) - fee - tax
                cash += flow
                flows[symbol] += flow
                held[symbol] += qty if buy else -qty
                _check(held[symbol] >= 0 and (cash, held[symbol]) == (event["cash"], event["held"]),
                       "inconsistent cash flow")
                totals.update(fees=fee, taxes=tax, slippage=slip, trades=1, turnover=gross)
        marks.update({s: b["close"] for s, b in bars.items()})
        values = {s: flows[s] + held[s] * marks[s] for s in held}
        equity = capital + sum(values.values())
        _check(point == dict(ts=ts, day=day, equity=equity, cash=cash,
                            exposure=(equity - cash) / equity if equity else 0),
               "equity or exposure differs from independent reconstruction")
        closes[day] = equity
        contributions[day] = values
    summary = result["summary"]
    _check(not events and summary["cash"] == cash and summary["equity"] == equity
           and summary["positions"] == {s: q for s, q in held.items() if q}
           and all(summary[k] == totals[k] for k in ("fees", "taxes", "slippage", "trades", "turnover")),
           "inconsistent ledger totals")
    return closes, contributions


def _attribution(contributions, sizes, regimes):
    previous = {}
    by_size, by_regime = Counter(), Counter()
    for day, values in contributions.items():
        for symbol, value in values.items():
            change = value - previous.get(symbol, 0)
            if sizes is not None:
                bucket = sizes.get(symbol)
                if isinstance(bucket, dict):
                    bucket = bucket.get(day)
                by_size[bucket or "unclassified"] += change
            if regimes is not None:
                by_regime[regimes.get(day) or "unclassified"] += change
        previous = values
    return dict(symbol=previous, size=dict(by_size) if sizes is not None else None,
                regime=dict(by_regime) if regimes is not None else None)


def _post_trade(frames, fills):
    """Descriptive only. Signed next-close change, excluding missing or adjusted windows."""
    lookup = {f["ts"]: i for i, f in enumerate(frames)}
    values = {"buy": [], "sell": []}
    for fill in fills:
        index = lookup[fill["ts"]] + 1
        if index == len(frames):
            continue
        future, symbol = frames[index], fill["symbol"]
        if symbol not in future["bars"] or any(e["symbol"] == symbol for e in future.get("corporate_actions", ())):
            continue
        sign = 1 if fill["side"] == "buy" else -1
        values[fill["side"]].append(sign * 10000 * (future["bars"][symbol]["close"] / fill["price"] - 1))
    return {side: dict(n=len(sample), next_close_signed_bps=fmean(sample) if sample else None)
            for side, sample in values.items()}


def evaluate(frames, result, baseline, config=None, *, sizes=None, regimes=None, annual_days=252,
             risk_free_pct=0.0):
    """Compare a frozen simulation to an independently reproduced benchmark on identical frames."""
    cfg = normalize_config(config)
    capital = cfg["capital"]
    frames = list(frames)
    _check(baseline["strategy"] in ("hold", "rule", "cash") and not baseline["reference_only"],
           "expected an eligible comparison strategy")
    expected = simulate(frames, baseline["strategy"], cfg)
    _check(digest(expected) == digest(baseline), "benchmark or candidate set differs")
    active = [f for f in frames if not f.get("warmup")]
    _replicate(active, result, cfg)
    closes, contributions = _audit(active, result, cfg)
    base_closes, _ = _audit(active, baseline, cfg)
    prev = prev_base = capital
    daily = []
    summary, curve, ledger = result["summary"], result["curve"], result["ledger"]
    fills = [e for e in ledger if e["kind"] in ("partial", "filled")]
    date_of = {point["ts"]: point["day"] for point in curve}
    per_day = Counter(date_of[e["ts"]] for e in fills)
    for day, close in closes.items():
        base = base_closes[day]
        _check(prev > 0 and prev_base > 0, "daily return has no positive opening equity")
        r, b = 100 * (close - prev) / prev, 100 * (base - prev_base) / prev_base
        daily.append(dict(day=day, return_pct=r, baseline_pct=b, excess_pct=r - b, fills=per_day[day]))
        prev, prev_base = close, base
    report = daily_stats(daily, annual_days=annual_days, risk_free_pct=risk_free_pct)
    _check(isclose(report["return_pct"], summary["return_pct"], abs_tol=1e-8),
           "compounded daily returns do not match terminal equity")
    report.update(return_pct=summary["return_pct"], baseline_pct=baseline["summary"]["return_pct"],
                  excess_pct=summary["return_pct"] - baseline["summary"]["return_pct"])
    for key in ("trades", "fees", "taxes", "slippage", "rejections", "unfilled", "partial",
                "turnover", "open_orders", "liquidation_failures"):
        report[key] = summary[key]
    reasons = {kind: dict(Counter(e["reason"] for e in ledger if e["kind"] == kind))
               for kind in ("unfilled", "rejected", "cancelled", "expired")}
    no_trade = None
    if not fills:
        if not any(frame["candidates"] for frame in active[:-1]):
            no_trade = "no_candidates"
        elif any(reasons.values()):
            no_trade = "orders_not_filled"
        elif summary["open_orders"]:
            no_trade = "pending"
        else:
            no_trade = "no_entry"
    delays = [e["delay"] for e in fills]
    mean_equity = fmean(point["equity"] for point in curve)
    costs = sum(summary[k] for k in ("fees", "taxes", "slippage"))
    return dict(**report, daily=daily, baseline=baseline["strategy"], costs=costs,
                comparison_id=digest([cfg, baseline]),
                reconciled=True, reference_only=result["reference_only"], session_mode=cfg["session_mode"],
                exposure_pct=fmean(p["exposure"] for p in curve) * 100,
                turnover_pct=100 * summary["turnover"] / mean_equity if mean_equity else None,
                intraday_max_drawdown_pct=_drawdown([capital] + [p["equity"] for p in curve]),
                mean_delay_seconds=fmean(delays) if fills else None,
                max_delay_seconds=max(delays, default=None), delay_histogram=dict(Counter(map(str, delays))),
                reasons=reasons, no_trade_reason=no_trade,
                contribution=_attribution(contributions, sizes, regimes),
                post_trade=_post_trade(active, fills))


def _fixed_size(policy, cfg, learned_entry, learned_exit, hold_steps):
    """One lot per instrument, one entry episode per run (per session for intraday)."""
    entered = {}
    step = 0

    def propose(frame, account):
        nonlocal step
        raw = policy(frame, account)
        _check(type(raw) is dict and all(type(q) is int and q >= 0 for q in raw.values()),
               "timing requires separable nonnegative target quantities")
        if frame.get("warmup"):
            return {}
        if frame.get("reset") and cfg["session_mode"] == "intraday":
            entered.clear()
        step += 1
        targets = {}
        for symbol in sorted(set(frame["candidates"]) | set(account["positions"])):
            if symbol in account["positions"]:
                entered.setdefault(symbol, step)
                if (raw.get(symbol) == 0 if learned_exit else step - entered[symbol] + 1 >= hold_steps):
                    targets[symbol] = 0
            elif symbol not in entered and symbol not in account["pending"] and symbol in frame["bars"]:
                if not learned_entry or raw.get(symbol, 0) > 0:
                    targets[symbol] = cfg["lot"]
        return targets

    return propose


def timing(frames, policy_factory, config=None, *, hold_steps=3, separable=True):
    """Four independent counterfactuals. Coupled policies get only their actual joint outcome."""
    _check(type(hold_steps) is int and hold_steps > 0 and type(separable) is bool,
           "invalid exit horizon or separability flag")
    cfg, frames = normalize_config(config), list(frames)
    benchmark = simulate(frames, "hold", cfg)
    scenarios = {}
    for entry, exit_ in ((False, False), (True, False), (False, True), (True, True)):
        if not separable and not (entry and exit_):
            continue
        policy = policy_factory()
        if separable:
            policy = _fixed_size(policy, cfg, entry, exit_, hold_steps)
        simulation = simulate(frames, policy, cfg)
        name = ("learned" if entry else "immediate") + ("_learned" if exit_ else "_fixed")
        scenarios[name] = evaluate(frames, simulation, benchmark, cfg)
    return dict(separable=separable, lot=cfg["lot"] if separable else None,
                hold_steps=hold_steps if separable else None, scenarios=scenarios)


def _paired(results, family, seeds):
    """Reduce repeated seeds within each date, never append them as trading days."""
    common = None
    paired = {}
    for name in family:
        runs = results[name]
        _check(type(runs) is dict and set(runs) == set(seeds) and all(type(k) is int for k in runs),
               "all registered seeds are required")
        series = []
        for seed in seeds:
            run = runs[seed]
            _check(isinstance(run, dict) and run.get("reference_only") is False, "reference-only strategy")
            days = run.get("daily")
            _check(isinstance(days, list) and days, "missing paired market days")
            stats = daily_stats(days)
            _check(isclose(stats["max_drawdown_pct"], _number(run["max_drawdown_pct"]), abs_tol=1e-8)
                   and isclose(stats["return_pct"], _number(run["return_pct"]), abs_tol=1e-8),
                   "account summary and daily observations differ")
            _check(all(type(d.get("fills")) is int and d["fills"] >= 0 for d in days)
                   and type(run.get("trades")) is int and sum(d["fills"] for d in days) == run["trades"],
                   "daily fill counts differ")
            signature = (run["comparison_id"], run["baseline"], run["session_mode"],
                         [(d["day"], d["baseline_pct"]) for d in days])
            if common is None:
                common = signature
            _check(common == signature, "all strategies require the same benchmark and market days")
            series.append([round(100 * d["excess_pct"], 10) for d in days])
        paired[name] = [dict(day=d["day"], seed_edges_bps=list(values), edge_bps=median(values))
                        for d, values in zip(days, zip(*series), strict=True)]
    return paired


def _resample(comparisons, lengths, minimum):
    """4.6.6 moving blocks, centered one-sided tests and Holm family correction."""
    draws = 2000
    active = [row for row in comparisons if not row["reasons"]]
    if not active:
        return
    series = [[d["edge_bps"] for d in row["daily"]] for row in active]
    n = len(series[0])
    for length in lengths:
        rng = Random(4606 + length)
        samples = [[] for _ in series]
        for _ in range(draws):
            # Shared indices preserve cross-strategy correlation within each day.
            indices = []
            while len(indices) < n:
                start = rng.randrange(n - length + 1)
                indices.extend(range(start, start + min(length, n - len(indices))))
            for sample, values in zip(samples, series):
                sample.append(median(values[i] for i in indices))
        for row, sample in zip(active, samples):
            sample.sort()
            estimate = row["median_edge_bps"]
            hits = sum(x - estimate >= estimate - minimum for x in sample)
            row["blocks"].append(dict(length=length, ci95_bps=[sample[49], sample[1949]],
                                      p_one_sided=(hits + 1) / (draws + 1)))
    for row in active:
        row["ci95_bps"] = [min(b["ci95_bps"][0] for b in row["blocks"]),
                           max(b["ci95_bps"][1] for b in row["blocks"])]
        row["p_one_sided"] = max(b["p_one_sided"] for b in row["blocks"])
    previous = 0
    for rank, row in enumerate(sorted(active, key=lambda r: r["p_one_sided"])):
        previous = max(previous, min(1.0, (len(comparisons) - rank) * row["p_one_sided"]))
        row["p_holm"] = previous
        low, high = row["ci95_bps"]
        if low > minimum and previous <= .05:
            row["status"] = "supported"
        elif high < minimum:
            row["status"] = "below_threshold"
            row["reasons"].append("edge_too_small")
        else:
            row["reasons"].append("uncertain_edge")


def statistics_review(results, plan):
    """Evaluate a complete predeclared comparison family. Never grant trading authority."""
    _check(type(plan) is dict and type(results) is dict, "expected a registered plan and paired reports")
    family, seeds = plan.get("family"), plan.get("seeds")
    lengths = plan.get("blocks", [2, 3])
    _check(type(family) is list and family and all(type(k) is str and k for k in family)
           and len(set(family)) == len(family) and set(family) == set(results), "incomplete comparison family")
    for values, minimum, count in ((seeds, 0, 1), (lengths, 1, 2)):
        _check(type(values) is list and len(values) >= count and all(type(n) is int and n >= minimum for n in values)
               and len(set(values)) == len(values), "register unique seeds and at least two block lengths")
    for key in ("min_days", "min_trades"):
        _check(type(plan.get(key)) is int and plan[key] >= 1, "positive activity criteria required")
    for key in ("max_drawdown_pct", "max_delay_seconds", "min_edge_bps"):
        _check(_number(plan.get(key)) >= 0, "negative risk limit or threshold")
    stress = plan.get("stress", {})
    _check(type(stress) is dict and stress.keys() <= set(family)
           and all(type(v) is bool for v in stress.values()), "invalid stress outcomes")
    paired = _paired(results, family, seeds)
    needed = max(plan["min_days"], 4 * max(lengths))
    comparisons = []
    for name in family:
        days, runs = paired[name], list(results[name].values())
        reasons, failed = [], []
        if len(days) < needed:
            reasons.append("insufficient_days")
        if any(r.get("reconciled") is not True for r in runs):
            reasons.append("unreconciled")
        if plan.get("costs_confirmed") is not True:
            reasons.append("unknown_costs")
        if plan.get("latency_recorded") is not True or any(
                r["trades"] and r.get("max_delay_seconds") is None for r in runs):
            reasons.append("unknown_latency")
        if any(r["trades"] < plan["min_trades"] for r in runs):
            failed.append("insufficient_activity")
        if any(-r["max_drawdown_pct"] > plan["max_drawdown_pct"] or r["liquidation_failures"] for r in runs):
            failed.append("risk_limit")
        if any(r.get("max_delay_seconds") is not None and
               _number(r["max_delay_seconds"]) > plan["max_delay_seconds"] for r in runs):
            failed.append("delay_limit")
        if stress.get(name) is False:
            failed.append("cost_stress")
        if name not in stress and not failed:
            reasons.append("missing_stress")
        status = "below_threshold" if failed and not reasons else "inconclusive"
        comparisons.append(dict(strategy=name, daily=days, status=status, reasons=reasons + failed,
                                median_edge_bps=median(d["edge_bps"] for d in days),
                                blocks=[], ci95_bps=None, p_one_sided=None, p_holm=None))
    _resample(comparisons, lengths, plan["min_edge_bps"])
    return dict(days=len(paired[family[0]]), required_days=needed, comparisons=comparisons,
                seeds=seeds, blocks=lengths, adjustment="Holm", draws=2000, rng_seed=4606,
                confidence=.95, promoted=False, scope="exploration")
