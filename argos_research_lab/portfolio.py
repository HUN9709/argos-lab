"""LAB-04. One long-only virtual account, integer money and whole shares.

advance() processes outstanding orders, then exposes the current close. submit()
reserves one batch of targets against that snapshot. No order can use its own bar.
Without an explicit open_ts the next bar's timestamp is a discrete execution clock.
"""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import random

from .learning import DecisionRunner, Observation, RLAlgorithmBase, _offset, _validated_weights


DEFAULT_CONFIG = dict(capital=100000, fee_bps=10, tax_bps=20, slip_bps=0,
                      delay_seconds=0, ttl_seconds=0, lot=1, session_mode="carry",
                      max_position_bps=10000, participation_bps=10000)
_BPS = 10000


def _int(value, minimum=0, maximum=2**53 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("허용 범위의 정수만 사용할 수 있습니다.")
    return value


def _symbol(symbol):
    if type(symbol) is not str or not symbol or symbol.strip() != symbol:
        raise ValueError("종목 코드를 확인하세요.")
    return symbol


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def normalize_config(config=None):
    if config is None:
        config = {}
    if type(config) is not dict or config.keys() - DEFAULT_CONFIG.keys():
        raise ValueError("지원하지 않는 가상계좌 설정입니다.")
    result = {**DEFAULT_CONFIG, **config}
    if result["session_mode"] not in ("carry", "intraday"):
        raise ValueError("장 마감 정책은 carry 또는 intraday여야 합니다.")
    for key in ("capital", "lot"):
        _int(result[key], 1)
    for key in ("ttl_seconds", "delay_seconds"):
        _int(result[key])
    for key in ("max_position_bps", "participation_bps"):
        _int(result[key], 1, _BPS)
    for key in ("fee_bps", "tax_bps", "slip_bps"):
        _int(result[key], 0, _BPS - 1)
    if result["fee_bps"] + result["tax_bps"] >= _BPS:
        raise ValueError("매도 비용은 매도 대금을 초과할 수 없습니다.")
    return result


def _validate_bars(bars):
    if type(bars) is not dict:
        raise ValueError("종목별 시세가 필요합니다.")
    for symbol, bar in bars.items():
        _symbol(symbol)
        if type(bar) is not dict:
            raise ValueError("시세 형식을 확인하세요.")
        op, close = _int(bar.get("open"), 1), _int(bar.get("close"), 1)
        _int(bar.get("volume"))
        _int(bar.get("low", min(op, close)), 1, min(op, close))
        _int(bar.get("high", max(op, close)), max(op, close))
        for side in ("bid", "ask"):
            if side in bar:
                _int(bar[side], 1)
            if side + "_volume" in bar:
                _int(bar[side + "_volume"])
        if "bid" in bar and "ask" in bar and bar["bid"] > bar["ask"]:
            raise ValueError("매수 호가가 매도 호가보다 높습니다.")


def _validate_actions(actions):
    if type(actions) is not dict:
        raise ValueError("종목별 목표 수량이 필요합니다.")
    for symbol, target in actions.items():
        _symbol(symbol)
        if target != "cancel":
            _int(target)


class Portfolio:
    """잔고·예약·체결 비용을 관리한다. 보상과 정책 코드는 받지 않는다."""

    def __init__(self, config=None):
        self.config = normalize_config(config)
        self.ledger = []
        self._state = dict(
            ts=None, day=None, cash=self.config["capital"], positions={}, cost_basis={},
            marks={}, pending={}, flows={}, events={}, candidates=[], quoted=[],
            fees=0, taxes=0, slippage=0, turnover=0, realized_pnl=0, trades=0,
            rejections=0, liquidation_failures=0, unfilled=0, partial=0,
            session_end=False, liquidate=False, frame_hash=None, action_hash=None,
        )

    def _record(self, kind, symbol, **fields):
        self.ledger.append(dict(ts=self._state["ts"], kind=kind, symbol=symbol, **fields))

    def _reserved(self):
        return sum(order["reserved"] for order in self._state["pending"].values())

    def _equity(self):
        s = self._state
        return s["cash"] + sum(q * s["marks"][k] for k, q in s["positions"].items())

    def account(self):
        s = self._state
        reserved = self._reserved()
        return dict(ts=s["ts"], day=s["day"], cash=s["cash"], equity=self._equity(),
                    available_cash=s["cash"] - reserved, reserved_cash=reserved,
                    stale_marks=sorted(s["positions"].keys() - set(s["quoted"])),
                    positions=s["positions"].copy(), cost_basis=s["cost_basis"].copy(),
                    marks=s["marks"].copy(), pending={k: v.copy() for k, v in s["pending"].items()})

    def summary(self):
        s = self._state
        account = self.account()
        capital = self.config["capital"]
        result = {key: s[key] for key in ("fees", "taxes", "slippage", "turnover", "trades",
                                          "rejections", "realized_pnl", "liquidation_failures",
                                          "unfilled", "partial")}
        return {**account, **result, "capital": capital, "open_orders": len(s["pending"]),
                "return_pct": 100 * (account["equity"] - capital) / capital}

    def save(self):
        data = dict(schema=1, config=self.config, state=self._state, ledger=self.ledger)
        return {**deepcopy(data), "sha256": _digest(data)}

    @classmethod
    def restore(cls, snapshot):
        keys = {"schema", "config", "state", "ledger", "sha256"}
        if type(snapshot) is not dict or set(snapshot) != keys:
            raise ValueError("가상계좌 저장 형식이 다릅니다.")
        data = deepcopy(snapshot)
        checksum = data.pop("sha256")
        _int(data["schema"], 1, 1)
        if checksum != _digest(data):
            raise ValueError("가상계좌 기록이 손상됐습니다.")
        obj = cls(data["config"])
        if (type(data["ledger"]) is not list or type(data["state"]) is not dict
                or data["state"].keys() != obj._state.keys()):
            raise ValueError("가상계좌 저장 항목이 다릅니다.")
        obj._state, obj.ledger = data["state"], data["ledger"]
        obj._audit()
        return obj

    def _audit(self):
        s = self._state
        if s["positions"].keys() != s["cost_basis"].keys():
            raise ValueError("보유 종목과 원가가 다릅니다.")
        if s["cash"] < self._reserved() or s["cash"] != self.config["capital"] + sum(s["flows"].values()):
            raise ValueError("현금 또는 예약 잔고가 일치하지 않습니다.")
        if s["cash"] + sum(s["cost_basis"].values()) != self.config["capital"] + s["realized_pnl"]:
            raise ValueError("실현 손익이 일치하지 않습니다.")
        for symbol, order in s["pending"].items():
            if order["side"] == "sell" and order["qty"] > s["positions"].get(symbol, 0):
                raise ValueError("매도 예약 수량을 확인하세요.")

    def _cashflow(self, symbol, amount):
        s = self._state
        s["cash"] += amount
        s["flows"][symbol] = s["flows"].get(symbol, 0) + amount

    def _cancel(self, symbol, reason, kind="cancelled"):
        order = self._state["pending"].pop(symbol, None)
        if order:
            self._record(kind, symbol, reason=reason, **order)

    def _corporate(self, events):
        """분할은 정수 수량만 지원. 배당은 지급일의 주당 순입금액이다."""
        s = self._state
        for event in events:
            if type(event) is not dict:
                raise ValueError("기업행사 형식을 확인하세요.")
            uid = _symbol(event.get("id"))
            symbol = _symbol(event.get("symbol"))
            digest = _digest(event)
            if uid in s["events"]:
                if s["events"][uid] != digest:
                    raise ValueError("기존 기업행사와 내용이 다릅니다.")
                continue
            qty = s["positions"].get(symbol, 0)
            if event.get("kind") == "split":
                num = _int(event.get("numerator"), 1)
                den = _int(event.get("denominator", 1), 1)
                if qty * num % den:
                    raise ValueError("단주 정산 조건이 없는 분할은 처리할 수 없습니다.")
                self._cancel(symbol, "split")
                if qty:
                    s["positions"][symbol] = qty * num // den
                    s["marks"][symbol] = max(1, s["marks"][symbol] * den // num)
                self._record("split", symbol, id=uid, before=qty, qty=qty * num // den)
            elif event.get("kind") == "dividend":
                amount = qty * _int(event.get("amount"))
                self._cashflow(symbol, amount)
                s["realized_pnl"] += amount
                self._record("dividend", symbol, id=uid, qty=qty, amount=amount)
            else:
                raise ValueError("지원하지 않는 기업행사입니다.")
            s["events"][uid] = digest

    def _price(self, ref, side):
        delta = (ref * self.config["slip_bps"] + _BPS - 1) // _BPS
        return ref + delta if side == "buy" else max(1, ref - delta)

    def _buy_cost(self, qty, price):
        amount = qty * price
        return amount + amount * self.config["fee_bps"] // _BPS

    def _affordable(self, cash, price):
        # price * n + floor(price * n * fee / 10000) <= cash
        return ((cash + 1) * _BPS - 1) // (price * (_BPS + self.config["fee_bps"]))

    def _attempt(self, symbol, bar, at):
        s = self._state
        order = s["pending"][symbol]
        if order["expires"] is not None and at > order["expires"]:
            self._cancel(symbol, "ttl", "expired")
            return
        side = order["side"]
        book = "ask" if side == "buy" else "bid"
        reason = None
        # At zero latency, adjacent bars have distinct close/open events at
        # the same second. A positive delay requires a strictly later event.
        if (at < order["eligible_after"] or
                (at == order["eligible_after"] and self.config["delay_seconds"] > 0)):
            reason = "latency"
        elif bar is None:
            reason = "missing"
        else:
            ref = bar.get(book, bar["open"])
            price = self._price(ref, side)
            volume = bar["volume"] * self.config["participation_bps"] // _BPS
            qty = min(order["qty"], volume, bar.get(book + "_volume", volume))
            if not qty:
                reason = "liquidity"
            elif side == "buy":
                available = s["cash"] - self._reserved() + order["reserved"]
                cap = order["max_notional"] // price - s["positions"].get(symbol, 0)
                qty = min(qty, self._affordable(available, price), cap)
                if cap <= 0:
                    reason = "position_limit"
                elif not qty:
                    reason = "cash"
        if reason:
            s["unfilled"] += 1
            self._record("unfilled", symbol, reason=reason, **order)
            return

        gross = qty * price
        fee = gross * self.config["fee_bps"] // _BPS
        tax = 0 if side == "buy" else gross * self.config["tax_bps"] // _BPS
        slip = qty * abs(ref - price)
        positions, basis = s["positions"], s["cost_basis"]
        if side == "buy":
            self._cashflow(symbol, -gross - fee)
            positions[symbol] = positions.get(symbol, 0) + qty
            basis[symbol] = basis.get(symbol, 0) + gross + fee
            # A gap may consume the original reserve. Never promise cash twice.
            remaining = order["qty"] - qty
            free = s["cash"] - self._reserved() + order["reserved"]
            order["reserved"] = min(free, self._buy_cost(remaining, order["estimate"]))
        else:
            self._cashflow(symbol, gross - fee - tax)
            removed = basis[symbol] * qty // positions[symbol]
            s["realized_pnl"] += gross - fee - tax - removed
            positions[symbol] -= qty
            basis[symbol] -= removed
            if positions[symbol] == 0:
                del positions[symbol], basis[symbol]
        order["qty"] -= qty
        s["fees"] += fee
        s["taxes"] += tax
        s["slippage"] += slip
        s["turnover"] += gross
        s["trades"] += 1
        if order["qty"]:
            s["partial"] += 1
        else:
            del s["pending"][symbol]
        self._record("partial" if order["qty"] else "filled", symbol, side=side, qty=qty,
                     remaining=order["qty"], price=price, reference=ref, fee=fee, tax=tax,
                     slippage=slip, delay=at - order["submitted"], executed_at=at,
                     submitted=order["submitted"], cash=s["cash"], held=positions.get(symbol, 0))

    def advance(self, frame):
        """Process one market update, without accepting any new proposal yet."""
        if type(frame) is not dict or type(frame.get("candidates")) is not list:
            raise ValueError("시세와 후보 목록을 확인하세요.")
        ts = _int(frame.get("ts"))
        bars = frame.get("bars")
        _validate_bars(bars)
        candidates = sorted(set(_symbol(code) for code in frame["candidates"]))
        day = frame.get("day", str(ts // 86400))
        end, exit_due = frame.get("session_end", False), frame.get("liquidate", False)
        if type(day) is not str or type(end) is not bool or type(exit_due) is not bool:
            raise ValueError("거래일과 마감 신호를 확인하세요.")
        s = self._state
        at = _int(frame.get("open_ts", ts), 0, ts)
        events = frame.get("corporate_actions", [])
        if type(events) is not list:
            raise ValueError("기업행사 목록을 확인하세요.")
        fingerprint = _digest([ts, at, day, bars, candidates, end, exit_due, events])
        if ts == s["ts"] and fingerprint == s["frame_hash"]:
            return self.account()
        if s["ts"] is not None and (ts <= s["ts"] or at < s["ts"]):
            raise ValueError("중복 시각의 변경 또는 역순 자료를 사용할 수 없습니다.")
        overnight = s["day"] is not None and day != s["day"]
        if events:
            backup, count = deepcopy(s), len(self.ledger)
        s.update(ts=ts, day=day, candidates=candidates, quoted=sorted(bars),
                 session_end=end, frame_hash=fingerprint, action_hash=None,
                 liquidate=exit_due or (s["liquidate"] and not overnight))
        if events:
            try:
                self._corporate(events)
            except ValueError:
                self._state = backup
                del self.ledger[count:]
                raise
        if overnight:
            for symbol, qty in sorted(s["positions"].items()):
                if symbol in bars:
                    gap = qty * (bars[symbol]["open"] - s["marks"][symbol])
                    self._record("gap", symbol, pnl=gap, qty=qty, price=bars[symbol]["open"])
        for symbol in sorted(s["pending"]):
            self._attempt(symbol, bars.get(symbol), at)
            # A still-open remainder can expire between the opening auction and
            # the next decision. Release the reservation before the close snapshot.
            order = s["pending"].get(symbol)
            if order and order["expires"] is not None and ts > order["expires"]:
                self._cancel(symbol, "ttl", "expired")
        for symbol in sorted(set(candidates) | set(s["positions"]) | set(s["pending"])):
            if symbol in bars:
                s["marks"][symbol] = bars[symbol]["close"]
        if end:
            intraday = self.config["session_mode"] == "intraday"
            if intraday:
                for symbol in sorted(s["pending"]):
                    if s["pending"][symbol]["side"] == "buy":
                        self._cancel(symbol, "session_end")
            for symbol, qty in sorted(s["positions"].items()):
                if intraday:
                    s["liquidation_failures"] += 1
                self._record("liquidation_failed" if intraday else "carry", symbol, qty=qty)
        self._audit()
        return self.account()

    def _reject(self, symbol, reason, target):
        self._state["rejections"] += 1
        self._record("rejected", symbol, reason=reason, target=target)

    def _reserve(self, symbol, side, qty, estimate, target, limit=None):
        s = self._state
        ts = s["ts"]
        ttl = self.config["ttl_seconds"]
        order = dict(side=side, qty=qty, estimate=estimate, submitted=ts, max_notional=limit,
                     reserved=self._buy_cost(qty, estimate) if side == "buy" else 0,
                     eligible_after=ts + self.config["delay_seconds"],
                     expires=ts + ttl if ttl else None)
        s["pending"][symbol] = order
        self._record("submitted", symbol, target=target, **order)

    def submit(self, actions):
        """All requested quantities are targets. Omitted symbols retain open orders."""
        _validate_actions(actions)
        s = self._state
        if s["ts"] is None:
            raise ValueError("먼저 시세를 반영하세요.")
        digest = _digest(actions)
        if s["action_hash"] is not None:
            if digest == s["action_hash"]:
                return self.account()
            raise ValueError("같은 시각의 제안은 한 번에 제출하세요.")
        actions = actions.copy()
        if self.config["session_mode"] == "intraday":
            if s["session_end"]:
                # Never create a last-second exit with hindsight at the close.
                actions = {}
            elif s["liquidate"]:
                actions = {symbol: 0 for symbol in set(s["positions"]) | set(s["pending"])}
        requests = {}
        limit = self._equity() * self.config["max_position_bps"] // _BPS
        for symbol in sorted(actions):
            target = actions[symbol]
            held = s["positions"].get(symbol, 0)
            pending = s["pending"].get(symbol)
            if target == "cancel":
                self._cancel(symbol, "explicit")
                continue
            delta = target - held
            side = "buy" if delta > 0 else "sell"
            if pending and pending["side"] == side and pending["qty"] == abs(delta):
                continue
            if delta > 0 and symbol not in s["candidates"]:
                self._reject(symbol, "not_selected", target)
                continue
            if delta and symbol not in s["quoted"]:
                self._reject(symbol, "missing", target)
                continue
            self._cancel(symbol, "replaced")
            if delta < 0:
                self._reserve(symbol, side, -delta, self._price(s["marks"][symbol], side), target)
            elif delta > 0:
                price = self._price(s["marks"][symbol], side)
                qty = min(delta, limit // price - held)
                if qty <= 0:
                    self._reject(symbol, "position_limit", target)
                else:
                    requests[symbol] = (qty, price)

        # Proportional allocation from the same cash snapshot. Fractional shares
        # are distributed by largest remainder, then permanent symbol ID.
        cash = s["cash"] - self._reserved()
        total = sum(self._buy_cost(q, p) for q, p in requests.values())
        alloc = {k: min(q, q * cash // total) for k, (q, p) in requests.items()}
        left = cash - sum(self._buy_cost(alloc[k], p) for k, (q, p) in requests.items())
        for symbol in sorted(requests, key=lambda k: (-(requests[k][0] * cash % total), k)):
            qty, price = requests[symbol]
            n = alloc[symbol]
            extra = self._buy_cost(n + 1, price) - self._buy_cost(n, price)
            if n < qty and extra <= left:
                alloc[symbol] += 1
                left -= extra
        for symbol, qty in alloc.items():
            if qty:
                self._reserve(symbol, "buy", qty, requests[symbol][1], actions[symbol], limit)
            else:
                self._reject(symbol, "cash", actions[symbol])
        s["action_hash"] = digest
        self._audit()
        return self.account()

    def Step(self, frame, actions):
        _validate_actions(actions)
        self.advance(frame)
        return self.submit(actions)


STRATEGIES = ("cash", "hold", "rule", "shared_q", "all_hold")


def _contribution(portfolio, symbol):
    state = portfolio._state
    return (state["flows"].get(symbol, 0)
            + state["positions"].get(symbol, 0) * state["marks"].get(symbol, 0))


def _observation(frame, symbol, account, step):
    bar = frame["bars"][symbol]
    return Observation(symbol, step, bar["open"], bar["close"], account["available_cash"],
                       int(symbol in account["positions"]))


def _update_q(model, previous, frame, account, portfolio, step, memory, terminal):
    # All simultaneous TD targets read the same previous Q table. Average within a
    # state-action cell to avoid making the last symbol in a batch more important.
    updates = defaultdict(list)
    deferred = {}
    for symbol, (index, value, start) in previous.items():
        # A delayed/partially filled action cannot be replaced by a new policy
        # choice yet. Its cash flow remains attributed to that original choice.
        if not terminal and (symbol in account["pending"] or symbol not in frame["bars"]):
            deferred[symbol] = (index, value, start)
            continue
        reward = (_contribution(portfolio, symbol) - value) * _BPS / portfolio.config["capital"]
        future = 0.0
        if not terminal:
            obs = _observation(frame, symbol, account, step)
            future = max(model.Execute(obs, memory[symbol]).scores)
        updates[index].append(reward + 0.9 ** (step - start) * future - model.weights[index])
    weights = list(model.weights)
    for index, changes in updates.items():
        weights[index] += 0.2 * sum(changes) / len(changes)
    model.weights = tuple(weights)
    return deferred


def _episode(frames, strategy, config, model=None, rng=None):
    portfolio = Portfolio(config)
    training = rng is not None
    runner = DecisionRunner(model.Execute) if model else None
    curve, decisions = [], []
    memory, previous = {}, {}
    step = 0
    for index, frame in enumerate(frames):
        if strategy == "all_hold":
            frame = {**frame, "candidates": sorted(frame["bars"])}
        reset = frame.get("reset", False)
        if reset:
            memory.clear()
        if frame.get("warmup", False):
            # No orders, optimizer updates, account moves or valuation rows.
            if callable(strategy):
                view = portfolio.account()
                view.update(ts=frame["ts"], day=frame.get("day"))
                strategy(deepcopy(frame), view)
            else:
                _validate_bars(frame["bars"])
                for symbol in sorted(set(frame["candidates"]).intersection(frame["bars"])):
                    memory[symbol] = frame["bars"][symbol]["close"]
            continue
        account = portfolio.advance(frame)
        terminal = index == len(frames) - 1
        forced = (portfolio.config["session_mode"] == "intraday"
                  and (portfolio._state["liquidate"] or frame.get("session_end", False)))
        if training and (not forced or terminal or reset or frame.get("session_end")):
            # Attribute the cost of a compulsory exit to the preceding choice.
            previous = _update_q(model, previous, frame, account, portfolio, step, memory,
                                 terminal or reset or forced)
        if not training:
            value = account["equity"]
            curve.append(dict(ts=account["ts"], day=account["day"], equity=value,
                              cash=account["cash"], exposure=(value-account["cash"])/value if value else 0))
        if terminal:
            break
        active = set(frame["candidates"])
        watch = active | set(account["positions"]) | set(account["pending"])
        before = memory.copy()
        actions = {}
        if callable(strategy):
            # The caller cannot mutate the account or backfill the market tape.
            actions = strategy(deepcopy(frame), deepcopy(account))
        else:
            for symbol in sorted(watch.intersection(frame["bars"])):
                obs = _observation(frame, symbol, account, step)
                last = memory.get(symbol)
                memory[symbol] = obs.close
                if symbol in account["pending"] or symbol in previous or forced:
                    continue
                if strategy in ("hold", "all_hold"):
                    if not obs.held and symbol in active:
                        actions[symbol] = portfolio.config["lot"]
                elif strategy == "rule" and last is not None:
                    if obs.close > last and not obs.held and symbol in active:
                        actions[symbol] = portfolio.config["lot"]
                    elif obs.close < last and obs.held:
                        actions[symbol] = 0
                elif strategy == "shared_q":
                    decision = runner.decide(obs, last, rng)
                    memory[symbol] = decision["memory_after"]
                    target = decision["target"]
                    if target != obs.held:
                        actions[symbol] = target * portfolio.config["lot"]
                    if training:
                        previous[symbol] = (_offset(obs, last) + target,
                                            _contribution(portfolio, symbol), step)
        portfolio.submit(actions)
        if not training:
            decisions.append(dict(ts=frame["ts"], step=step, actions=actions.copy(), account=account,
                                  memory_before=before, memory_after=memory.copy()))
        step += 1
    if training:
        return None
    return dict(strategy="custom" if callable(strategy) else strategy,
                reference_only=strategy == "all_hold", summary=portfolio.summary(),
                curve=curve, ledger=portfolio.ledger, decisions=decisions)


def _frames(frames):
    items = tuple(frames)
    active = 0
    for frame in items:
        if type(frame) is not dict:
            raise ValueError("시세 프레임 형식이 올바르지 않습니다.")
        _int(frame.get("ts"))
        if type(frame.get("warmup", False)) is not bool or type(frame.get("reset", False)) is not bool:
            raise ValueError("예열·초기화 여부는 논리값으로 지정하세요.")
        if frame.get("warmup", False):
            if active:
                raise ValueError("메모리 예열은 평가 구간 시작 전에만 가능합니다.")
        else:
            active += 1
    if active < 2:
        raise ValueError("판단과 다음 체결을 위해 두 시점 이상이 필요합니다.")
    if any(a["ts"] >= b["ts"] for a, b in zip(items, items[1:])):
        raise ValueError("서로 다른 시점의 자료를 시간순으로 전달하세요.")
    return items


def train_shared_q(frames, config=None, *, seed=42, epochs=10):
    """LAB-02의 공통 Q 정책을 훈련 구간의 종목별 실제 순자산 변화로 갱신한다."""
    _int(seed, 0, 2**31 - 1)
    _int(epochs, 1, 1000)
    frames = _frames(frames)
    model = RLAlgorithmBase()
    for epoch in range(epochs):
        _episode(frames, "shared_q", config, model, random.Random((epoch << 31) | seed))
    return list(model.weights)


def simulate(frames, strategy, config=None, *, weights=None):
    """고정 추론 전용. 마지막 시점은 미결 체결과 종가 평가만 수행한다."""
    if not callable(strategy) and strategy not in STRATEGIES:
        raise ValueError("지원하지 않는 기준 전략입니다.")
    model = None
    if strategy == "shared_q":
        model = RLAlgorithmBase()
        model.weights = _validated_weights(weights)
    return _episode(_frames(frames), strategy, config, model)


def compare(frames, config=None, *, weights):
    """독립 계좌 5개에 동일한 평가 구간과 비용을 적용한다."""
    frames = _frames(frames)
    return {name: simulate(frames, name, config, weights=weights) for name in STRATEGIES}
