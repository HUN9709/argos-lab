"""LAB-02용 합성 시장과 소형 표 형식 Q 학습기. 외부 계좌와 연결하지 않는다."""

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Callable


# 각 행은 (시가, 종가). 첫 행의 종가를 본 뒤 다음 행의 시가부터 거래할 수 있다.
_TRAIN = (
    (10000, 10000), (10030, 10100), (10150, 10300), (10300, 10400),
    (10410, 10300), (10290, 10150), (10150, 10000), (10000, 10000),
    (10010, 10150), (10150, 10300), (10340, 10480), (10480, 10460),
    (10450, 10300), (10310, 10200), (10200, 10020), (10050, 10120),
    (10120, 10280), (10260, 10410), (10410, 10410), (10400, 10590),
    (10560, 10480), (10450, 10200), (10240, 10050), (10050, 10120),
    (10130, 10360), (10340, 10500), (10510, 10620), (10610, 10500),
    (10520, 10430), (10430, 10200), (10190, 10150), (10140, 10160),
)
_TEST = (
    (10170, 10200), (10280, 10340), (10360, 10420), (10400, 10200),
    (10150, 10000), (10020, 10040), (10030, 10100), (10100, 10100),
    (10110, 10000), (9990, 10100), (10130, 10450), (10440, 10600),
    (10610, 10500), (10510, 10410), (10400, 10370), (10370, 10530),
    (10540, 10700),
)
_SYMBOL = "SYNTH"
_CAPITAL = 20000
_INITIAL = (0.0,) * 12  # 하락·보합·상승 × 미보유·보유 × 목표 0·1주


def dataset_info() -> dict:
    """start/end는 전체 합성 자료의 행 번호(양 끝 포함), step은 구간 내 판단 번호."""
    data = {"id": "synthetic-v1", "symbol": _SYMBOL, "initial_cash": _CAPITAL,
            "fill": "next_open", "valuation": "last_close", "fee": "ceil_per_fill",
            "train": {"start": 0, "end": len(_TRAIN) - 1, "steps": len(_TRAIN) - 1},
            "test": {"start": len(_TRAIN), "end": len(_TRAIN) + len(_TEST) - 1,
                     "steps": len(_TEST) - 1}}
    payload = json.dumps([data, _TRAIN, _TEST], sort_keys=True, separators=(",", ":"))
    return {**data, "sha256": hashlib.sha256(payload.encode()).hexdigest()}


def _integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 허용 범위는 정수 {low} ~ {high}입니다.")
    return value


def _number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError("정상 범위의 유한한 숫자가 필요합니다.")
    return float(value)


def _validated_weights(weights):
    if type(weights) not in (tuple, list) or len(weights) != len(_INITIAL):
        raise ValueError("Q 가중치의 형태가 일치하지 않습니다.")
    return tuple(_number(w) for w in weights)


@dataclass(frozen=True, slots=True)
class Observation:
    symbol: str
    step: int
    open: int
    close: int
    cash: int
    held: int


@dataclass(frozen=True, slots=True)
class PolicyOutput:
    scores: tuple[float, float]
    memory: int


@dataclass(frozen=True, slots=True)
class Transition:
    before: Observation
    after: Observation
    target: int
    fee: int
    status: str

    @property
    def net_change(self):
        def equity(obs):
            return obs.cash + obs.held * obs.close

        return equity(self.after) - equity(self.before)


@dataclass(frozen=True, slots=True)
class TrainContext:
    bars: tuple[tuple[int, int], ...]
    epochs: int
    seed: int
    cost_bps: int
    progress: Callable[[int, int], None]
    resume: dict | None
    checkpoint_callback: Callable[[dict], None] | None


def _offset(obs, memory):
    # 기억은 직전 봉의 종가. 구간을 처음 열 때는 보합으로 시작한다.
    previous = obs.close if memory is None else memory
    direction = (obs.close > previous) - (obs.close < previous)
    return 4 * (direction + 1) + 2 * obs.held


class RLAlgorithmBase:
    """기본 정책은 Q 표를 읽는다. 갱신은 학습기가 담당한다."""

    weights = _INITIAL

    def GetInputSpec(self):
        return ("symbol", "step", "open", "close", "cash", "held")

    def GetActionSpec(self):
        return (0, 1)

    def CreateTrainer(self):
        return TrainerBase(self)

    def Learn(self, ctx):
        return self.CreateTrainer().Train(ctx)

    def Execute(self, observation, memory):
        i = _offset(observation, memory)
        return PolicyOutput(self.weights[i:i + 2], observation.close)

    def Reward(self, transition):
        # 초기 자본 대비 체결 비용 차감 후 손익(bp)
        return transition.net_change * 10000 / _CAPITAL


def _check_specs(algorithm):
    # 이 합성 환경은 단일 후보와 목표 0·1주만 지원한다.
    if algorithm.GetInputSpec() != RLAlgorithmBase.GetInputSpec(algorithm):
        raise ValueError("합성 환경과 입력 규격이 다릅니다.")
    actions = algorithm.GetActionSpec()
    if (type(actions) is not tuple or actions != (0, 1)
            or any(type(quantity) is not int for quantity in actions)):
        raise ValueError("합성 환경과 행동 규격이 다릅니다.")


class DecisionRunner:
    """판단 함수에는 계좌 사본과 이전 메모리만 전달한다."""

    def __init__(self, execute):
        self.execute = execute

    def decide(self, obs, memory, rng=None):
        output = self.execute(obs, memory)
        if (type(output) is not PolicyOutput or type(output.scores) is not tuple
                or len(output.scores) != 2):
            raise ValueError("목표 수량별 두 점수와 다음 메모리가 필요합니다.")
        scores = [_number(v) for v in output.scores]
        updated = _integer("메모리", output.memory, 0, 2**53 - 1)
        # 평가 때는 탐색하지 않으며 동점이면 현재 수량을 유지한다.
        target = obs.held if scores[0] == scores[1] else int(scores[1] > scores[0])
        if rng is not None:
            # 처음 보는 상태에서 계속 현금 보유만 해서 보상이 사라지지 않게 한다.
            if scores[0] == scores[1]:
                target = 1
            elif rng.random() < 0.25:
                target = rng.randrange(2)
        _integer("목표 수량", target, 0, 1)
        action = (("WAIT", "BUY"), ("SELL", "HOLD"))[obs.held][target]
        return {"step": obs.step, "input": asdict(obs), "memory_before": memory,
                "memory_after": updated, "scores": scores, "action": action,
                "target": target}


class _Market:
    """한 후보에 대한 독립 가상 계좌. 마지막에는 청산 없이 종가로 평가한다."""

    def __init__(self, bars, cost_bps):
        self.bars = bars
        self.bps = _integer("편도 비용(bp)", cost_bps, 0, 500)
        self.obs = Observation(_SYMBOL, 0, *bars[0], _CAPITAL, 0)
        self.fills = []

    def Step(self, actions):
        if type(actions) is not tuple or len(actions) != 1:
            raise ValueError("합성 후보 하나의 목표 수량이 필요합니다.")
        target = _integer("목표 수량", actions[0], 0, 1)
        before = self.obs
        index = before.step + 1
        opening, close = self.bars[index]
        delta = target - before.held
        fee = (abs(delta) * opening * self.bps + 9999) // 10000
        cash = before.cash - delta * opening - fee
        if cash < 0:
            status = "rejected"
            cash, fee, delta = before.cash, 0, 0
        elif delta:
            status = "filled"
            self.fills.append({"step": index, "quantity": delta, "price": opening, "fee": fee})
        else:
            status = "unchanged"
        self.obs = Observation(_SYMBOL, index, opening, close, cash, before.held + delta)
        return Transition(before, self.obs, target, fee, status)

    def summary(self):
        value = self.obs.cash + self.obs.held * self.obs.close
        return {"return_pct": (value - _CAPITAL) * 100 / _CAPITAL,
                "equity": value, "cash": self.obs.cash, "held": self.obs.held,
                "trades": len(self.fills), "fees": sum(fill["fee"] for fill in self.fills),
                "fills": self.fills}


# Public v1 hooks. Example trainers share the exact execution and state conventions.
SyntheticMarket = _Market
state_offset = _offset


class TrainerBase:
    """기본 Q 학습기. 합성 구간의 끝은 에피소드 종료로 처리한다."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.q = list(algorithm.weights)
        self.done = 0
        self.total_reward = 0.0
        self.squared_error = 0.0

    def SaveState(self, ctx):
        # 에폭 경계에서만 호출한다. 다음 에폭의 계좌와 메모리는 초기 상태다.
        return {"schema": 1, "seed": ctx.seed, "epochs": ctx.epochs, "cost_bps": ctx.cost_bps,
                "done": self.done, "weights": self.q.copy(), "total_reward": self.total_reward,
                "squared_error": self.squared_error}

    def RestoreState(self, ctx):
        saved = ctx.resume
        expected = self.SaveState(ctx)
        if type(saved) is not dict or saved.keys() != expected.keys():
            raise ValueError("체크포인트 형식을 확인하세요.")
        for key in ("schema", "seed", "epochs", "cost_bps"):
            if type(saved[key]) is not int or saved[key] != expected[key]:
                raise ValueError("체크포인트의 버전이나 학습 조건이 다릅니다.")
        self.done = _integer("완료한 에폭", saved["done"], 1, ctx.epochs)
        self.total_reward = _number(saved["total_reward"])
        self.squared_error = _number(saved["squared_error"])
        if self.squared_error < 0:
            raise ValueError("누적 제곱 오차는 음수일 수 없습니다.")
        self.algorithm.weights = _validated_weights(saved["weights"])
        self.q = list(self.algorithm.weights)

    def Train(self, ctx):
        policy = self.algorithm
        runner = DecisionRunner(policy.Execute)
        initial = self.q.copy()
        if ctx.resume is not None:
            self.RestoreState(ctx)
        q = self.q
        for epoch in range(self.done, ctx.epochs):
            # 에폭별 독립 난수열. 시드와 완료한 에폭 수로 다음 난수열을 복원한다.
            rng = random.Random((epoch << 31) | ctx.seed)
            market = _Market(ctx.bars, ctx.cost_bps)
            memory = None
            for step in range(len(ctx.bars) - 1):
                obs = market.obs
                decision = runner.decide(obs, memory, rng)
                index = _offset(obs, memory) + decision["target"]
                memory = decision["memory_after"]
                transition = market.Step((decision["target"],))
                reward = _number(policy.Reward(transition))
                future = 0.0
                if step + 2 < len(ctx.bars):
                    start = _offset(transition.after, memory)
                    future = max(q[start:start + 2])
                error = reward + 0.90 * future - q[index]
                q[index] = _number(q[index] + 0.20 * error)
                policy.weights = tuple(q)
                self.total_reward += reward
                self.squared_error += error**2
            self.done = epoch + 1
            if ctx.checkpoint_callback is not None:
                ctx.checkpoint_callback(self.SaveState(ctx))
            ctx.progress(self.done, ctx.epochs)
        steps = ctx.epochs * (len(ctx.bars) - 1)
        return {"initial_weights": initial, "weights": q,
                "metrics": {"epochs": ctx.epochs, "steps": steps,
                            "mean_episode_reward": self.total_reward / ctx.epochs,
                            "mean_squared_td_error": self.squared_error / steps,
                            "changed_weights": sum(a != b for a, b in zip(initial, q))}}


def train(algorithm, seed: int, epochs: int, cost_bps: int, progress: Callable, *,
          resume: dict | None = None, checkpoint_callback: Callable | None = None) -> dict:
    _integer("시드", seed, 0, 2**31 - 1)
    _integer("학습 횟수", epochs, 1, 1000)
    _integer("편도 비용(bp)", cost_bps, 0, 500)
    _check_specs(algorithm)
    algorithm.weights = _INITIAL
    return algorithm.Learn(TrainContext(_TRAIN, epochs, seed, cost_bps, progress,
                                        resume, checkpoint_callback))


def _evaluate(algorithm, weights, cost_bps, stop_at):
    frozen = _validated_weights(weights)
    _check_specs(algorithm)
    algorithm.weights = frozen
    runner = DecisionRunner(algorithm.Execute)
    market = _Market(_TEST, cost_bps)
    decisions = []
    memory = None
    for step in range(len(_TEST) - 1):
        decision = runner.decide(market.obs, memory)
        if algorithm.weights is not frozen:
            raise ValueError("추론 중 가중치 변경은 허용되지 않습니다.")
        if step == stop_at:
            return decision  # 현재 판단의 체결 시가를 읽기 전에 끝낸다.
        decisions.append(decision)
        market.Step((decision["target"],))
        memory = decision["memory_after"]

    baseline = _Market(_TEST, cost_bps)
    for _ in decisions:
        baseline.Step((1,))
    policy, hold = market.summary(), baseline.summary()
    return {"decisions": decisions, "policy": policy, "baseline": hold,
            "excess_pct": round(policy["return_pct"] - hold["return_pct"], 10)}


def replay(algorithm, weights, cost_bps: int) -> dict:
    return _evaluate(algorithm, weights, cost_bps, None)


def infer(algorithm, weights, cost_bps: int, step: int) -> dict:
    _integer("판단 시점", step, 0, len(_TEST) - 2)
    return _evaluate(algorithm, weights, cost_bps, step)
