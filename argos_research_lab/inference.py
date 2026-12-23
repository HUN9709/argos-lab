"""Fixed prediction, one-bar diagnostics and independently audited evaluation."""
from copy import deepcopy

from . import portfolio
from .artifacts import digest
from .learning import DecisionRunner, RLAlgorithmBase, _validated_weights


class SharedQ:
    def __init__(self, weights, config):
        model = RLAlgorithmBase()
        model.weights = _validated_weights(weights)
        self.runner = DecisionRunner(model.Execute)
        self.lot = config["lot"]
        self.memory = {}
        self.last = {}

    def __call__(self, frame, account):
        if frame.get("reset"):
            self.memory.clear()
        actions, self.last = {}, {}
        candidates = set(frame["candidates"])
        for symbol in sorted((candidates | set(account["positions"]) | set(account["pending"]))
                             .intersection(frame["bars"])):
            obs = portfolio._observation(frame, symbol, account, 0)
            previous = self.memory.get(symbol)
            self.memory[symbol] = obs.close
            if symbol in account["pending"] or frame.get("warmup"):
                continue
            if symbol not in candidates and not obs.held:
                continue
            decision = self.runner.decide(obs, previous)
            self.last[symbol] = decision
            if decision["target"] != obs.held:
                actions[symbol] = self.lot * decision["target"]
        return actions

    def save(self):
        return self.memory.copy()

    def restore(self, state):
        if type(state) is not dict or not all(isinstance(k, str) and type(v) is int and v > 0
                                              for k, v in state.items()):
            raise ValueError("공유 Q 메모리 오류")
        self.memory = state.copy()


def step_through(frames, actor, account, state=None):
    """No bar beyond the requested decision is supplied to this function."""
    if state is None:
        book = portfolio.Portfolio(account)
    else:
        book = portfolio.Portfolio.restore(state["account"])
        if book.config != account or book.account()["ts"] >= frames[0]["ts"]:
            raise ValueError("재개 시각이나 계좌 조건 오류")
        actor.restore(state["memory"])
    for frame in frames:
        if frame.get("warmup"):
            current = book.account()
            current.update(ts=frame["ts"], day=frame["day"])
            actor(frame, current)
            continue
        current = book.advance(frame)
        actions = actor(deepcopy(frame), deepcopy(current))
        after = book.submit(actions)
    if not frames or frames[-1].get("warmup"):
        raise ValueError("결정 시점을 선택하세요.")
    return dict(ts=frame["ts"], actions=actions, account=current, reserved=after,
                inputs=frame["inputs"], missing=frame["missing"], raw=frame["raw"],
                last=actor.last, state=dict(account=book.save(), memory=actor.save()))


def actor_result(manager, spec, frames, model, mode="replay", state=None):
    if spec["project"].get("engine") == "torch":
        from .training import worker
        return worker(manager, spec, frames, mode, policy=model, state=state)
    if mode == "step":
        return step_through(frames, SharedQ(model, spec["account"]), spec["account"], state)
    if mode == "timing":
        from .evaluation import timing
        return timing(frames, lambda: SharedQ(model, spec["account"]), spec["account"])
    return portfolio.simulate(frames, "shared_q", spec["account"], weights=model)


def validation(manager, spec, frames, payload):
    result = portfolio.compare(frames, spec["account"], weights=payload["weights"])
    if "policy" in payload:
        result[spec["project"]["id"]] = actor_result(manager, spec, frames, payload["policy"])
    return result


def fixed(studies, rid, recipe, *, mode="score", step=None, snapshot=None,
          receipt=None, new_period=False, sizes=None, regimes=None):
    """Consumption precedes evaluation. An exception after claim never releases the period."""
    from .evaluation import evaluate
    from .holdout import Holdouts
    manager = studies.manager
    with manager._lease():
        job = studies.registry.get(rid)
        if job["status"] != "succeeded" or job["spec"]["recipe"] != "portfolio.v1":
            raise ValueError("완료된 다종목 실험이 필요합니다.")
        payload = manager.artifacts.load(job, "policy")
        model = payload.get("policy", payload["weights"])
        with studies.prepare(recipe, frozen=payload["preprocessing"], replay=not new_period) as (data, spec, _):
            original = job["spec"]
            ignore = {"spans", "selection", "data", "features"} if new_period else set()
            if any(spec[k] != original[k] for k in original if k not in ignore):
                raise ValueError("학습 당시의 입력, 환경, 계좌, 정책 버전을 확인하세요.")
            final = mode in ("final", "reproduce")
            if mode not in ("score", "timing", "step", "final", "reproduce", "walk"):
                raise ValueError("지원하지 않는 평가입니다.")
            frames = data["test" if new_period or final or mode == "walk" else "validation"]
            market = spec["market"]
            days = sorted({f["day"] for f in frames})
            book = Holdouts(manager.workspace)
            if mode == "final":
                claim = book.claim(market, days, rid)
            elif mode == "reproduce":
                previous = next((r for r in book.list() if r["id"] == receipt), None)
                if not previous or previous["state"] != "sealed" or previous["run_id"] != rid or previous["days"] != days:
                    raise ValueError("재현하려는 최종 기록이 일치하지 않습니다.")
            elif new_period or mode == "walk":
                book.observe(market, days, rid)
            if mode == "step":
                indices = [i for i, f in enumerate(frames) if not f["warmup"]]
                if type(step) is not int or not 0 <= step < len(indices) - 1:
                    raise ValueError("판단 번호가 범위를 벗어났습니다.")
                start = 0
                if snapshot is not None:
                    state = dict(snapshot)
                    checksum = state.pop("sha256")
                    if (digest(state) != checksum or state["step"] != step-1 or state["id"] != rid
                            or state["data"] != spec["data"] or state["timestamp"] != frames[indices[step-1]]["ts"]):
                        raise ValueError("메모리 복원 지문 또는 직전 시점 불일치")
                    start = indices[step-1] + 1
                    snapshot = state["state"]
                decision = actor_result(manager, spec, frames[start:indices[step]+1], model, "step", snapshot)
                state = dict(id=rid, data=spec["data"], step=step, timestamp=decision["ts"], state=decision.pop("state"))
                return dict(step=step, decision=decision, snapshot={**state, "sha256": digest(state)})
            if mode == "timing":
                return actor_result(manager, spec, frames, model, "timing")
            policy = actor_result(manager, spec, frames, model)
            hold = portfolio.simulate(frames, "hold", spec["account"])
            report = evaluate(frames, policy, hold, spec["account"], sizes=sizes, regimes=regimes)
            result = dict(id=rid, data=spec["data"], features=digest(spec["features"]), selection=digest(spec["selection"]),
                          scope="exploration", promoted=False, metrics=report,
                          policy=policy, hold=hold, refits=0, training_steps=0)
            if mode == "final":
                result["receipt"] = book.seal_result(claim, digest(result))
            elif mode == "reproduce":
                result["receipt"] = book.reproduce(receipt, rid, digest(result))
            return result
