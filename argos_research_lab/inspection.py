"""LAB-10 project acceptance. Only reviewed code runs, in disposable workers.

The check uses synthetic data exclusively. The scratch profile keeps these
fixture attempts separate from registered research attempts and holdouts.
"""
from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import projects
from .artifacts import digest
from .inference import fixed
from .learning import RLAlgorithmBase, dataset_info
from .runtime import TaskManager
from .study import Studies


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(values):
    _require(all(type(v) in (int, float) and math.isfinite(v) for v in values),
             "입력 또는 출력에 유한하지 않은 숫자가 있습니다.")


def _reopen(manager):
    return TaskManager(manager.workspace, manager.projects, environments=manager.environments)


def _paused(manager, job):
    _require(job["status"] == "paused", "첫 에폭에서 중지하지 못했습니다.")
    state = manager.artifacts.load(job, "checkpoint")
    _require(type(state.get("done")) is int and state["done"] == 1,
             "체크포인트에 완료된 에폭이 없습니다.")


def _summary(job, replay, dimension, epochs):
    metrics = job["detail"]["metrics"]
    _require(metrics.get("epochs") == epochs and type(metrics.get("steps")) is int
             and metrics["steps"] > 0, "학습 전이 수를 확인하세요.")
    _require(type(metrics.get("changed_weights")) is int and metrics["changed_weights"] > 0,
             "학습 전후 가중치가 같습니다.")
    _require(bool(replay["decisions"]), "판단이 한 건도 없습니다.")
    return dict(epochs=epochs, steps=metrics["steps"], decisions=len(replay["decisions"]),
                input_dimension=dimension, changed_weights=metrics["changed_weights"],
                replay_digest=digest(replay))


def _check_basic(manager, info):
    def register():
        return manager.register(info["id"], seed=42, epochs=2, cost_bps=10, budget=2)

    job = register()
    job = manager.run(job["id"], job["revision"], pause_after=1)
    _paused(manager, job)
    manager = _reopen(manager)
    job = manager.run(job["id"], job["revision"], resume=True)
    _require(job["status"] == "succeeded", "재개 후 학습에 실패했습니다.")
    saved = manager.artifacts.load(job, "policy")
    _finite(saved["weights"])
    _require(job["detail"]["initial"] != digest(saved["weights"]), "가중치가 바뀌지 않았습니다.")
    replay = manager.evaluate(job["id"])
    decisions = replay["decisions"]
    inputs = RLAlgorithmBase().GetInputSpec()
    _require(len(decisions) == dataset_info()["test"]["steps"], "재생 시점이 누락됐습니다.")
    for step, decision in enumerate(decisions):
        row = decision["input"]
        _require(set(row) == set(inputs) and row["symbol"] == dataset_info()["symbol"]
                 and row["step"] == step == decision["step"], "합성 입력 형태를 확인하세요.")
        _finite(v for k, v in row.items() if k != "symbol")
        _finite(decision["scores"])
        target = decision["target"]
        _require(len(decision["scores"]) == 2 and type(target) is int and target in (0, 1)
                 and type(row["held"]) is int and row["held"] in (0, 1),
                 "목표 수량이나 정책 점수가 규격을 벗어났습니다.")
        _require(decision["action"] == (("WAIT", "BUY"), ("SELL", "HOLD"))[row["held"]][target],
                 "목표 수량과 매매 행동이 다릅니다.")
    middle = len(decisions) // 2
    _require(manager.evaluate(job["id"], step=middle) == decisions[middle],
             "복원 후 단건 추론과 기간 재생이 다릅니다.")
    # A second run distinguishes a restartable trainer from a model that
    # silently starts over after loading the first epoch.
    direct = register()
    direct = manager.run(direct["id"], direct["revision"])
    _require(direct["detail"]["learned"] == job["detail"]["learned"]
             and direct["detail"]["replay"] == digest(replay)
             and direct["detail"]["metrics"] == job["detail"]["metrics"],
             "중단 없이 학습한 결과와 재개한 결과가 다릅니다.")
    return _summary(job, replay, len(inputs), 2)


def _fixture(info, recipe):
    _require(info.get("engine") == "torch", "선언한 학습 엔진은 검사를 지원하지 않습니다.")
    result = deepcopy(recipe) if recipe is not None else {}
    _require(type(result) is dict and result.get("project", info["id"]) == info["id"],
             "검사할 프로젝트와 레시피가 다릅니다.")
    result["project"] = info["id"]
    source = result.setdefault("source", {"days": 6, "interval": "1m"})
    _require(type(source) is dict and source.get("type", "synthetic") == "synthetic"
             and "features" not in result, "프로젝트 검사는 외부 파일 없이 합성 시세로만 실행합니다.")
    source["mode"] = "temporary"
    cfg = result.setdefault("training", {})
    _require(type(cfg) is dict and cfg.get("device", "cpu") == "cpu",
             "단기 검사에는 CPU 설정을 사용하세요.")
    minimum = info["options"].get("min_epochs", 1)
    _require(type(minimum) is int and 1 <= minimum <= 10, "단기 학습에 맞는 최소 에폭을 지정하세요.")
    cfg["epochs"] = max(2, minimum)
    cfg.setdefault("width", 16)
    cfg.setdefault("update_epochs", 1)
    return result


def _check_tensor(manager, info, recipe):
    settings = _fixture(info, recipe)
    studies = Studies(manager)
    with studies.prepare(settings) as (data, spec, _):
        dimension = data["summary"]["dimension"]
        _require(type(dimension) is int and dimension > 0, "입력 차원이 올바르지 않습니다.")
        for split in ("train", "validation"):
            for frame in data[split]:
                for row in frame["inputs"].values():
                    _require(type(row) is list and len(row) == dimension, "시세 입력 형태가 다릅니다.")
                    _finite(row)
        expected = digest(spec)
    job = studies.execute(settings, expected=expected, pause_after=1)
    _paused(manager, job)
    manager = _reopen(manager)
    studies = Studies(manager)
    job = studies.execute(settings, expected=expected, resume=(job["id"], job["revision"]))
    _require(job["status"] == "succeeded", "체크포인트 재개에 실패했습니다.")
    policy = manager.artifacts.load(job, "policy")["policy"]
    _require(policy.get("kind") == "policy" and "optimizer" not in policy
             and policy["spec"]["market_dim"] == dimension, "고정 정책 형식을 확인하세요.")
    replay = studies.replay(job["id"], settings)[info["id"]]
    decisions = replay["decisions"]
    lot = job["spec"]["account"]["lot"]
    for decision in decisions:
        _require(all(type(q) is int and q in (0, lot) for q in decision["actions"].values()),
                 "가상계좌의 목표 수량이 규격을 벗어났습니다.")
    middle = len(decisions) // 2
    step = fixed(studies, job["id"], settings, mode="step", step=middle)["decision"]
    _require(all(step[key] == decisions[middle][key] for key in ("ts", "actions", "account")),
             "고정 정책의 단건 추론이 기간 재생과 다릅니다.")
    for raw in step["last"].values():
        _require(type(raw["raw"]) is int and raw["raw"] in (0, 1)
                 and len(raw["log_probs"]) == 2, "정책 출력 범위를 확인하세요.")
        _finite(raw["log_probs"])
    return _summary(job, replay, dimension, settings["training"]["epochs"])


def check(manager, project, recipe=None):
    """Verify a trusted project using a separate registry and temporary artifacts."""
    info = projects.require_trusted(manager.workspace, manager.projects, project)
    if info["schema"] == 1:
        _require(recipe is None, "기본 프로젝트는 레시피 없이 검사하세요.")
    with TemporaryDirectory(prefix="argos-lab-check-") as folder:
        scratch = TaskManager(Path(folder), manager.projects, environments=manager.environments)
        approved = projects.trust(scratch.workspace, manager.projects, project, info["digest"])
        _require(approved == info, "승인된 프로젝트가 변경됐습니다.")
        report = (_check_basic(scratch, info) if info["schema"] == 1
                  else _check_tensor(scratch, info, recipe))
        _require(projects.require_trusted(manager.workspace, manager.projects, project) == info,
                 "검사 도중 승인된 프로젝트가 변경됐습니다.")
    checks = ("manifest", "trust", "input_shape", "finite", "actions", "training",
              "checkpoint", "restore", "replay")
    return dict(ok=True, project=project, schema=info["schema"], digest=info["digest"],
                checks=dict.fromkeys(checks, True), temporary=True, **report)
