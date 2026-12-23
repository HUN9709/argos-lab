"""Read-only dataset checks. Never load algorithm code or reserve training runs."""
from copy import deepcopy
import re

from . import dataset
from .artifacts import digest

TORCH_MARKET_DIM = 512
_PARTS = {"train": "학습", "validation": "검증", "test": "평가"}


def editable(project):
    return (project.get("engine") == "torch"
            and project.get("options", {}).get("editable_inputs") is True)


def dimension_limit(size):
    if not 1 <= size <= TORCH_MARKET_DIM:
        raise ValueError(f"시세와 외부 입력은 합계 {TORCH_MARKET_DIM}개까지 지원합니다. 현재 {size}개입니다.")


def effective_inputs(project, recipe):
    """Keep the approved manifest intact. The experiment pins its own observation layout."""
    default = project.get("inputs")
    supplied = recipe.get("inputs", default)
    if default is None:
        return supplied
    changed = supplied != default
    if changed and not editable(project):
        raise ValueError("이 프로젝트는 입력 규격이 고정되어 있습니다. 기본값을 사용하세요.")
    if not isinstance(supplied, dict):
        raise ValueError("시세 입력 규격을 확인하세요.")
    declared = dataset.input_spec(supplied)
    if project.get("engine") == "torch":
        dimension_limit(sum(g["dimension"] for g in declared["inputs"]))
        # PPO always appends a holding indicator after the encoder. Don't
        # silently train on an undisclosed feature or change the field order.
        if changed and declared["account"][-1:] != ["held"]:
            raise ValueError("보유 여부(held)는 PPO 계좌 입력의 마지막에 포함해야 합니다.")
    return supplied


def _reason(error):
    message = str(error)
    if message.startswith("missing required "):
        match = re.fullmatch(r"missing required (\w+) input for (\S+) at (\d+)", message)
        if match:
            interval, symbol, _ = match.groups()
            return f"{symbol}의 필수 {interval} 봉이 누락됐습니다. 시세 공백과 휴장일을 확인하세요."
    if message.startswith("insufficient "):
        part = _PARTS.get(message.split()[1], "")
        return f"예열과 구간 분리 후 {part} 자료가 부족합니다. 기간을 늘리세요."
    translations = {
        "cannot derive the requested interval": "원본 봉에서 판단 주기나 입력 봉을 만들 수 없습니다. 더 짧은 원본 주기를 선택하세요.",
        "select an available": "선택한 시장·거래소·세션·원본 주기가 자료와 다릅니다.",
        "expected a nonempty list of market rows": "시세 자료가 비어 있습니다.",
        "expected a nonempty list of symbols": "종목을 하나 이상 선택하세요.",
        "duplicate symbol": "중복된 종목이 있습니다.",
        "no data for": "선택한 종목에 시세가 없습니다.",
        "no scheduled bars": "선택한 종목이나 기간에 거래 시간과 맞는 봉이 없습니다.",
        "empty decision range": "필수 봉을 채운 뒤 판단할 자료가 없습니다. 기간을 늘리거나 봉 수를 줄이세요.",
        "dates must define": "학습·검증·평가 날짜가 순서대로 나뉘어야 합니다.",
        "intraday liquidation": "당일 청산에는 세션마다 판단 시점이 두 개 이상 필요합니다.",
        "intraday splitting": "당일 청산에는 최소 3거래일이 필요합니다.",
        "intraday period": "당일 청산 시점까지 시세가 있어야 합니다.",
        "invalid date range": "기간을 확인하세요.",
        "expected a list of input groups": "입력 그룹은 1~16개까지 지정할 수 있습니다.",
        "invalid account fields": "계좌 입력 항목과 중복 여부를 확인하세요.",
        "invalid market fields": "각 그룹의 시세 항목을 중복 없이 하나 이상 선택하세요.",
        "required inputs must": "필수 입력은 누락 시 중단하고 선택 입력은 0 또는 직전 값을 사용하세요.",
        "lookback:": "봉 수는 1~4096 사이의 정수여야 합니다.",
        "dimension:": "입력 차원이 봉 수와 시세 항목 수의 곱과 다릅니다.",
        "at least one required": "필수 입력 그룹을 하나 이상 지정하세요.",
    }
    for prefix, reason in translations.items():
        if message.startswith(prefix):
            return reason
    return message if re.search("[가-힣]", message) else "시세와 입력 항목, 기간 또는 외부 자료를 확인하세요."


def _summary(rows, selection, spec, features):
    if features:
        from .features import build
        data = build(rows, selection, spec, features=features)
    else:
        data = dataset.build(rows, selection, spec)
    summary = data["summary"]
    for name, label in _PARTS.items():
        if summary["counts"][name] - summary["selection"]["warmup"] < 2:
            raise ValueError(f"{label} 구간에 판단과 체결을 위한 두 시점이 필요합니다. 기간을 늘리세요.")
    # There is no decision on the final tick, or when liquidation is forced.
    if not any(f["candidates"] and not f["warmup"] and not f["liquidate"]
               and not (summary["selection"]["intraday"] and f["session_end"])
               for f in data["train"][:-1]):
        raise ValueError("학습 구간에 판단 가능한 종목이 없습니다. 후보 종목과 거래 시간을 확인하세요.")
    # Keep only counts and metadata. Never expose evaluation rows to the editor.
    return dict(dimension=summary["dimension"], spans=summary["counts"],
                decision=summary["selection"]["decision"], symbols=summary["selection"]["symbols"])


def check(rows, projects, *, selection=None, project=None, inputs=None, features=None, overrides=None):
    """Check catalog metadata against one version, optionally varying one project.

    Compatibility only describes model inputs. Code approval and hardware are
    checked independently at execution. Identical contracts reuse one build.
    """
    catalog = [{"id": "shared_q"}] + [p for p in projects if p.get("schema") == 2]
    if overrides is None:
        overrides = {project: inputs} if inputs is not None else {}
    if type(overrides) is not dict or not set(overrides) <= {p["id"] for p in catalog}:
        raise ValueError("입력 규격을 적용할 다종목 프로젝트를 선택하세요.")
    results, cache = [], {}
    for item in catalog:
        pid = item["id"]
        custom = pid in overrides
        inputs = overrides.get(pid)
        row = dict(id=pid, compatible=False, editable=editable(item), dimension=0,
                   spans={}, inputs=deepcopy(inputs if custom else item.get("inputs")))
        try:
            if item.get("schema") == 2 and item.get("engine") != "torch":
                raise ValueError("이 프로젝트의 학습 엔진은 아직 지원하지 않습니다.")
            if custom and pid == "shared_q":
                raise ValueError("공유 Q는 가격 방향과 보유 여부를 사용합니다.")
            spec = effective_inputs(item, {"inputs": inputs} if custom else {})
            key = digest(spec)
            if key not in cache:
                try:
                    cache[key] = _summary(rows, selection, spec, features)
                except ValueError as error:
                    cache[key] = _reason(error)
            if isinstance(cache[key], str):
                raise ValueError(cache[key])
            row.update(deepcopy(cache[key]))
            if item.get("engine") == "torch":
                dimension_limit(row["dimension"])
            row.update(compatible=True, reason="학습·검증·평가 입력 조건을 충족합니다.")
        except ValueError as error:
            row["reason"] = _reason(error)
        results.append(row)
    return results
