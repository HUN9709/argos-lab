"""Exploratory walk-forward splits and non-overlapping out-of-sample returns."""

from copy import deepcopy
from math import isclose, isfinite

from .dataset import _select
from .market_data import day, integer, sessions


def windows(rows: list[dict], selection: dict | None, train_days: int, validation_days: int,
            test_days: int, *, mode="rolling", step_days=None) -> list[dict]:
    """Produce complete chronological splits accepted by dataset.build.

    Use the same venue, calendar and time zone as the observation engine. A
    scheduled session missing its quotes remains a gap, never a free holiday.
    Each call to build fits a fresh training-only preprocessing artifact.
    """
    if mode not in ("rolling", "expanding"):
        raise ValueError("순차 검증 방식은 rolling 또는 expanding입니다.")
    step = test_days if step_days is None else step_days
    for n in (train_days, validation_days, test_days, step):
        integer(n, "window sessions", 1, 36525)
    query = {} if selection is None else selection
    if type(query) is not dict or "train_end" in query or "validation_end" in query:
        raise ValueError("고정 분할 시점과 순차 검증을 동시에 지정할 수 없습니다.")
    cfg, _, zone, default = _select(rows, query)
    days = [date.isoformat() for date, _, _ in sessions(
        day(cfg["start"]), day(cfg["end"]), cfg["calendar"], default, zone)]
    first = train_days + validation_days
    result = []
    for test in range(first, len(days) - test_days + 1, step):
        start = test - first if mode == "rolling" else 0
        # Keep unspecified options unset. In particular the account's intraday
        # policy is injected by Studies.prepare, not by the calendar defaults.
        result.append(dict(deepcopy(query), start=days[start], train_end=days[test - validation_days - 1],
                           validation_end=days[test - 1], end=days[test + test_days - 1]))
    if not result:
        raise ValueError("완전한 학습·검증·평가 창을 만들 거래일이 부족합니다.")
    return result


def aggregate(folds: list[dict], *, annual_days=252, risk_free_pct=0.0) -> dict:
    """Compound daily returns once per market day, using the earliest origin.

    Fold metrics are never averaged. Later overlapping predictions do not
    overwrite earlier ones, even when they have better realized performance.
    """
    from .evaluation import daily_stats

    if not isinstance(folds, list) or not folds:
        raise ValueError("순차 검증 결과가 필요합니다.")
    by_day = {}
    duplicate_days = 0
    previous_start = ""
    for fold in folds:
        entries = fold.get("daily") if isinstance(fold, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError("각 창의 일별 성과가 필요합니다.")
        previous = ""
        for row in entries:
            if not isinstance(row, dict):
                raise ValueError("일별 성과가 잘못됐습니다.")
            key = day(row.get("day")).isoformat()
            if key <= previous or (not previous and key <= previous_start):
                raise ValueError("창과 거래일은 시간순으로 정렬해야 합니다.")
            if not previous:
                previous_start = key
            previous = key
            values = [row.get(k) for k in ("return_pct", "baseline_pct", "excess_pct")]
            if (any(type(v) not in (int, float) or not isfinite(v) for v in values)
                    or min(values[:2]) < -100
                    or not isclose(values[0] - values[1], values[2], abs_tol=1e-9)):
                raise ValueError("일별 수익률과 비교군 차이를 확인하세요.")
            if "fills" in row:
                integer(row["fills"], "fill count")
            if key in by_day:
                duplicate_days += 1
            else:
                by_day[key] = dict(day=key, return_pct=values[0], baseline_pct=values[1], excess_pct=values[2])
                if "fills" in row:
                    by_day[key]["fills"] = row["fills"]
    daily = [by_day[key] for key in sorted(by_day)]
    stats = daily_stats(daily, annual_days=annual_days, risk_free_pct=risk_free_pct)
    stats["trades"] = sum(d["fills"] for d in daily) if all("fills" in d for d in daily) else None
    return dict(stats, scope="exploration", folds=len(folds), duplicates=duplicate_days, daily=daily)
