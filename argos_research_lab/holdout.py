"""Market-day holdout consumption. Never persist observations or performance here.

An opening commits before the evaluator can publish anything. A missing result,
including a worker crash, leaves all days consumed. The ledger is workspace-local:
unverified external history cannot qualify any result for promotion.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import uuid4

from .market_data import day, timestamp, timezone as market_timezone, venue
from .registry import Registry, RegistryError, _digest, _encode


def _days(market, days):
    venue(market, None, "regular", "1m")
    if not isinstance(days, (list, tuple, set)) or not days:
        raise ValueError("거래일 목록이 필요합니다.")
    return sorted({day(value).isoformat() for value in days})


def _market(spec):
    selection = spec.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("등록한 시장 선택을 확인하세요.")
    selected = selection.get("market")
    market = spec.get("market", selected)
    if market not in ("KR", "US", None) or selected not in (None, market):
        raise ValueError("등록한 시장을 확인하세요.")
    return market


def _check_exposure(runs, market, days, run_id):
    zone = market_timezone(venue(market, None, "regular", "1m")[1])

    def local(value):
        if isinstance(value, str) and len(value) == 10 and "-" in value:
            return day(value).isoformat()
        return datetime.fromtimestamp(timestamp(value), zone).date().isoformat()

    for run in runs:
        spec = run["spec"]
        # Pre-market-field imports with unknown venue conservatively apply to both.
        if _market(spec) not in (None, market):
            continue
        spans = spec.get("spans", {})
        if not isinstance(spans, dict):
            raise ValueError("등록한 관찰 구간이 잘못됐습니다.")
        # The test split was only reserved by registration. Its *use* is
        # recorded independently, even for exploratory walk-forward folds.
        for key in ("train", "validation", "exploration"):
            if key not in spans:
                continue
            span = spans[key]
            if not isinstance(span, dict):
                raise ValueError("등록한 관찰 구간이 잘못됐습니다.")
            start, end = local(span.get("start")), local(span.get("end"))
            if start > end or any(start <= d <= end for d in days):
                raise ValueError("이미 사용한 학습·검증·탐색 구간과 겹칩니다.")
            if run["id"] == run_id and days[0] <= end:
                raise ValueError("최종 평가는 해당 정책의 학습과 검증 이후여야 합니다.")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _result(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("결과 지문이 올바르지 않습니다.")
    return value


class _Journal:
    """Append-only receipts under the registry's existing BEGIN IMMEDIATE lock."""

    def __init__(self, ledger):
        self.db = ledger.db
        self.records = {}
        self.head = ""
        self.db.execute("CREATE TABLE IF NOT EXISTS lab_holdouts("
                        "seq INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL, digest TEXT NOT NULL)")
        last = self.db.execute("SELECT seq FROM sqlite_sequence WHERE name='lab_holdouts'").fetchone()
        count = 0
        for seq, body, checksum in self.db.execute("SELECT * FROM lab_holdouts ORDER BY seq"):
            if seq != count + 1 or type(body) is not str or checksum != _digest(self.head, body):
                raise RegistryError("최종 평가 이력이 손상됐습니다.")
            count, self.head = seq, checksum
            record = json.loads(body)
            if record["run_id"] not in ledger.runs:
                raise RegistryError("최종 평가 원본 실행을 찾을 수 없습니다.")
            self.records[record["id"]] = record
        if count != (last[0] if last else 0):
            raise RegistryError("최종 평가 이력이 누락됐습니다.")

    def append(self, record):
        body = _encode(record)
        self.db.execute("INSERT INTO lab_holdouts(body,digest) VALUES(?,?)",
                        (body, _digest(self.head, body)))
        return record

    def get(self, receipt_id, expected_state):
        record = self.records.get(receipt_id) if isinstance(receipt_id, str) else None
        if not record or record["state"] != expected_state:
            raise ValueError("최종 평가 기록의 ID 또는 상태를 확인하세요.")
        return record


class Holdouts:
    def __init__(self, workspace: Path):
        self.registry = Registry(workspace)

    def claim(self, market: str, days: list[str], run_id: str) -> dict:
        """Consume dates atomically before reading any evaluation results."""
        return self._record(market, days, run_id, "final")

    def observe(self, market: str, days: list[str], run_id: str, *, purpose="exploration") -> dict:
        """Mark non-final access. Already opened dates remain exploration-only."""
        if purpose not in ("train", "validation", "exploration", "walkforward"):
            raise ValueError("유효한 탐색 용도가 필요합니다.")
        return self._record(market, days, run_id, purpose)

    def _record(self, market, days, run_id, purpose):
        days = _days(market, days)
        with self.registry._transaction(write=True) as ledger:
            run = ledger.get(run_id)
            if _market(run["spec"]) not in (market, None):
                raise ValueError("등록한 실행과 시장이 다릅니다.")
            journal = _Journal(ledger)
            if purpose == "final":
                if run["status"] != "succeeded":
                    raise ValueError("학습을 완료한 실행을 선택하세요.")
                _check_exposure(ledger.runs.values(), market, days, run_id)
                chosen = set(days)
                for prior in journal.records.values():
                    if prior["market"] == market and not chosen.isdisjoint(prior["days"]):
                        raise ValueError("이미 열람한 시장 거래일은 다시 최종 평가할 수 없습니다.")
            state = "consumed" if purpose == "final" else "observed"
            return journal.append(dict(id=uuid4().hex, run_id=run_id, market=market, days=days,
                                       purpose=purpose, state=state, at=_now(), scope="exploration"))

    def seal_result(self, receipt: dict, result_digest: str) -> dict:
        """Attach the first result. This never releases an opened period."""
        if type(receipt) is not dict:
            raise ValueError("최종 평가 기록이 필요합니다.")
        with self.registry._transaction(write=True) as ledger:
            journal = _Journal(ledger)
            original = journal.get(receipt.get("id"), "consumed")
            if original != receipt:
                raise ValueError("소비 기록이 변경됐습니다.")
            return journal.append(dict(original, state="sealed", sealed_at=_now(),
                                       result_digest=_result(result_digest)))

    def reproduce(self, receipt_id: str, run_id: str, result_digest: str) -> dict:
        """Record identical fixed-policy replay separately from a new opening."""
        with self.registry._transaction(write=True) as ledger:
            journal = _Journal(ledger)
            original = journal.get(receipt_id, "sealed")
            if run_id != original["run_id"] or _result(result_digest) != original["result_digest"]:
                raise ValueError("재현한 실행 또는 결과가 봉인된 기록과 다릅니다.")
            return journal.append(dict(id=uuid4().hex, run_id=run_id, market=original["market"],
                                       days=original["days"], at=_now(), scope="exploration",
                                       purpose="replay", state="reproduced", source_id=receipt_id,
                                       result_digest=result_digest))

    def list(self) -> list[dict]:
        with self.registry._transaction(write=True) as ledger:
            return list(_Journal(ledger).records.values())
