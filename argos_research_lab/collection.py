"""One explicitly reviewed, quote-only Dataset Manager job per desktop.

Only the desktop controller opens a broker bridge. Previews are local and do
not import the host. Algorithm code never receives a bridge or a grant.
"""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import secrets
import sys
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

from . import feeds
from .projects import _check_path
from .storage import StorageError


_REQUIRED = {"provider", "symbols", "start", "end"}
_OPTIONAL = {"exchange", "interval", "calendar", "max_pages", "saved", "fee_bps", "tax_bps", "fx", "mode"}
_TTL = 300
_MESSAGES = {
    "complete": "요청한 정규장 시세를 모두 확인했습니다.",
    "partial": "일부 봉이 없습니다. 휴장일과 빠진 종목·거래일을 확인하세요.",
    "limit": "승인한 페이지 한도에 도달했습니다. 저장본을 지정하면 빠진 거래일을 다시 조회할 수 있습니다.",
    "cancelled": "수집을 중단했습니다. 완료된 종목·거래일만 반영했습니다.",
    "auth": "모의 API 인증에 실패했습니다. ARGOS에서 키와 사용 기간을 확인하세요.",
    "profile": "ARGOS 기본 프로필에 해당 증권사의 모의 시세 키를 등록하세요.",
    "busy": "다른 작업에서 모의 시세 연결을 사용하고 있습니다.",
    "guard": "모의 시세 연결 조건 또는 승인 범위를 확인하세요.",
    "unavailable": "이 환경에서 ARGOS 모의 시세 연결 모듈을 찾거나 실행할 수 없습니다.",
    "exchange": "종목과 거래소가 일치하지 않습니다.",
    "calendar": "공급자의 거래시간과 조회 계획이 다릅니다. 휴장·단축 거래일을 확인하세요.",
    "permission": "해당 모의 계정의 시세 조회 권한을 확인하세요.",
    "rate": "시세 호출 한도에 도달했습니다. 잠시 후 조회 범위를 다시 확인하세요.",
    "network": "시세 서버에 연결할 수 없습니다.",
    "timeout": "시세 서버의 응답 시간이 초과됐습니다.",
    "tls": "시세 서버의 보안 연결을 확인하세요.",
    "pagination": "시세 페이지의 연속성을 검증할 수 없습니다.",
    "symbol": "조회 종목 코드를 확인하세요.",
    "range": "공급자의 과거 시세 제공 기간을 확인하세요.",
    "timestamp": "시세 시각 또는 시간대가 유효하지 않습니다.",
    "response": "시세 응답 형식이나 중복 시세가 일치하지 않습니다.",
    "storage": "저장본의 상태와 저장소 한도·남은 공간을 확인하세요.",
    "failed": "시세를 수집하지 못했습니다. 모의 시세 연결과 조회 조건을 확인하세요.",
}
_TERMINAL = {"complete", "partial", "limit", "cancelled"}


def _bridge_factory():
    # Resolve only the installed host or the parent ARGOS checkout. Do not
    # import an arbitrary module from the working directory or a project.
    root = Path(__file__).resolve().parents[1]
    if root.name == "argos-lab" and (root.parent / ".gitmodules").is_file():
        root = root.parent
    target = root / "app/argos_lab_dataset_host.py"
    try:
        _check_path(target, directory=False)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from app import argos_lab_dataset_host as host
        if Path(host.__file__).resolve() != target:
            raise ImportError
        return host.open_bridge
    except (OSError, ImportError, ValueError, AttributeError) as exc:
        raise ImportError("unavailable") from exc


def _status(state="idle", **kwargs):
    return dict(state=state, done=0, pages=0, symbol=None, day=None, message="",
                report=None, dataset_id=None, **kwargs)


class Collection:
    def __init__(self, store, keep_temporary, on_saved=None, *, open_bridge=None):
        self._store = store
        self._remember = keep_temporary
        self._saved = on_saved
        self._open = open_bridge
        self._lock = Lock()
        self._closed = False
        self._review = self._worker = None
        self._stop = Event()
        self._job = _status(total=0, max_pages=0, mode=None, provider=None)

    def _ready(self):
        if self._closed or self._job["state"] in ("running", "cancelling"):
            raise ValueError("현재 수집이 끝난 뒤 다시 시도하세요.")

    def preview(self, request):
        """Return a copy. A newer review or cancellation invalidates the old grant."""
        with self._lock:
            self._ready()
            self._review = None
            if type(request) is not dict or not _REQUIRED <= request.keys() <= _REQUIRED | _OPTIONAL:
                raise ValueError("공급자·종목·기간과 조회 설정을 확인하세요.")
            query = deepcopy(request)
            mode = query.pop("mode", "temporary")
            if mode not in ("temporary", "cache", "persistent"):
                raise ValueError("저장 방식을 확인하세요.")
            plan = feeds.plan(**query, store=self._store)
            token = secrets.token_urlsafe(32)
            self._review = (token, plan, mode, monotonic() + _TTL)
            return dict(deepcopy(plan), token=token, mode=mode, expires_in=_TTL)

    def start(self, token, fingerprint, confirmed):
        with self._lock:
            self._ready()
            review, self._review = self._review, None
            if (not review or confirmed is not True or token != review[0]
                    or fingerprint != review[1]["fingerprint"] or monotonic() >= review[3]):
                raise ValueError("조회 계획을 다시 확인한 뒤 이 범위로 수집을 승인하세요.")
            _, plan, mode, _ = review
            self._stop = Event()
            self._job = _status("running", provider=plan["provider"], mode=mode,
                                max_pages=plan["max_pages"], fingerprint=fingerprint,
                                total=sum(c["incomplete_sessions"] for c in plan["coverage"].values()))
            self._worker = Thread(target=self._run, args=(plan, mode), name="Lab quote collection", daemon=False)
            try:
                self._worker.start()
            except RuntimeError:
                self._worker = None
                self._job.update(state="failed", message=_MESSAGES["failed"])
            return deepcopy(self._job)

    def status(self):
        with self._lock:
            return deepcopy(self._job)

    def cancel(self):
        with self._lock:
            self._review = None
            if self._job["state"] == "running":
                self._stop.set()
                self._job.update(state="cancelling", message="진행 중인 조회를 중단하고 있습니다.")
            return deepcopy(self._job)

    def close(self):
        with self._lock:
            self._closed = True
            worker = self._worker
        self.cancel()
        if worker:
            worker.join()

    def _collect(self, plan, mode):
        # feeds.collect reopens and verifies every requested saved version
        # before the first fetch. Full coverage never opens the host.
        with ExitStack() as stack:
            live = None

            def fetch(symbol, day, interval, exchange, opening, closing, limit):
                nonlocal live
                with self._lock:
                    self._job.update(symbol=symbol, day=day)
                if self._stop.is_set():
                    return dict(state="cancelled", pages=0)
                if live is None:
                    factory = self._open or _bridge_factory()
                    live = stack.enter_context(factory(plan, fingerprint=plan["fingerprint"], cancel=self._stop))
                    if (live.provider != plan["provider"] or
                            getattr(live, "fingerprint", None) not in (None, plan["fingerprint"])):
                        return dict(state="guard", pages=0)
                if self._stop.is_set():
                    return dict(state="cancelled", pages=0)
                batch = live.fetch(symbol, day, interval, exchange, opening, closing, limit)
                pages = feeds.integer(batch["pages"], "pages", 0, limit)
                with self._lock:
                    self._job["pages"] += pages
                    if self._stop.is_set():
                        return dict(state="cancelled", pages=pages)
                    if batch["state"] == "ok":
                        self._job["done"] += 1
                return batch

            bridge = SimpleNamespace(provider=plan["provider"], fingerprint=plan["fingerprint"], fetch=fetch)
            return feeds.collect(plan, bridge, store=self._store, mode=mode)

    def _run(self, plan, mode):
        code, report, ref = "failed", None, None
        try:
            result = self._collect(plan, mode)
            report = result["report"]
            code = report["state"]
            if not isinstance(code, str) or code not in _MESSAGES:
                code = report["state"] = "failed"
            if result["rows"]:
                ref = (self._remember(result["rows"], plan) if mode == "temporary"
                       else report["saved"]["id"])
                if self._saved:
                    self._saved(ref, plan, report)
        except ImportError:
            code = "unavailable"
        except StorageError:
            code = "storage"
        except Exception as exc:
            # No raw provider error, response, account, cursor, or traceback
            # is suitable for the local HTTP API, UI or experiment logs.
            reason = getattr(exc, "code", None)
            code = reason if type(reason) is str and reason in _MESSAGES and reason not in _TERMINAL else "failed"
        with self._lock:
            if self._stop.is_set() and code not in ("complete", "partial", "storage"):
                code = "cancelled"
            if report:
                self._job.update(done=report["completed"], pages=report["pages"])
            self._job.update(state=code if code in _TERMINAL else "failed", report=report, dataset_id=ref,
                             message=_MESSAGES[code])
