"""LAB-07 read-only quote planning. No provider credentials or network imports.

Example (in a host with the optional ARGOS quote bridge):

    p = plan("kiwoom_kr", ["005930"], "2025-03-04", "2025-03-04")
    result = collect(p, fixture(p["provider"], pages))
    report = result["report"]  # only this summary is suitable for CLI output

Each (symbol, session) is a commit boundary. After an interrupted chain, request
fresh permission for another bounded call and pass resume=result["resume"].
Opaque provider cursors never leave the host. Temporary resumes live in memory.
"""

from contextlib import ExitStack
from datetime import datetime
from decimal import Decimal
import re

from .artifacts import digest
from .market_data import (FIELDS, INTERVALS, boundaries, calendar_map, canonical, day,
                          integer, sessions, symbols_list, timezone, venue)
from .storage import canonical_rows


_ROUTES = {
    "kiwoom_kr": ("KR", "KRX", "KRW", 1),
    "kiwoom_us": ("US", "kiwoom-us", "USD", 10000),
    "alpaca": ("US", "iex", "USD", 10000),
}


def _schedule(p):
    _, name, hours = venue(p["market"], p["exchange"], "regular", p["interval"])
    for date, opening, closing in sessions(day(p["start"]), day(p["end"]), p["calendar"], hours, timezone(name)):
        if date.weekday() >= 5 or (closing - opening) % INTERVALS[p["interval"]]:
            raise ValueError("공급자가 지원하는 정규장 분봉 범위를 확인하세요.")
        yield date.isoformat(), opening, closing


def _bind(store, ref, provenance, *, save=False):
    # A caller cannot relabel an IEX, Kiwoom or ordinary CSV version as
    # something else merely by editing the provenance field in the query.
    with store._transaction() as db:
        db.execute("CREATE TABLE IF NOT EXISTS quote_origins("
                   "id TEXT REFERENCES datasets(id) ON DELETE CASCADE, provenance TEXT,"
                   "PRIMARY KEY(id,provenance))")
        if save:
            db.execute("INSERT OR IGNORE INTO quote_origins VALUES (?,?)", (ref, provenance))
        elif not db.execute("SELECT 1 FROM quote_origins WHERE id=? AND provenance=?",
                            (ref, provenance)).fetchone():
            raise ValueError("등록한 저장본의 공급자 지문과 일치하지 않습니다.")


def _rows(archive, stack, store, provenance):
    if archive == []:
        return []
    if (store is None or not isinstance(archive, list)
            or any(type(item) is not dict or set(item) != {"id", "provenance"}
                   or item["provenance"] != provenance for item in archive)):
        raise ValueError("보관본의 피드·통화·거래소·가격 기준을 확인하세요.")
    rows = []
    for item in archive:
        rows.extend(stack.enter_context(store.open(item["id"])))
        _bind(store, item["id"], provenance)
    return rows


def _index(p, rows, schedule):
    selected = set(p["symbols"])
    spans = {d: (a, b) for d, a, b in schedule}
    zone = timezone(p["timezone"])
    data = {}
    for row in rows:
        if (row["market"], row["exchange"], row["session"], row["interval"]) != (
                p["market"], p["exchange"], "regular", p["interval"]):
            raise ValueError("보관본 시세 규격이 다릅니다.")
        ts, symbol = row["ts"], row["symbol"]
        d = datetime.fromtimestamp(ts, zone).date().isoformat()
        if symbol not in selected or d not in spans:
            continue
        start, end = spans[d]
        if start < ts <= end and (ts - start) % INTERVALS[p["interval"]] == 0:
            if data.setdefault((symbol, ts), row) != row:
                raise ValueError("같은 시점의 보관본 시세가 다릅니다.")
    return data


def _tasks(p, schedule, data):
    for d, start, end in schedule:
        slots = boundaries(start, end, p["interval"])
        for symbol in p["symbols"]:
            missing = len(slots) if not data else sum((symbol, ts) not in data for ts in slots)
            yield symbol, d, start, end, missing


def plan(provider, symbols, start, end, *, exchange=None, interval="1m", calendar=None,
         max_pages=100, fee_bps=None, tax_bps=None, fx=None, store=None, saved=None):
    """Estimate minimum provider calls. Holidays require an explicit calendar."""
    if not isinstance(provider, str) or provider not in _ROUTES:
        raise ValueError("지원하지 않는 시세 공급자입니다.")
    market, feed, currency, scale = _ROUTES[provider]
    if interval not in (("1m", "5m") if market == "KR" else ("1m",)):
        raise ValueError("국내는 1·5분, 미국은 1분 시세만 지원합니다.")
    exchange, zone, regular = venue(market, exchange, "regular", interval)
    symbols = symbols_list(symbols)
    pattern = "[0-9]{6}" if market == "KR" else r"[A-Z]{1,5}(?:[.-][A-Z])?"
    if any(not re.fullmatch(pattern, s) for s in symbols):
        raise ValueError("공급자와 종목 코드를 확인하세요.")
    integer(max_pages, "page budget", 1, 1000)
    for value in (fee_bps, tax_bps):
        if value is not None:
            integer(value, "cost in bps", 0, 10000)
    if fx is not None and (type(fx) not in (int, float) or not 0 < fx <= 10**9 or market != "US"):
        raise ValueError("미국 시세의 원/달러 기준 환율을 확인하세요.")
    calendar = calendar_map({} if calendar is None else calendar)
    if any(h and (h[0] < regular[0] or h[1] > regular[1]) for h in calendar.values()):
        raise ValueError("정규장 바깥의 공급자 시세는 요청할 수 없습니다.")
    provenance = dict(provider=provider, market=market, feed=feed, currency=currency,
                      price_scale=scale, exchange=exchange, interval=interval, adjustment="raw")
    source = digest(provenance)
    # The UI can pass stored IDs alone. _rows still requires a matching
    # origin registered by a completed save, not a caller-supplied label.
    if saved is not None:
        if not isinstance(saved, list):
            raise ValueError("저장본 목록을 확인하세요.")
        saved = [dict(id=item, provenance=source) if isinstance(item, str) else item for item in saved]
    p = dict(provenance, provenance=source, symbols=symbols, timezone=zone,
             start=start, end=end, calendar=calendar, max_pages=max_pages, fee_bps=fee_bps,
             tax_bps=tax_bps, fx=fx, saved=[] if saved is None else saved, scope="exploration",
             entitlement="unverified", history_available=None, feed_cost=None,
             availability="assumed_bar_close", universe="selected_only")
    schedule = list(_schedule(p))
    if not schedule or day(end) > datetime.now(timezone(zone)).date():
        raise ValueError("과거 정규장 거래일을 선택하세요.")
    with ExitStack() as stack:
        data = _index(p, _rows(p["saved"], stack, store, p["provenance"]), schedule)
    missing = pages = 0
    coverage = {s: dict(expected_rows=0, missing_rows=0, incomplete_sessions=0) for s in symbols}
    for symbol, _, opening, closing, count in _tasks(p, schedule, data):
        coverage[symbol]["expected_rows"] += (closing - opening) // INTERVALS[interval]
        coverage[symbol]["missing_rows"] += count
        missing += count
        if count:
            coverage[symbol]["incomplete_sessions"] += 1
            pages += 1 if market == "KR" else 2  # US calendar/exchange lookup + bars
    p.update(days=[d for d, _, _ in schedule], expected_rows=len(data) + missing,
             stored_rows=len(data), missing_rows=missing, estimated_bytes=missing * 256,
             estimated_pages=pages, exceeds_budget=pages > max_pages, coverage=coverage,
             calendar_source="weekday_defaults_with_overrides")
    return dict(p, fingerprint=digest(p))


def _convert(raw, p, symbol, start, end):
    if raw["symbol"] != symbol:
        raise ValueError("다른 종목의 시세입니다.")
    ts = raw["start_ts"] + INTERVALS[p["interval"]]
    if not start < ts <= end or (ts - start) % INTERVALS[p["interval"]]:
        raise ValueError("정규장 분봉 경계를 확인하세요.")
    fields = {}
    for name in FIELDS:
        value = Decimal(str(raw[name])) * (1 if name == "volume" else p["price_scale"])
        if not value.is_finite() or value != value.to_integral_value() or not 0 <= value < 2**53:
            raise ValueError("표시 정밀도로 변환할 수 없는 가격 또는 수량입니다.")
        fields[name] = int(value)
    return canonical(dict(symbol=symbol, ts=ts, market=p["market"], exchange=p["exchange"],
                          interval=p["interval"], **fields))


def collect(plan, bridge, *, store=None, mode="temporary", resume=None, max_requests=None):
    """Bounded, no automatic retries. The caller provides a quote-only host bridge."""
    p = plan
    if (type(p) is not dict or p.get("fingerprint") != digest({k: v for k, v in p.items() if k != "fingerprint"})
            or getattr(bridge, "fingerprint", None) not in (None, p["fingerprint"])
            or p["provider"] != bridge.provider or mode not in ("temporary", "cache", "persistent")
            or (mode != "temporary" and store is None)):
        raise ValueError("조회 계획, 수집기 또는 보관 방식을 확인하세요.")
    limit = p["max_pages"] if max_requests is None else integer(max_requests, "request cap", 1, p["max_pages"])
    schedule = list(_schedule(p))
    pages = duplicates = offset = previous_pages = 0
    if resume is not None:
        prior = dict(resume)
        if (prior.pop("checksum", None) != digest(prior) or prior["plan"] != p["fingerprint"]
                or prior["mode"] != mode):
            raise ValueError("이전 조회의 조건 또는 진행 기록이 다릅니다.")
        offset = integer(prior["offset"], "completed sessions")
        duplicates = integer(prior["duplicates"], "duplicate count")
        previous_pages = integer(prior["pages"], "page count")
    with ExitStack() as stack:
        initial = _rows(p["saved"], stack, store, p["provenance"])
        data = _index(p, initial, schedule)
        tasks = [t for t in _tasks(p, schedule, data) if t[-1]]
        if resume is not None:
            if offset >= len(tasks):
                raise ValueError("완료한 조회는 재개할 수 없습니다.")
            previous = prior["rows"] or _rows(prior["saved"], stack, store, p["provenance"])
            data = _index(p, initial + previous, schedule)
        state = "complete"
        while offset < len(tasks):
            if pages == limit:
                state = "limit"
                break
            symbol, d, start, end, _ = tasks[offset]
            batch = bridge.fetch(symbol, d, p["interval"], p["exchange"], start, end, limit - pages)
            pages += integer(batch["pages"], "pages", 0, limit - pages)
            if batch["state"] != "ok":
                state = batch["state"]
                break
            incoming = {}
            try:
                for raw in batch["rows"]:
                    row = _convert(raw, p, symbol, start, end)
                    key = (symbol, row["ts"])
                    if key in incoming or key in data:
                        if incoming.get(key, data.get(key)) != row:
                            raise ValueError("상충하는 시세입니다.")
                        duplicates += 1
                    incoming[key] = row
            except (ArithmeticError, ValueError, TypeError, KeyError):
                state = "response"
                break
            duplicates += batch["duplicates"]
            data.update(incoming)
            offset += 1
        rows = canonical_rows(list(data.values())) if data else []
        saved = None
        if mode != "temporary" and rows:
            saved = dict(id=store.save(rows, mode=mode), provenance=p["provenance"])
            _bind(store, saved["id"], p["provenance"], save=True)
    gaps = [dict(symbol=s, day=d, missing=n) for s, d, _, _, n in _tasks(p, schedule, data) if n]
    cursor = None
    if state != "complete":
        cursor = dict(plan=p["fingerprint"], mode=mode, offset=offset, duplicates=duplicates,
                      pages=pages + previous_pages, saved=[saved] if saved else [], rows=[] if saved else rows)
        cursor["checksum"] = digest(cursor)
    report = dict(state="partial" if state == "complete" and gaps else state, pages=pages,
                  duplicates=duplicates, count=len(rows), sha256=digest(rows), gaps=gaps, total_pages=pages + previous_pages,
                  missing_rows=p["expected_rows"] - len(rows), saved=saved, completed=offset,
                  scope="exploration", provider=p["provider"], provenance=p["provenance"],
                  fingerprint=p["fingerprint"], currency=p["currency"], price_scale=p["price_scale"])
    return dict(rows=rows, report=report, resume=cursor)
