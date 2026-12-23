"""Local market rows. Timestamps denote the exclusive end of each source bar."""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


FIELDS = ("open", "high", "low", "close", "volume")
INTERVALS = {"1m": 60, "5m": 300, "1h": 3600, "1d": 86400}
_MARKETS = {
    "KR": ("Asia/Seoul", ("KRX",), {"regular": ("09:00", "15:30")}),
    "US": ("America/New_York", ("NASDAQ", "NYSE", "AMEX"),
           {"pre": ("04:00", "09:30"), "regular": ("09:30", "16:00"),
            "post": ("16:00", "20:00")}),
}
_REQUIRED = {"symbol", "ts", *FIELDS}
_COLUMNS = _REQUIRED | {"market", "exchange", "session", "interval", "received",
                        "available", "seq", "candidate"}
_MAX = 2**53 - 1


class DatasetError(ValueError):
    pass


def integer(value, name, low=0, high=_MAX):
    if type(value) is not int or not low <= value <= high:
        raise DatasetError(f"{name}: expected an integer between {low} and {high}")
    return value


def _parse_int(value, name, low=0):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,16}", value):
        value = int(value)
    return integer(value, name, low)


def timestamp(value):
    if isinstance(value, str) and re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", value, re.ASCII):
        try:
            value = int(datetime.fromisoformat(value).timestamp())
        except (ValueError, OverflowError, OSError) as exc:
            raise DatasetError("invalid ISO timestamp") from exc
    return integer(_parse_int(value, "timestamp"), "UTC seconds", high=4102444799)


def day(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d", value, re.ASCII):
        raise DatasetError("expected a local YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise DatasetError("invalid calendar date") from exc


def hours(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not isinstance(h, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", h, re.ASCII)
                   for h in value) or value[0] >= value[1]):
        raise DatasetError("expected increasing local times in HH:MM")
    return list(value)


def symbol(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,31}", value):
        raise DatasetError("invalid instrument symbol")
    return value


def symbols_list(values):
    if not isinstance(values, (tuple, list)) or not values:
        raise DatasetError("expected a nonempty list of symbols")
    result = sorted(symbol(v) for v in values)
    if len(result) != len(set(result)):
        raise DatasetError("duplicate symbol")
    return result


def venue(market, exchange, session, interval):
    if not isinstance(market, str) or market not in _MARKETS:
        raise DatasetError("expected KR or US")
    zone, exchanges, sessions = _MARKETS[market]
    exchange = exchanges[0] if exchange is None else exchange
    if (exchange not in exchanges or not isinstance(session, str) or session not in sessions
            or not isinstance(interval, str) or interval not in INTERVALS):
        raise DatasetError("unsupported exchange, session or interval")
    return exchange, zone, list(sessions[session])


def timezone(name):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise DatasetError("IANA time zones unavailable. Install tzdata.") from exc


def calendar_map(calendar):
    if not isinstance(calendar, dict):
        raise DatasetError("calendar must map dates to hours or null")
    return {day(k).isoformat(): None if v is None else hours(v) for k, v in calendar.items()}


def local_bounds(date_, span, zone):
    result = []
    for clock in span:
        local = datetime.combine(date_, time.fromisoformat(clock), zone)
        if (local.utcoffset() != local.replace(fold=1).utcoffset()
                or datetime.fromtimestamp(local.timestamp(), zone) != local):
            raise DatasetError("ambiguous or nonexistent local time")
        result.append(int(local.timestamp()))
    return result


def sessions(start, end, calendar, default, zone):
    """Explicit overrides beat weekday defaults. No exchange holiday feed is assumed."""
    if start > end or (end - start).days > 36525:
        raise DatasetError("invalid date range")
    for offset in range((end - start).days + 1):
        current = start + timedelta(days=offset)
        span = calendar.get(current.isoformat(), default if current.weekday() < 5 else None)
        if span is not None:
            yield current, *local_bounds(current, span, zone)


def boundaries(opening, closing, interval):
    """Include the final partial bucket of a shortened session."""
    return [*range(opening + INTERVALS[interval], closing, INTERVALS[interval]), closing]


def canonical(row):
    if not isinstance(row, dict) or not _REQUIRED <= row.keys() <= _COLUMNS:
        raise DatasetError("missing or unexpected market columns")
    market = row.get("market", "KR")
    session, interval = row.get("session", "regular"), row.get("interval", "1m")
    exchange, _, _ = venue(market, row.get("exchange"), session, interval)
    ts = timestamp(row["ts"])
    received = timestamp(row.get("received", ts))
    available = timestamp(row.get("available", received))
    if ts % 60 or not ts <= received <= available:
        raise DatasetError("bar close must precede receipt and availability")
    fields = {k: _parse_int(row[k], k, 0 if k == "volume" else 1) for k in FIELDS}
    if not (fields["low"] <= min(fields["open"], fields["close"])
            <= max(fields["open"], fields["close"]) <= fields["high"]):
        raise DatasetError("invalid OHLC range")
    candidate = row.get("candidate", True)
    if isinstance(candidate, str):
        candidate = {"1": True, "0": False, "true": True, "false": False}.get(candidate.lower())
    if type(candidate) is not bool:
        raise DatasetError("candidate must be boolean")
    return dict(symbol=symbol(row["symbol"]), ts=ts, market=market, exchange=exchange,
                session=session, interval=interval, received=received, available=available,
                seq=_parse_int(row.get("seq", 0), "seq"), candidate=candidate, **fields)


def read_csv(path: Path) -> list[dict]:
    """Read UTF-8 CSV without integer conversion of ticker codes."""
    try:
        with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, strict=True)
            columns = reader.fieldnames or []
            if (len(columns) != len(set(columns)) or not _REQUIRED <= set(columns) <= _COLUMNS):
                raise DatasetError("invalid CSV columns")
            rows = []
            for row in reader:
                if None in row or None in row.values():
                    raise DatasetError("incomplete CSV row")
                rows.append(canonical(row))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DatasetError("cannot read market CSV") from exc
    if not rows:
        raise DatasetError("empty CSV")
    return rows


def synthetic(symbols=("AAA", "BBB"), days=6, *, market="KR", exchange=None,
              start="2025-03-04", interval="1m", session="regular", calendar=None) -> list[dict]:
    """Deterministic, independent paths. No trading calendar or real instruments implied."""
    names = symbols_list(symbols)
    integer(days, "days", 1, 10000)
    exchange, zone, default = venue(market, exchange, session, interval)
    calendar = calendar_map({} if calendar is None else calendar)
    first = day(start)
    seeds = {s: int(sha256(s.encode()).hexdigest()[:6], 16) for s in names}
    rows = []
    index = 0
    last = first + timedelta(days=2 * days + 2 * len(calendar) + 7)
    for n, (_, opening, closing) in enumerate(sessions(first, last, calendar, default, timezone(zone))):
        for ts in boundaries(opening, closing, interval):
            for name, seed in seeds.items():
                phase = (seed + index) % 40
                price = 9800 + seed % 900 + abs(20 - phase) * 9
                close = price + (-9 if phase < 20 else 9)
                rows.append(dict(symbol=name, ts=ts, market=market, exchange=exchange,
                                 session=session, interval=interval, received=ts, available=ts,
                                 seq=0, candidate=True, open=price, high=max(price, close) + 4,
                                 low=min(price, close) - 4, close=close, volume=100 + (seed + index) % 35))
            index += 1
        if n + 1 == days:
            return rows
    raise DatasetError("not enough scheduled sessions")
