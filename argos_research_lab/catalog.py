"""Dataset Manager. Dataset references are raw market versions, never learned observations."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from threading import RLock

from . import market_data as market
from .storage import canonical_rows
from .study import data_source


def _argos_csv(path):
    """ARGOS history uses bar starts in KST. Keep the closing print distinct."""
    rows, excluded = [], 0
    zone = market.timezone("Asia/Seoul")
    columns = ["symbol", "date", "time", "interval", *market.FIELDS]
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != columns:
                raise ValueError
            for r in reader:
                code, clock, period = r["symbol"], r["time"], r["interval"]
                if (None in r or not re.fullmatch("[0-9]{6}", code)
                        or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", clock)
                        or market.day(r["date"]).weekday() >= 5 or period not in ("1m", "5m", "1d")):
                    raise ValueError
                if period == "1d":
                    if clock != "00:00":
                        raise ValueError
                    clock = "15:30"
                elif not "09:00" <= clock <= "15:30" or (period == "5m" and int(clock[-2:]) % 5):
                    raise ValueError
                # 15:30 is an instantaneous auction print, not a following minute bar.
                mark = period != "1d" and clock == "15:30"
                ts = int(datetime.fromisoformat(r["date"] + "T" + clock).replace(tzinfo=zone).timestamp())
                if period != "1d" and not mark:
                    ts += market.INTERVALS[period]
                bar = market.canonical(dict(symbol=code, interval=period, ts=ts,
                                            **{key: r[key] for key in market.FIELDS}))
                if mark:
                    excluded += 1
                else:
                    rows.append(bar)
    except (csv.Error, OSError, TypeError, ValueError):
        raise ValueError("ARGOS 국내 시세 CSV의 열 순서, 날짜, 시각과 OHLCV를 확인하세요.") from None
    if not rows:
        raise ValueError("가져올 수 있는 국내 정규장 봉이 없습니다.")
    return canonical_rows(rows), excluded


def describe(rows):
    if not rows:
        raise ValueError("자료에 시세가 없습니다.")
    names = ("market", "exchange", "session", "interval")
    header = {key: rows[0][key] for key in names}
    _, name, _ = market.venue(*(header[k] for k in names))
    zone = market.timezone(name)
    counts = {}
    seen = set()
    for row in rows:
        if any(row[k] != header[k] for k in names):
            raise ValueError("시장·거래소·세션·봉 간격이 같은 자료만 한 버전으로 가져오세요.")
        symbol = row["symbol"]
        counts[symbol] = counts.get(symbol, 0) + 1
        seen.add(row["ts"])
    dates = {datetime.fromtimestamp(ts, zone).date().isoformat() for ts in seen}
    return dict(**header, symbols=sorted(counts), counts=counts, days=len(dates),
                start=min(dates), end=max(dates), count=len(rows), timezone=name)


class Catalog:
    def __init__(self, store):
        self.store = store
        self._temporary = {}
        self._lock = RLock()
        with store._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS lab_catalog("
                       "id TEXT PRIMARY KEY REFERENCES datasets(id) ON DELETE CASCADE, data TEXT NOT NULL)")

    def keep_temporary(self, rows, plan):
        return self.store.save(rows, mode="temporary")

    def _record(self, ref, meta):
        if ref.startswith("tmp-"):
            with self._lock:
                self._temporary[ref] = meta
        else:
            with self.store._transaction() as db:
                db.execute("INSERT OR REPLACE INTO lab_catalog VALUES(?,?)",
                           (ref, json.dumps(meta, ensure_ascii=False, allow_nan=False)))

    def on_saved(self, ref, plan, report):
        with self.store.open(ref) as rows:
            meta = describe(rows)
        # Keep no token, paths, keys, server payloads or request headers.
        meta.update(provider=plan["provider"], calendar=plan["calendar"],
                    requested=dict(start=plan["start"], end=plan["end"], symbols=plan["symbols"]),
                    missing=report["missing_rows"], currency=plan["currency"], scale=plan["price_scale"],
                    gaps=report["gaps"][:100], state=report["state"], provenance=plan["provenance"])
        self._record(ref, meta)

    def create(self, source):
        kind = source["type"]
        mode = source.get("mode", "temporary")
        excluded = 0
        if kind == "argos_csv":
            if set(source) - {"type", "mode", "path"}:
                raise ValueError("ARGOS CSV 파일명과 저장 방식을 확인하세요.")
            rows, excluded = _argos_csv(source["path"])
        elif kind in ("csv", "synthetic"):
            if kind == "synthetic":
                days = market.integer(source.get("days", 6), "days", 1, 10000)
                interval = source.get("interval", "1m")
                if days * len(source.get("symbols", ["AAA", "BBB"])) * {
                    "1m": 390, "5m": 78, "1h": 7, "1d": 1
                }.get(interval, 390) > 1_000_000:
                    raise ValueError("합성 자료는 한 번에 최대 100만 행까지 생성하세요.")
            with data_source(self.store, source) as (rows, _):
                pass
        else:
            raise ValueError("합성 시세 또는 CSV를 선택하세요.")
        summary = describe(rows)
        ref = self.store.save(rows, mode=mode)
        previous = self._metadata().get(ref, {})
        if "provenance" not in previous:
            self._record(ref, dict(summary, provider=kind, excluded=excluded,
                                   calendar=source.get("calendar", {})))
        return dict(id=ref, count=len(rows), excluded=excluded)

    def _metadata(self):
        with self.store._transaction() as db:
            records = {k: json.loads(v) for k, v in db.execute("SELECT id,data FROM lab_catalog")}
        with self._lock:
            return {**records, **self._temporary}

    def items(self, storage):
        meta = self._metadata()
        result = [{**meta.get(row["id"], {}), **row} for row in storage["items"]]
        result += [dict(data, id=key, mode="temporary") for key, data in meta.items() if key.startswith("tmp-")]
        return result

    def check(self, ref, projects, *, selection=None, project=None, inputs=None, features=None, overrides=None):
        from .compatibility import check
        with self.store.open(ref) as rows:
            meta = self._metadata().get(ref)
            if not meta:
                meta = dict(describe(rows), provider="saved", calendar={})
                self._record(ref, meta)
            query = {"calendar": meta.get("calendar", {}), **(selection or {})}
            # Explicitly account for a partial download, even if the entire first/last
            # session or a complete symbol is missing from the stored rows.
            for key, value in meta.get("requested", {}).items():
                query.setdefault(key, value)
            query.setdefault("decision", "5m" if meta["interval"] == "1m" else meta["interval"])
            results = check(rows, projects, selection=query, project=project, inputs=inputs,
                            features=features, overrides=overrides)
            return dict(id=ref, meta=meta, selection=query, algorithms=results)

    def discard(self, ref):
        with self._lock:
            self.store.discard(ref)
            self._temporary.pop(ref, None)
