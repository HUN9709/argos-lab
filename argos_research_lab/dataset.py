"""LAB-03. Point-in-time market frames for local training and frozen replay."""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from datetime import datetime
import math

from .artifacts import digest
from .market_data import (
    DatasetError, FIELDS, INTERVALS, boundaries, calendar_map, canonical, day, hours,
    integer, local_bounds, read_csv, sessions, symbols_list, synthetic, timezone, venue,
)

__all__ = ["build", "preview", "training_copy", "policy_input", "input_spec",
           "read_csv", "synthetic", "DatasetError"]

_SPLITS = ("train", "validation", "test")
_SETTINGS = {"market", "exchange", "symbols", "session", "hours", "source", "decision",
             "start", "end", "calendar", "train_end", "validation_end", "horizon",
             "warmup", "cutoff_seq", "intraday"}
_ACCOUNT = {"cash", "held", "equity", "available_cash", "reserved_cash"}


def _keys(record, allowed):
    if type(record) is not dict or record.keys() - allowed:
        raise DatasetError("unsupported configuration fields")


def _interval(name, source):
    if (not isinstance(name, str) or name not in INTERVALS
            or INTERVALS[name] % INTERVALS[source]):
        raise DatasetError("cannot derive the requested interval from source bars")
    return name


def input_spec(spec, source="1m", decision="5m"):
    """Validate a project declaration. The feature order is declaration, oldest bar, field."""
    if not isinstance(source, str) or source not in INTERVALS:
        raise DatasetError("unsupported source interval")
    _interval(decision, source)
    if spec is None:
        spec = {"schema": 1, "inputs": [{"interval": decision, "fields": list(FIELDS)}]}
    _keys(spec, {"schema", "inputs", "account"})
    integer(spec.get("schema"), "input schema", 1, 1)
    groups = spec.get("inputs")
    if not isinstance(groups, list) or not 1 <= len(groups) <= 16:
        raise DatasetError("expected a list of input groups")
    account = spec.get("account", [])
    if (not isinstance(account, list) or any(not isinstance(k, str) or k not in _ACCOUNT for k in account)
            or len(account) != len(set(account))):
        raise DatasetError("invalid account fields")
    inputs = []
    for group in groups:
        _keys(group, {"interval", "fields", "required", "length", "dimension", "missing", "dtype"})
        interval = _interval(group.get("interval"), source)
        fields = group.get("fields")
        if (not isinstance(fields, list) or not fields or any(field not in FIELDS for field in fields)
                or len(fields) != len(set(fields))):
            raise DatasetError("invalid market fields")
        required = group.get("required", True)
        missing = group.get("missing", "error" if required else "zero")
        if type(required) is not bool or missing not in (("error",) if required else ("zero", "carry")):
            raise DatasetError("required inputs must stop on gaps. Optional inputs accept zero or carry")
        if group.get("dtype", "float64") != "float64":
            raise DatasetError("only float64 inputs are supported")
        length = integer(group.get("length", 1), "lookback", 1, 4096)
        dimension = length * len(fields)
        integer(group.get("dimension", dimension), "dimension", dimension, dimension)
        inputs.append(dict(interval=interval, fields=fields.copy(), required=required, missing=missing,
                           length=length, dimension=dimension, dtype="float64"))
    if not any(group["required"] for group in inputs):
        raise DatasetError("at least one required market input is needed")
    return {"schema": 1, "inputs": inputs, "account": account.copy()}


def _select(rows, query):
    _keys(query, _SETTINGS)
    if not isinstance(rows, list) or not rows:
        raise DatasetError("expected a nonempty list of market rows")
    rows = [canonical(row) for row in rows]
    cfg = {}
    for name, key in (("market", "market"), ("exchange", "exchange"),
                      ("session", "session"), ("source", "interval")):
        available = {r[key] for r in rows}
        value = query.get(name, next(iter(available)) if len(available) == 1 else None)
        if not isinstance(value, str) or value not in available:
            raise DatasetError(f"select an available {name}")
        cfg[name] = value
        rows = [r for r in rows if r[key] == value]
    source = cfg["source"]
    _, zone_name, default = venue(cfg["market"], cfg["exchange"], cfg["session"], source)
    zone = timezone(zone_name)
    cfg["decision"] = _interval(query.get("decision", "5m" if source == "1m" else source), source)
    cfg["symbols"] = symbols_list(query.get("symbols", sorted({r["symbol"] for r in rows})))
    symbols = set(cfg["symbols"])
    rows = [r for r in rows if r["symbol"] in symbols]
    if not rows:
        raise DatasetError("no data for the selected symbols")
    cfg["calendar"] = calendar_map(query.get("calendar", {}))
    if "hours" in query:
        cfg["hours"] = hours(query["hours"])
    cfg["intraday"] = query.get("intraday", False)
    if type(cfg["intraday"]) is not bool:
        raise DatasetError("intraday must be boolean")
    cfg["horizon"] = integer(query.get("horizon", 1), "outcome horizon", 0, 100000)
    cfg["warmup"] = integer(query.get("warmup", 0), "warmup", 0, 100000)
    cfg["cutoff_seq"] = integer(query.get("cutoff_seq", 0), "cutoff sequence")
    for key, extreme in (("start", min), ("end", max)):
        bound = datetime.fromtimestamp(extreme(r["ts"] for r in rows), zone).date()
        cfg[key] = day(query[key]).isoformat() if key in query else bound.isoformat()
    if "train_end" in query or "validation_end" in query:
        for key in ("train_end", "validation_end"):
            cfg[key] = day(query.get(key)).isoformat()
        if not cfg["start"] <= cfg["train_end"] < cfg["validation_end"] < cfg["end"]:
            raise DatasetError("dates must define three ordered disjoint periods")
    return cfg, rows, zone, default


def _schedule(cfg, zone, default, spec):
    """Anchor each interval at the session open, never at the first observed trade."""
    intervals = {cfg["decision"], *(g["interval"] for g in spec["inputs"])}
    buckets = {key: {} for key in intervals}
    slots, decisions = set(), []
    for date_, opening, closing in sessions(day(cfg["start"]), day(cfg["end"]),
                                            cfg["calendar"], default, zone):
        source = boundaries(opening, closing, cfg["source"])
        slots.update(source)
        for interval in intervals:
            offset = 0
            for ts in boundaries(opening, closing, interval):
                end = bisect_right(source, ts)
                buckets[interval][ts] = source[offset:end]
                offset = end
        active = boundaries(opening, closing, cfg["decision"])
        starts = dict(zip(active, [opening] + active[:-1]))
        if "hours" in cfg:
            left, right = local_bounds(date_, cfg["hours"], zone)
            active = [t for t in active if left <= starts[t] and t <= right]
        if cfg["intraday"] and len(active) < 2:
            raise DatasetError("intraday liquidation needs at least two scheduled bars")
        for i, ts in enumerate(active):
            decisions.append((ts, starts[ts], date_.isoformat(), i == 0, i == len(active) - 1,
                              cfg["intraday"] and i == len(active) - 2))
    return buckets, slots, decisions


def _index(rows, cfg, slots):
    """Deduplicate exact receipts and reject two different values at the same boundary."""
    events = {}
    seen = set()
    for row in rows:
        if row["ts"] not in slots:
            continue
        key = row["symbol"], row["ts"]
        receipt = row["received"], row["seq"]
        versions = events.setdefault(key, {})
        if receipt in versions and versions[receipt] != row:
            raise DatasetError("conflicting versions at the same receipt time and sequence")
        versions[receipt] = row
        seen.add(row["symbol"])
    if seen != set(cfg["symbols"]):
        raise DatasetError("no scheduled bars for one or more requested symbols")
    index, ordered = {}, []
    for key in sorted(events):
        versions = events[key]
        index[key] = [versions[t] for t in sorted(versions)]
        ordered.extend(index[key])
    return index, ordered


def _visible(versions, cutoff):
    for row in reversed(versions):
        if (row["received"], row["seq"]) <= cutoff:
            # A received correction invalidates its predecessor immediately.
            return row if (row["available"], row["seq"]) <= cutoff else None
    return None


def _bar(index, symbol, ends, cutoff):
    rows = []
    for end in ends:
        row = _visible(index.get((symbol, end), ()), cutoff)
        if row is None:
            return None
        rows.append(row)
    return dict(open=rows[0]["open"], close=rows[-1]["close"], high=max(r["high"] for r in rows),
                low=min(r["low"] for r in rows), volume=sum(r["volume"] for r in rows))


def _frames(cfg, spec, buckets, decisions, index, rows):
    ends = {interval: list(group) for interval, group in buckets.items()}
    first, last = min(r["ts"] for r in rows), max(r["ts"] for r in rows)
    frames = []
    for ts, open_ts, date_, new_day, session_end, liquidate in decisions:
        if ts < first or ts > last:
            continue
        cutoff = (ts, cfg["cutoff_seq"])
        offsets = {interval: bisect_right(stamps, ts) for interval, stamps in ends.items()}
        # Before the very first complete lookback there is no eligible example.
        if any(g["required"] and offsets[g["interval"]] < g["length"] for g in spec["inputs"]):
            continue
        bars, raw, missing, candidates = {}, {}, {}, []
        for symbol in cfg["symbols"]:
            cache = {}

            def bar_at(interval, position):
                if position < 0:
                    return None
                key = interval, position
                if key not in cache:
                    slot = ends[interval][position]
                    cache[key] = _bar(index, symbol, buckets[interval][slot], cutoff)
                return cache[key]

            current = bar_at(cfg["decision"], offsets[cfg["decision"]] - 1)
            if current is not None:
                bars[symbol] = current
                if _visible(index[symbol, ts], cutoff)["candidate"]:
                    candidates.append(symbol)
            values, mask = [], []
            for g in spec["inputs"]:
                interval = g["interval"]
                end = offsets[interval]
                for position in range(end - g["length"], end):
                    bar = bar_at(interval, position)
                    mask.extend([bar is None] * len(g["fields"]))
                    if bar is None and g["required"]:
                        raise DatasetError(f"missing required {interval} input for {symbol} at {ts}")
                    if bar is None and g["missing"] == "carry":
                        # Only a preceding bucket can fill a gap, never a later arrival.
                        for previous in range(position - 1, -1, -1):
                            bar = bar_at(interval, previous)
                            if bar is not None:
                                break
                    values.extend(float(bar[k]) if bar is not None else 0.0 for k in g["fields"])
            raw[symbol], missing[symbol] = values, mask
        frames.append(dict(ts=ts, open_ts=open_ts, day=date_, bars=bars, candidates=candidates, raw=raw,
                           missing=missing, inputs={}, reset=cfg["intraday"] and new_day,
                           session_end=session_end, liquidate=liquidate))
    if not frames:
        raise DatasetError("empty decision range after lookback")
    return frames


def _split(frames, cfg, inference):
    if inference:
        parts = [[], [], frames]
    elif "train_end" in cfg:
        parts = [[], [], []]
        for frame in frames:
            parts[(frame["day"] > cfg["train_end"]) + (frame["day"] > cfg["validation_end"])].append(frame)
    else:
        dates = list(dict.fromkeys(frame["day"] for frame in frames))
        if len(dates) >= 3:
            n = max(1, round(len(dates) / 5))
            if len(dates) == len(frames):
                n = max(n, min(len(dates) // 3, cfg["horizon"] + cfg["warmup"] + 2))
            first, second = dates[-2 * n], dates[-n]
            parts = [[], [], []]
            for frame in frames:
                parts[(frame["day"] >= first) + (frame["day"] >= second)].append(frame)
        else:
            if cfg["intraday"]:
                raise DatasetError("intraday splitting requires three separate sessions")
            n = max(1, len(frames) // 5)
            parts = [frames[:-2 * n], frames[-2 * n:-n], frames[-n:]]
    purged = {}
    for name, part in zip(_SPLITS, parts):
        # Intraday episodes and their outcome windows stop at the scheduled close.
        # Keep the closing fill itself. It can never reference the next session.
        if cfg["intraday"] and part and not part[-1]["session_end"]:
            raise DatasetError("intraday period ends before its scheduled settlement")
        count = cfg["horizon"] if name != "test" and not inference and not cfg["intraday"] else 0
        if count:
            del part[-count:]
        purged[name] = count
        if inference and name != "test":
            continue
        if not part or len(part) <= cfg["warmup"]:
            raise DatasetError(f"insufficient {name} observations after purge and warmup")
        part[0]["reset"] = True
        for i, frame in enumerate(part):
            frame["warmup"] = i < cfg["warmup"]
    return dict(zip(_SPLITS, parts)), purged


def _fit(train, dimension):
    """Expanding population moments. Never back-apply a later training observation."""
    count, mean, m2 = [0] * dimension, [0.0] * dimension, [0.0] * dimension
    for frame in train:
        for symbol in frame["candidates"]:
            for i, x in enumerate(frame["raw"][symbol]):
                if frame["missing"][symbol][i]:
                    continue
                count[i] += 1
                delta = x - mean[i]
                mean[i] += delta / count[i]
                m2[i] += delta * (x - mean[i])
        scale = [math.sqrt(m / n) if m > 0 and n else 1.0 for n, m in zip(count, m2)]
        _normalize(frame, mean, scale)
    return mean, scale


def _normalize(frame, mean, scale):
    for symbol, values in frame["raw"].items():
        result = [(v - mean[i]) / scale[i] if not (frame["missing"][symbol][i] and v == 0) else 0.0
                  for i, v in enumerate(values)]
        if not all(math.isfinite(v) for v in result):
            raise DatasetError("non-finite market input")
        frame["inputs"][symbol] = result


def _unfreeze(frozen):
    if not isinstance(frozen, dict) or set(frozen) != {"schema", "contract", "fit_end", "mean", "scale", "sha256"}:
        raise DatasetError("invalid preprocessing artifact")
    integer(frozen["schema"], "preprocessing schema", 1, 1)
    integer(frozen["fit_end"], "training cutoff")
    if (not isinstance(frozen["contract"], dict)
            or digest({k: v for k, v in frozen.items() if k != "sha256"}) != frozen["sha256"]):
        raise DatasetError("changed preprocessing artifact")
    for name in ("mean", "scale"):
        values = frozen[name]
        if not isinstance(values, list) or any(type(v) not in (int, float) or not math.isfinite(v)
                                               or name == "scale" and v <= 0 for v in values):
            raise DatasetError("invalid preprocessing values")
    return deepcopy(frozen)


def build(rows, selection=None, spec=None, *, frozen=None, replay=False):
    """Frozen inference uses a new period. Replay restores original split boundaries only."""
    if type(replay) is not bool or (replay and frozen is None):
        raise DatasetError("replay requires a frozen preprocessing artifact")
    query = {} if selection is None else selection
    _keys(query, _SETTINGS)
    if frozen is not None:
        frozen = _unfreeze(frozen)
        if not replay and ("train_end" in query or "validation_end" in query):
            raise DatasetError("a frozen replay cannot define another training period")
        contract = frozen["contract"]
        query = {**{k: v for k, v in contract.items() if k in _SETTINGS}, **query}
        if spec is None:
            spec = contract.get("spec")
    cfg, selected, zone, default = _select(rows, query)
    spec = input_spec(spec, cfg["source"], cfg["decision"])
    dimension = sum(g["dimension"] for g in spec["inputs"])
    contract = {k: v for k, v in cfg.items()
                if k not in {"start", "end", "calendar", "train_end", "validation_end"}}
    contract.update(spec=spec, timezone=zone.key)
    if frozen is not None and (contract != frozen["contract"]
                               or any(len(frozen[key]) != dimension for key in ("mean", "scale"))):
        raise DatasetError("incompatible frozen input contract")
    buckets, slots, decisions = _schedule(cfg, zone, default, spec)
    index, ordered = _index(selected, cfg, slots)
    # Do not silently shrink an explicitly requested period to a partial
    # download. Decisions already respect holidays and any selected hours.
    if decisions:
        for key, boundary in (("start", decisions[0]), ("end", decisions[-1])):
            if key in query:
                for symbol in cfg["symbols"]:
                    if (symbol, boundary[0]) not in index:
                        raise DatasetError(f"{symbol}의 {boundary[2]} 시세가 요청 구간을 채우지 못합니다.")
    frames = _frames(cfg, spec, buckets, decisions, index, ordered)
    parts, purged = _split(frames, cfg, frozen is not None and not replay)
    if frozen is None:
        mean, scale = _fit(parts["train"], dimension)
        frozen = dict(schema=1, contract=deepcopy(contract), mean=mean, scale=scale,
                      fit_end=parts["train"][-1]["ts"])
        frozen["sha256"] = digest(frozen)
    elif replay:
        if parts["train"][-1]["ts"] != frozen["fit_end"]:
            raise DatasetError("training cutoff differs from the original split")
        # Preserve spans for registry comparison without handing out reusable training rows.
        parts["train"] = [{"ts": f["ts"], "day": f["day"]} for f in parts["train"]]
    elif parts["test"][0]["ts"] <= frozen["fit_end"]:
        raise DatasetError("replay must start after the training cutoff")
    for name in ("validation", "test"):
        for frame in parts[name]:
            _normalize(frame, frozen["mean"], frozen["scale"])
    summary = dict(schema=1, selection=cfg, spec=spec, dimension=dimension, rows=len(ordered),
                   counts={name: len(part) for name, part in parts.items()}, purged=purged,
                   sha256=digest(dict(rows=ordered, selection=cfg, spec=spec, scaler=frozen["sha256"])))
    return {**parts, "preprocessing": frozen, "summary": summary}


def training_copy(dataset):
    if not dataset["train"] or "inputs" not in dataset["train"][0]:
        raise DatasetError("no training data in frozen replay")
    return deepcopy(dataset["train"])


def preview(dataset, split="train", limit=3):
    """A research preview never opens validation or final-test observations."""
    integer(limit, "preview limit", 1, 100)
    if split != "train" or not dataset["train"] or "inputs" not in dataset["train"][0]:
        raise DatasetError("preview is limited to training")
    return {"split": split, "frames": deepcopy(dataset[split][:limit])}


def policy_input(frame, symbol, account, spec):
    """Join current account state at decision time, after market preprocessing."""
    declared = input_spec(spec)
    if symbol not in frame["inputs"] or not isinstance(account, dict):
        raise DatasetError("missing symbol or account snapshot")
    if "ts" in account and account["ts"] != frame["ts"]:
        raise DatasetError("account snapshot is from another decision time")
    vector = list(frame["inputs"][symbol])
    if len(vector) != sum(g["dimension"] for g in declared["inputs"]):
        raise DatasetError("market dimension mismatch")
    for key in declared["account"]:
        if key == "held" and "positions" in account:
            if type(account["positions"]) is not dict:
                raise DatasetError("invalid account positions")
            vector.append(account["positions"].get(symbol, 0))
        else:
            vector.append(account.get(key))
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in vector):
        raise DatasetError("missing or invalid model input")
    return [float(v) for v in vector]
