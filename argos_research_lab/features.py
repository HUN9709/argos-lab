"""LAB-07. Local universe snapshots and optional point-in-time model inputs.

The registry receives digests and typed metadata, never file names, vectors or
watchlist contents. Use build() in the controller, not inside a policy worker.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from . import dataset
from .artifacts import digest
from .market_data import DatasetError, canonical, integer, symbol, timestamp
from .projects import _read, _unique


def _check(condition, message):
    if not condition:
        raise DatasetError(message)


def _label(value):
    _check(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value),
           "expected a versioned, path-free identifier")
    return value


def _names(values):
    _check(type(values) is list, "expected an array of symbols")
    return {symbol(entry) for entry in values}


def _document(path):
    try:
        payload = _read(path, 64 * 1024 * 1024)
        obj = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError) as exc:
        raise DatasetError("invalid local feature document") from exc
    dataset._keys(obj, {"schema", "universe", "streams"})
    integer(obj.get("schema"), "features schema", 1, 1)
    return obj


class _History:
    """One stream of full snapshots, keyed by event and receipt time."""
    def __init__(self, versions):
        grouped = defaultdict(dict)
        for row in versions:
            slot = grouped[row["ts"]]
            receipt = (row["received"], row["seq"])
            _check(receipt not in slot or slot[receipt] == row, "conflicting feature revision")
            slot[receipt] = row
        self.times = sorted(grouped)
        self.revisions = {t: [group[k] for k in sorted(group)] for t, group in grouped.items()}

    def get(self, ts, seq, age=None):
        cutoff = (ts, seq)
        for i in range(bisect_right(self.times, ts) - 1, -1, -1):
            stamp = self.times[i]
            if age is not None and ts - stamp > age:
                break
            for row in reversed(self.revisions[stamp]):
                if (row["received"], row["seq"]) <= cutoff:
                    # Do not keep using an invalidated version during reprocessing.
                    return row if (row["available"], row["seq"]) <= cutoff else None
        return None


def _times(row, *, generated):
    ts = timestamp(row.get("ts"))
    available = timestamp(row.get("available") if generated else row.get("available", ts))
    received = timestamp(row.get("received", available))
    _check(ts <= received <= available, "invalid feature receipt or availability")
    result = dict(ts=ts, received=received, available=available, seq=integer(row.get("seq", 0), "sequence"))
    if generated:
        at = timestamp(row.get("generated_at"))
        _check(ts <= at <= available, "feature was not generated at the declared availability")
        result["generated_at"] = at
    return result


def _universe(doc, folder):
    dataset._keys(doc, {"symbol", "symbols", "soi", "themes", "file", "as_of", "history", "exploratory"})
    picked = _names(doc.get("symbols", [])) | _names(doc.get("soi", []))
    if "symbol" in doc:
        picked.add(symbol(doc["symbol"]))
    themes = doc.get("themes", {})
    _check(type(themes) is dict, "themes must map names to symbols")
    for members in themes.values():
        picked.update(_names(members))
    if "file" in doc:
        name = doc["file"]
        _check(type(name) is str and Path(name).name == name and not any(c in name for c in "\\/:"),
               "symbol list must be next to the recipe's feature file")
        try:
            content = _read(folder / name, 1024 * 1024).decode("utf-8-sig")
        except (OSError, ValueError) as exc:
            raise DatasetError("cannot read symbol list") from exc
        picked.update(symbol(line.strip()) for line in content.splitlines() if line.strip())
    static = bool({"symbol", "symbols", "soi", "themes", "file"} & doc.keys())
    _check(not static or picked, "empty static symbol selection")
    observed = timestamp(doc["as_of"]) if "as_of" in doc else None
    exploratory = doc.get("exploratory", False)
    _check(type(exploratory) is bool, "exploratory must be boolean")
    current = bool({"soi", "themes", "file"} & doc.keys())
    _check(not current or observed is not None or exploratory,
           "a current watchlist requires as_of or an explicit exploratory override")
    records = doc.get("history", [])
    _check(type(records) is list and ("history" not in doc or records), "expected dated universe snapshots")
    changes = []
    for row in records:
        dataset._keys(row, {"ts", "received", "available", "seq", "symbols"})
        changes.append({**_times(row, generated=False), "symbols": sorted(_names(row.get("symbols")))})
    history = _History(changes)
    contract = dict(selected=digest(sorted(picked)), as_of=observed, current=current,
                    exploratory=exploratory, dated=bool(changes))
    return picked, history, contract, changes


def _candidate_rows(rows, query, picked, history, contract):
    _check(type(rows) is list and rows, "expected market rows")
    seq = integer(query.get("cutoff_seq", 0), "cutoff sequence")
    observed = contract["as_of"]
    active, result = {}, []
    for original in rows:
        row = canonical(original)
        ts = row["ts"]
        if ts not in active:
            members = None
            if history.times:
                event = history.get(ts, seq)
                members = set(event["symbols"]) if event else set()
            active[ts] = members
        members = active[ts]
        row["candidate"] = (row["candidate"] and (observed is None or ts >= observed)
                            and (not picked or row["symbol"] in picked)
                            and (members is None or row["symbol"] in members))
        result.append(row)
    return result


def _stream(definition):
    dataset._keys(definition, {"id", "kind", "provider", "version", "dimension", "required", "missing",
                               "currency", "cost_micros", "model", "seed", "trained_until", "rows",
                               "scope", "max_age_seconds"})
    kind = definition.get("kind")
    _check(kind in ("index", "fx", "embedding"), "unsupported feature kind")
    scope = definition.get("scope", "symbol" if kind == "embedding" else "market")
    _check(scope in ("market", "symbol"), "invalid feature scope")
    required = definition.get("required", True)
    missing = definition.get("missing", "error" if required else "zero")
    _check(type(required) is bool and missing == ("error" if required else "zero"),
           "mandatory streams require error, optional streams require zero with a mask")
    dimension = integer(definition.get("dimension"), "feature dimension", 1, 4096)
    currency = definition.get("currency")
    _check(currency in ("KRW", "USD"), "declare analysis currency separately from trading costs")
    contract = dict(id=_label(definition.get("id")), kind=kind, provider=_label(definition.get("provider")),
                    version=_label(definition.get("version")), scope=scope, dimension=dimension,
                    required=required, missing=missing, currency=currency)
    if "max_age_seconds" in definition:
        contract["max_age_seconds"] = integer(definition["max_age_seconds"], "feature age")
    if kind == "embedding":
        contract["model"] = _label(definition.get("model"))
        contract["seed"] = integer(definition.get("seed"), "embedding seed")
        contract["trained_until"] = timestamp(definition["trained_until"]) if "trained_until" in definition else None
    else:
        _check(not {"model", "seed", "trained_until"} & definition.keys(), "unexpected model metadata")
    records = definition.get("rows")
    _check(type(records) is list, "stream rows required")
    groups = defaultdict(list)
    for row in records:
        dataset._keys(row, {"symbol", "ts", "received", "available", "generated_at", "seq", "values"})
        key = symbol(row.get("symbol")) if scope == "symbol" else "*"
        _check(scope == "symbol" or "symbol" not in row, "market inputs have no instrument key")
        times = _times(row, generated=True)
        if contract.get("trained_until") is not None:
            _check(contract["trained_until"] <= times["generated_at"], "model trained after feature generation")
        values = row.get("values")
        _check(type(values) is list and len(values) == dimension
               and all(type(v) in (int, float) and -1e100 <= v <= 1e100 for v in values),
               "invalid feature vector")
        groups[key].append({**times, "values": [float(v) for v in values]})
    series = {key: _History(group) for key, group in groups.items()}
    generated = [r["generated_at"] for group in groups.values() for r in group]
    info = dict(**contract, cost_micros=integer(definition.get("cost_micros"), "analysis cost"),
                count=len(records), generated_first=min(generated, default=None),
                generated_last=max(generated, default=None))
    return series, contract, info


def _align(part, streams, cutoff_seq):
    """Only the source observations available at this exact close may enter the model."""
    aligned = []
    for frame in part:
        raw, missing = {}, {}
        for key in frame["inputs"]:
            values, mask = [], []
            for series, meta, _ in streams:
                history = series.get(key if meta["scope"] == "symbol" else "*")
                row = history.get(frame["ts"], cutoff_seq, meta.get("max_age_seconds")) if history else None
                if row is None and meta["required"]:
                    raise DatasetError(f"missing {meta['id']} input for {key} at {frame['ts']}")
                values.extend(row["values"] if row else [0.0] * meta["dimension"])
                mask.extend([row is None] * meta["dimension"])
            raw[key], missing[key] = values, mask
        aligned.append(dict(raw=raw, missing=missing, candidates=frame["candidates"], inputs={}))
    return aligned


def _restore(frozen, contract_hash, data_hash, dimension, replay):
    if frozen is None:
        return None, None
    _check(isinstance(frozen, dict) and "features" in frozen, "missing external preprocessing state")
    stored = deepcopy(frozen)
    _check(stored.pop("sha256", None) == digest(stored), "preprocessing digest mismatch")
    fields = stored.pop("features")
    _check(type(fields) is dict and fields.get("contract_sha256") == contract_hash,
           "feature declaration, model, seed, or universe changed")
    _check(not replay or fields.get("sha256") == data_hash, "feature data changed since training")
    for field in ("mean", "scale"):
        vector = fields.get(field)
        _check(type(vector) is list and len(vector) == dimension and
               all(type(v) in (int, float) and math.isfinite(v) and (field != "scale" or v > 0) for v in vector),
               "invalid frozen feature scale")
    return {**stored, "sha256": digest(stored)}, fields


def build(rows, selection=None, spec=None, *, features=None, frozen=None, replay=False):
    """Prepare market and external features under the same split and candidate rules."""
    if features is None:
        return dataset.build(rows, selection, spec, frozen=frozen, replay=replay)
    _check(isinstance(features, (str, Path)), "expected a local feature document")
    path = Path(features)
    obj = _document(path)
    definitions = obj.get("streams", [])
    _check(type(definitions) is list and len(definitions) <= 64 and (definitions or obj.get("universe")),
           "declare a universe or input streams")
    picked, history, universe, changes = _universe(obj.get("universe", {}), path.parent)
    streams = [_stream(d) for d in definitions]
    _check(len(streams) == len({s[1]["id"] for s in streams}), "duplicate feature id")
    dimension = sum(s[1]["dimension"] for s in streams)
    _check(dimension <= 4096, "too many input dimensions")
    contract_hash = digest(dict(schema=1, universe=universe, streams=[s[1] for s in streams]))
    data_hash = digest(dict(schema=1, universe=universe, history=changes, streams=definitions))
    original, state = _restore(frozen, contract_hash, data_hash, dimension, replay)
    _check(selection is None or type(selection) is dict, "invalid feature selection")
    query = {} if selection is None else dict(selection)
    if original is not None:
        query.setdefault("cutoff_seq", original["contract"]["cutoff_seq"])
    if picked:
        requested = set(dataset.symbols_list(query["symbols"])) if "symbols" in query else picked
        query["symbols"] = dataset.symbols_list(sorted(requested & picked))
    effective = _candidate_rows(rows, query, picked, history, universe)
    data = dataset.build(effective, query, spec, frozen=original, replay=replay)
    summary = data["summary"]
    boundary = summary["selection"]["cutoff_seq"]
    for name in ("train", "validation", "test"):
        if not data[name] or (name == "train" and state is not None):
            continue
        extra = _align(data[name], streams, boundary)
        if name == "train":
            mean, scale = dataset._fit(extra, dimension)
            state = dict(mean=mean, scale=scale, contract_sha256=contract_hash, sha256=data_hash)
        else:
            for row in extra:
                dataset._normalize(row, state["mean"], state["scale"])
        for frame, row in zip(data[name], extra, strict=True):
            for key in ("raw", "missing", "inputs"):
                for ticker, vector in frame[key].items():
                    vector.extend(row[key][ticker])
    scalers = data["preprocessing"]
    scalers.pop("sha256")
    scalers["features"] = state
    scalers["sha256"] = digest(scalers)
    selected = set(summary["selection"]["symbols"])
    # Coverage means only that the supplied dated snapshots span the requested
    # decisions. It cannot establish that a provider's historical list is complete.
    coverage = bool(changes) and not picked and not universe["exploratory"] and all(
        (snapshot := history.get(frame["ts"], boundary)) is not None
        and set(snapshot["symbols"]) <= selected
        for part in ("train", "validation", "test") for frame in data[part])
    summary["features"] = dict(
        schema=1, sha256=data_hash, contract_sha256=contract_hash, dimension=dimension,
        metadata=[s[2] for s in streams], scope="exploration",
        universe=dict(static_count=len(picked), snapshots=len(changes), as_of=universe["as_of"],
                      current=universe["current"], retrospective=universe["exploratory"],
                      complete_history=coverage),
    )
    summary["dimension"] += dimension
    summary["sha256"] = digest([summary["sha256"], data_hash, scalers["sha256"]])
    return data


def policy_input(frame, ticker, account, spec, metadata):
    """Join an extended vector to the current account without changing the market contract."""
    base_dim = sum(group["dimension"] for group in dataset.input_spec(spec)["inputs"])
    extra_dim = integer(metadata["dimension"], "external dimension", 0, 4096)
    values = frame["inputs"].get(ticker)
    _check(type(values) is list and len(values) == base_dim + extra_dim, "input shape changed")
    base = {**frame, "inputs": {ticker: values[:base_dim]}}
    joined = dataset.policy_input(base, ticker, account, spec)
    _check(all(type(v) in (float, int) and math.isfinite(v) for v in values[base_dim:]),
           "invalid external vector")
    return values.copy() + joined[base_dim:]
