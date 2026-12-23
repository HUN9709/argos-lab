"""Persistent Lab registrations and lifecycle events. No broker or application DB."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid

from .projects import ProjectError, _check_path


class RegistryError(ValueError):
    """An invalid request, conflicting writer or unreadable registry."""


_NEXT = {
    "prepared": {"queued"},
    "queued": {"running", "cancelled"},
    "running": {"pause_requested", "cancel_requested", "succeeded", "failed"},
    "pause_requested": {"paused", "cancel_requested", "failed"},
    "paused": {"queued", "cancelled"},
    "cancel_requested": {"cancelled"},
    "cancelled": set(),
    "succeeded": set(),
    "failed": set(),
}
_INTERRUPTED = {"running": "failed", "pause_requested": "failed", "cancel_requested": "cancelled"}


def _encode(value: dict) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise RegistryError("Expected finite JSON data") from exc


def _snapshot(value: dict) -> dict:
    if type(value) is not dict:
        raise RegistryError("Expected a JSON object")
    result = json.loads(_encode(value))
    if result != value:
        raise RegistryError("Non-JSON keys or values in object")
    return result


def _digest(previous: str, data: str) -> str:
    return hashlib.sha256((previous + data).encode()).hexdigest()


class _Ledger:
    """Replay the small control log only. Model files and training steps stay outside."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.runs: dict[str, dict] = {}
        self.history: dict[str, list[dict]] = {}
        self.seq, self.head = 0, ""
        # Check the tail as well as individual records so a deleted final event
        # cannot restore a previous attempt budget. This detects corruption,
        # not a hostile rewrite of the whole database and its integrity marker.
        expected = db.execute("SELECT seq, digest FROM lab_head WHERE singleton=1").fetchone()
        for seq, data in db.execute("SELECT seq, data FROM lab_events ORDER BY seq"):
            if seq != self.seq + 1 or not isinstance(data, str):
                raise RegistryError("Broken event sequence")
            self.seq, self.head = seq, _digest(self.head, data)
            try:
                self._apply(json.loads(data))
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise RegistryError("Invalid lifecycle history") from exc
        if expected != (self.seq, self.head):
            raise RegistryError("Registry history mismatch")

    def _apply(self, event: dict) -> dict:
        rid = event["id"]
        if "spec" in event:
            if rid in self.runs or event["status"] != "prepared" or event["revision"] != 0:
                raise RegistryError("Invalid registration")
            run = {key: event[key] for key in ("id", "spec", "budget", "attempt")}
            self.runs[rid] = run
            self.history[rid] = []
        else:
            prior = self.runs[rid]
            if event["status"] not in _NEXT[prior["status"]] or event["revision"] != prior["revision"] + 1:
                raise RegistryError("Invalid history transition")
        run = self.runs[rid]
        run.update(revision=event["revision"], status=event["status"], detail=event["detail"])
        self.history[rid].append({k: event[k] for k in ("id", "revision", "status", "detail", "at")})
        return run

    def append(self, rid: str, revision: int, status: str, detail: dict, **registration) -> dict:
        event = dict(id=rid, revision=revision, status=status, detail=detail,
                     at=datetime.now(timezone.utc).isoformat(), **registration)
        data = _encode(event)
        self.seq, self.head = self.seq + 1, _digest(self.head, data)
        self.db.execute("INSERT INTO lab_events VALUES (?, ?)", (self.seq, data))
        self.db.execute("UPDATE lab_head SET seq=?, digest=? WHERE singleton=1", (self.seq, self.head))
        return self._apply(event)

    def get(self, rid: str) -> dict:
        if not isinstance(rid, str) or rid not in self.runs:
            raise RegistryError("Unregistered run")
        return self.runs[rid]


class Registry:
    """Each operation reads a consistent snapshot. Writers serialize before replay."""

    def __init__(self, workspace: Path):
        self.path = Path(workspace).absolute() / "registry.sqlite3"
        with self._transaction(create=True, write=True):
            pass

    @contextmanager
    def _transaction(self, *, create=False, write=False):
        try:
            if create:
                _check_path(self.path.parent, directory=True, create=True)
            new = create and not self.path.exists() and not self.path.is_symlink()
            if not new:
                _check_path(self.path, directory=False)
            mode = "rwc" if new else "rw"
            uri = self.path.as_uri() + "?mode=" + mode
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if new and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    db.execute("CREATE TABLE lab_events(seq INTEGER PRIMARY KEY, data TEXT NOT NULL)")
                    db.execute("CREATE TABLE lab_head(singleton INTEGER PRIMARY KEY CHECK(singleton=1),"
                               "seq INTEGER NOT NULL, digest TEXT NOT NULL)")
                    db.execute("INSERT INTO lab_head VALUES (1, 0, '')")
                yield _Ledger(db)
        except (sqlite3.Error, OSError, ProjectError) as exc:
            raise RegistryError("Cannot access Lab registry") from exc

    def register(self, spec: dict, budget: int) -> dict:
        """Count all attempts, including cancellations before training starts."""
        if type(budget) is not int or budget < 1:
            raise RegistryError("Expected a positive attempt budget")
        spec = _snapshot(spec)
        if not spec:
            raise RegistryError("Missing experiment specification")
        with self._transaction(write=True) as ledger:
            # Serialize only during admission. Progress polling never has to
            # rebuild a full specification index.
            fingerprint = _encode(spec)
            previous = next((r for r in reversed(ledger.runs.values())
                             if _encode(r["spec"]) == fingerprint), None)
            attempt = 1
            if previous:
                if budget != previous["budget"]:
                    raise RegistryError("Attempt budget is frozen")
                if _NEXT[previous["status"]]:
                    raise RegistryError("Duplicate unfinished experiment")
                attempt = previous["attempt"] + 1
                if attempt > budget:
                    raise RegistryError("Attempt budget exhausted")
            rid = uuid.uuid4().hex
            if rid in ledger.runs or (self.path.parent / "legacy" / f"{rid}.json").exists():
                raise RegistryError("Conflicting execution ID")
            # Admission and enqueue commit together. Only the queued revision can start.
            ledger.append(rid, 0, "prepared", {}, spec=spec, attempt=attempt, budget=budget)
            return ledger.append(rid, 1, "queued", {})

    def get(self, run_id: str) -> dict:
        with self._transaction() as ledger:
            return ledger.get(run_id)

    def list(self) -> list[dict]:
        with self._transaction() as ledger:
            return list(ledger.runs.values())

    def history(self, run_id: str) -> list[dict]:
        with self._transaction() as ledger:
            ledger.get(run_id)
            return ledger.history[run_id]

    def transition(self, run_id: str, revision: int, status: str, *, detail: dict | None = None) -> dict:
        with self._transaction(write=True) as ledger:
            run = ledger.get(run_id)
            if type(revision) is not int or revision != run["revision"]:
                raise RegistryError("Stale run revision")
            if type(status) is not str or status not in _NEXT[run["status"]]:
                raise RegistryError("Invalid run transition")
            data = run["detail"] if detail is None else _snapshot(detail)
            return ledger.append(run_id, revision + 1, status, data)

    def recover(self) -> list[dict]:
        """Only the runtime holding the exclusive worker lock can identify orphans."""
        with self._transaction(write=True) as ledger:
            changed = []
            for run in ledger.runs.values():
                target = _INTERRUPTED.get(run["status"])
                if target:
                    detail = {**run["detail"], "reason": "worker_interrupted"}
                    changed.append(ledger.append(run["id"], run["revision"] + 1, target, detail))
            return changed
