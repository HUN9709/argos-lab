"""Versioned raw market rows. Only persistent and cache inputs reach SQLite.

The quota charges the larger of distinct payload bytes or SQLite growth
over an empty store. The free-space floor separately covers the entire volume.
"""

from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .projects import _check_path


class StorageError(ValueError):
    """Invalid rows, missing/corrupt data or insufficient storage."""


_SCHEMA = (
    "CREATE TABLE settings(id INTEGER PRIMARY KEY CHECK(id=1), max_bytes INTEGER NOT NULL,"
    " free_bytes INTEGER NOT NULL, on_full TEXT NOT NULL CHECK(on_full IN ('stop','oldest')),"
    " baseline INTEGER NOT NULL, raw_bytes INTEGER NOT NULL CHECK(raw_bytes>=0))",
    "INSERT INTO settings VALUES(1,30000000000,5000000000,'oldest',0,0)",
    "CREATE TABLE datasets(id TEXT PRIMARY KEY, first_ts INTEGER NOT NULL, count INTEGER NOT NULL,"
    " bytes INTEGER NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('persistent','cache')),"
    " protected INTEGER NOT NULL DEFAULT 0 CHECK(protected IN (0,1)))",
    "CREATE TABLE payload(hash BLOB PRIMARY KEY, data BLOB NOT NULL) WITHOUT ROWID",
    "CREATE TABLE members(dataset TEXT REFERENCES datasets(id) ON DELETE CASCADE, pos INTEGER,"
    " hash BLOB NOT NULL REFERENCES payload(hash), PRIMARY KEY(dataset,pos)) WITHOUT ROWID",
    "CREATE INDEX by_payload ON members(hash)",
    "CREATE TRIGGER charge AFTER INSERT ON payload"
    " BEGIN UPDATE settings SET raw_bytes=raw_bytes+length(NEW.data); END",
    "CREATE TRIGGER refund AFTER DELETE ON payload"
    " BEGIN UPDATE settings SET raw_bytes=raw_bytes-length(OLD.data); END",
    "CREATE TRIGGER retire AFTER DELETE ON members"
    " WHEN NOT EXISTS(SELECT 1 FROM members WHERE hash=OLD.hash)"
    " BEGIN DELETE FROM payload WHERE hash=OLD.hash; END",
)


def _pack(rows: list[dict]) -> dict[bytes, bytes]:
    """Stable order, exact duplicates only. Preserve late observations and revisions."""
    if not isinstance(rows, list) or not rows:
        raise StorageError("시세 행이 필요합니다.")
    ordered = {}
    for row in rows:
        if (type(row) is not dict or type(row.get("ts")) is not int or not -(2**63) <= row["ts"] < 2**63
                or not isinstance(row.get("symbol"), str) or not row["symbol"]
                or type(row.get("seq", 0)) is not int):
            raise StorageError("종목, 시각, 수신 순번을 확인하세요.")
        try:
            body = json.dumps(row, allow_nan=False, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode()
            if json.loads(body) != row:
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            raise StorageError("원본은 유한한 JSON 행이어야 합니다.") from None
        ordered[body] = (row["ts"], row["symbol"], row.get("seq", 0), body)
    return {sha256(body).digest(): body for body in sorted(ordered, key=ordered.get)}


def canonical_rows(rows: list[dict]) -> list[dict]:
    return [json.loads(body) for body in _pack(rows).values()]


def _ref(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise StorageError("저장본 지문이 잘못됐습니다.")
    return value


def _allocated(db):
    # auto_vacuum=FULL returns free pages to the filesystem on commit.
    pages = db.execute("PRAGMA page_count").fetchone()[0]
    unused = db.execute("PRAGMA freelist_count").fetchone()[0]
    return (pages - unused) * db.execute("PRAGMA page_size").fetchone()[0]


def _usage(db):
    raw, baseline = db.execute("SELECT raw_bytes,baseline FROM settings WHERE id=1").fetchone()
    allocated = _allocated(db)
    return dict(raw_bytes=raw, db_bytes=allocated, bytes=max(raw, allocated - baseline))


def _settings(db):
    row = db.execute("SELECT max_bytes,free_bytes,on_full FROM settings WHERE id=1").fetchone()
    if row is None:
        raise StorageError("저장 설정이 손상됐습니다.")
    return dict(row)


def _dataset(db, ref):
    row = db.execute("SELECT * FROM datasets WHERE id=?", (_ref(ref),)).fetchone()
    if row is None:
        raise StorageError("저장본이 없거나 이미 정리됐습니다.")
    return row


def _read(db, record, *, decode=True):
    """Verify both the row hashes and ordered manifest, including before eviction."""
    manifest = sha256()
    size = count = 0
    result = []
    for pos, key, body in db.execute(
            "SELECT pos,hash,data FROM members JOIN payload USING(hash)"
            " WHERE dataset=? ORDER BY pos", (record["id"],)):
        if pos != count or type(body) is not bytes or sha256(body).digest() != key:
            raise StorageError("원본 행의 지문이 일치하지 않습니다.")
        manifest.update(key)
        size += len(body)
        count += 1
        if decode:
            result.append(json.loads(body))
    if (manifest.hexdigest(), count, size) != (record["id"], record["count"], record["bytes"]):
        raise StorageError("저장본의 구성 또는 분량이 변경됐습니다.")
    return result


class Storage:
    """Local Lab store. 'oldest' evicts by market timestamp, then import order."""

    def __init__(self, workspace: Path):
        self.root = Path(workspace).absolute() / "storage"
        self.path = self.root / "market.sqlite3"
        self._memory = {}
        with self._transaction(create=True):
            if os.name != "nt":
                for marker in self.root.glob("*.lease"):
                    ref = marker.name.partition(".")[0]
                    if re.fullmatch("[0-9a-f]{64}", ref):
                        self._busy(ref)  # reap abandoned POSIX reader markers

    @contextmanager
    def _transaction(self, *, create=False):
        try:
            _check_path(self.root, directory=True, create=create)
            new = create and not self.path.exists() and not self.path.is_symlink()
            if not new:
                _check_path(self.path, directory=False)
            uri = self.path.as_uri() + ("?mode=rwc" if new else "?mode=rw")
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                if new:
                    db.execute("PRAGMA auto_vacuum=FULL")
                db.execute("BEGIN IMMEDIATE")
                if new and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    for query in _SCHEMA:
                        db.execute(query)
                    db.execute("UPDATE settings SET baseline=?", (_allocated(db),))
                _settings(db)
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise StorageError("시세 저장소와 남은 공간을 확인하세요.") from exc

    def configure(self, *, max_bytes=None, free_bytes=None, on_full=None) -> dict:
        """Persist limits. Apply eviction on cleanup or the next new version."""
        with self._transaction() as db:
            settings = _settings(db)
            for key, value in (("max_bytes", max_bytes), ("free_bytes", free_bytes), ("on_full", on_full)):
                if value is not None:
                    settings[key] = value
            if (type(settings["max_bytes"]) is not int or not 0 < settings["max_bytes"] < 2**63
                    or type(settings["free_bytes"]) is not int or not 0 <= settings["free_bytes"] < 2**63
                    or settings["on_full"] not in ("oldest", "stop")):
                raise StorageError("저장 상한, 최소 여유 공간, 정리 방법을 확인하세요.")
            db.execute("UPDATE settings SET max_bytes=:max_bytes,free_bytes=:free_bytes,on_full=:on_full",
                       settings)
            return settings

    def _busy(self, ref):
        # A reader creates a zero-byte marker while holding the same SQLite
        # writer lock as eviction. Windows delete-on-close forbids reopening.
        # POSIX orphan markers carry no flock after a process dies.
        for marker in self.root.glob(_ref(ref) + ".*.lease"):
            try:
                if os.name == "nt":
                    return True
                import fcntl
                if not re.fullmatch(ref + r"\.[0-9a-f]{32}\.lease", marker.name):
                    continue
                _check_path(marker, directory=False)
                with marker.open("rb") as handle:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    info = os.fstat(handle.fileno())
                    if info.st_size == 0 and os.path.samestat(info, marker.lstat()):
                        marker.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            except OSError:
                return True
        return False

    @contextmanager
    def open(self, ref: str):
        if isinstance(ref, str) and ref.startswith("tmp-"):
            if ref not in self._memory:
                raise StorageError("임시 실행이 끝나 원본을 복원할 수 없습니다.")
            rows = [json.loads(body) for body in self._memory[ref]]
            try:
                yield rows
            finally:
                rows.clear()
            return
        with ExitStack() as stack:
            with self._transaction() as db:
                record = _dataset(db, ref)
                if os.name == "nt":
                    stack.enter_context(NamedTemporaryFile(dir=self.root, prefix=ref + ".", suffix=".lease"))
                else:
                    import fcntl
                    path = self.root / f"{ref}.{uuid4().hex}.lease"
                    marker = path.open("xb")
                    stack.callback(path.unlink, missing_ok=True)
                    stack.enter_context(marker)
                    fcntl.flock(marker.fileno(), fcntl.LOCK_EX)
                rows = _read(db, record)
            yield rows

    def info(self) -> dict:
        with self._transaction() as db:
            items = [dict(row, protected=bool(row["protected"]), active=self._busy(row["id"]))
                     for row in db.execute("SELECT * FROM datasets ORDER BY rowid")]
            return dict(_settings(db), **_usage(db), free=shutil.disk_usage(self.root).free, items=items)

    def protect(self, ref: str, enabled: bool = True) -> None:
        if type(enabled) is not bool:
            raise StorageError("보호 여부는 참 또는 거짓으로 설정하세요.")
        with self._transaction() as db:
            _dataset(db, ref)
            db.execute("UPDATE datasets SET protected=? WHERE id=?", (enabled, ref))

    def _fit(self, db, before, free, keep):
        settings = _settings(db)
        def fits():
            now = _usage(db)
            growth = max(now[k] - before[k] for k in ("raw_bytes", "db_bytes"))
            return now["bytes"] <= settings["max_bytes"] and free - growth >= settings["free_bytes"]

        removed = []
        if fits():
            return removed
        if settings["on_full"] == "oldest":
            victims = db.execute("SELECT * FROM datasets WHERE mode='cache' AND protected=0"
                                 " ORDER BY first_ts,rowid").fetchall()
            for record in victims:
                key = record["id"]
                if key == keep or self._busy(key):
                    continue
                _read(db, record, decode=False)
                db.execute("DELETE FROM datasets WHERE id=?", (key,))
                removed.append(key)
                if fits():
                    return removed
        raise StorageError("삭제 가능한 캐시가 부족해 원본 수집을 중단했습니다.")

    def cleanup(self) -> list[str]:
        with self._transaction() as db:
            return self._fit(db, _usage(db), shutil.disk_usage(self.root).free, None)

    def save(self, rows: list[dict], mode: str = "cache") -> str:
        if mode not in ("temporary", "persistent", "cache"):
            raise StorageError("지원하지 않는 보관 방식입니다.")
        packed = _pack(rows)
        if mode == "temporary":
            key = "tmp-" + uuid4().hex
            self._memory[key] = tuple(packed.values())
            return key

        ref = sha256(b"".join(packed)).hexdigest()
        size = sum(map(len, packed.values()))
        first = json.loads(next(iter(packed.values())))["ts"]
        with self._transaction() as db:
            record = db.execute("SELECT * FROM datasets WHERE id=?", (ref,)).fetchone()
            if record is not None:
                _read(db, record, decode=False)
                if mode == "persistent" and record["mode"] == "cache":
                    db.execute("UPDATE datasets SET mode='persistent' WHERE id=?", (ref,))
                return ref
            if size > _settings(db)["max_bytes"]:
                raise StorageError("새 버전 한 개가 저장 상한보다 큽니다.")
            before, free = _usage(db), shutil.disk_usage(self.root).free
            db.execute("INSERT INTO datasets(id,first_ts,count,bytes,mode) VALUES(?,?,?,?,?)",
                       (ref, first, len(packed), size, mode))
            for pos, (key, body) in enumerate(packed.items()):
                old = db.execute("SELECT data FROM payload WHERE hash=?", (key,)).fetchone()
                if old is None:
                    db.execute("INSERT INTO payload VALUES(?,?)", (key, body))
                elif old[0] != body:
                    raise StorageError("공유 원본 행이 손상됐습니다.")
                db.execute("INSERT INTO members VALUES(?,?,?)", (ref, pos, key))
            # Insert and evict in a single rollback-safe transaction. Links
            # referenced by the incoming version survive older cache retirement.
            self._fit(db, before, free, ref)
        return ref

    def supplement(self, ref: str, rows: list[dict]) -> str:
        """Create an immutable union. Only previously unseen payloads consume quota."""
        with self.open(ref) as original:
            if ref.startswith("tmp-"):
                mode = "temporary"
            else:
                with self._transaction() as db:
                    mode = _dataset(db, ref)["mode"]
            return self.save(original + rows, mode=mode)

    @contextmanager
    def temporary(self, rows: list[dict]):
        ref = self.save(rows, mode="temporary")
        try:
            yield ref
        finally:
            self.discard(ref)

    def discard(self, ref: str) -> None:
        if not isinstance(ref, str) or not ref.startswith("tmp-"):
            raise StorageError("임시 실행 참조만 해제할 수 있습니다.")
        self._memory.pop(ref, None)

    def close(self) -> None:
        self._memory.clear()
