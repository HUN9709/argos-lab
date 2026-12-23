"""Discover projects as data. Only the training worker calls load_algorithm.

Trust pins exact local bytes. It does not sandbox Python or authenticate the
workspace owner. Never add a project directory to sys.path.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from types import ModuleType

from . import pins


class ProjectError(ValueError):
    """Invalid declaration, source, trust decision or project layout."""


_MANIFEST = "manifest.json"
_SOURCE = "algorithm.py"
_REQUIREMENTS = "requirements.txt"
_LIMIT = 16 * 1024
_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_VERSION = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}")
_RESERVED = re.compile(r"con|prn|aux|nul|(?:com|lpt)[0-9]")


def _check_id(value: str) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value) or _RESERVED.fullmatch(value):
        raise ProjectError("invalid project id")


def _check_path(path: Path, *, directory: bool, create: bool = False) -> None:
    """Check every component before descending, including Windows junctions."""
    path = path.absolute()
    if ".." in path.parts:
        raise ProjectError("parent traversal is not allowed")
    for item in (*reversed(path.parents), path):
        is_dir = item != path or directory
        try:
            info = item.lstat()
        except FileNotFoundError:
            if not (is_dir and create):
                raise
            item.mkdir(exist_ok=True)
            info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ProjectError("links and reparse points are not allowed")
        if is_dir:
            if not stat.S_ISDIR(info.st_mode):
                raise ProjectError("expected directory")
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ProjectError("expected a regular file with no aliases")


def _read(path: Path, size: int, *, allow_empty=False) -> bytes:
    _check_path(path, directory=False)
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if (not data and not allow_empty) or len(data) > size:
        raise ProjectError(f"empty or oversized {path.name}")
    return data


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ProjectError("duplicate JSON key")
    return result


def _validate(value: dict, *, pinned: bool) -> dict:
    keys = {"schema", "id", "version", "entry"}
    if isinstance(value, dict) and value.get("schema") == 2:
        keys.update({"inputs", "engine", "options"})
        if (value.get("engine") not in ("portfolio", "torch")
                or type(value.get("options")) is not dict or type(value.get("inputs")) is not dict
                or value["inputs"].get("schema") != 1 or not value["inputs"].get("inputs")):
            raise ProjectError("invalid market project declaration")
    if pinned:
        keys.add("digest")
    if type(value) is not dict or set(value) != keys:
        raise ProjectError("unexpected project fields")
    if type(value["schema"]) is not int or value["schema"] not in (1, 2):
        raise ProjectError("unsupported project schema")
    _check_id(value["id"])
    if not isinstance(value["version"], str) or not _VERSION.fullmatch(value["version"]):
        raise ProjectError("expected numeric project version x.y.z")
    if value["entry"] != "algorithm:Algorithm":
        raise ProjectError("expected entry algorithm:Algorithm")
    if pinned and (not isinstance(value["digest"], str)
                   or not re.fullmatch(r"[a-f0-9]{64}", value["digest"])):
        raise ProjectError("invalid project digest")
    return value


def _parse(data: bytes, *, pinned: bool = False) -> dict:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ProjectError("invalid project JSON") from exc
    return _validate(value, pinned=pinned)


def _digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name in (_MANIFEST, _SOURCE, _REQUIREMENTS):
        # An absent dependency file preserves the original two-file digest.
        # Even an empty file, when present, contributes its own length prefix.
        if name == _REQUIREMENTS and name not in files:
            continue
        digest.update(len(files[name]).to_bytes(8, "big"))
        digest.update(files[name])
    return digest.hexdigest()


def dependencies(files: dict[str, bytes]) -> list[str]:
    """Read the approved snapshot, never a mutable path or a pip configuration."""
    try:
        return pins.parse(files.get(_REQUIREMENTS, b""))
    except ValueError as exc:
        raise ProjectError(str(exc)) from exc


def dependency_map(files: dict[str, bytes]) -> dict[str, str]:
    """Map direct distribution names to top-level Python import names."""
    names = (pin.split("==", 1)[0] for pin in dependencies(files))
    return {name: pins.import_name(name) for name in names}


def dependency_imports(files: dict[str, bytes]) -> set[str]:
    return set(dependency_map(files).values())


def _scan(root: Path, selected: str | None = None) -> tuple[list[dict], dict[str, bytes]]:
    """List metadata, retaining only the requested project's exact source bytes."""
    if selected is not None:
        _check_id(selected)
    descriptions = []
    matched = {}
    ids = set()
    try:
        _check_path(root, directory=True)
        for folder in sorted(root.iterdir()):
            if folder.name == "AGENTS.md":
                # Developer instructions live next to projects, never in a worker snapshot.
                _check_path(folder, directory=False)
                continue
            _check_path(folder, directory=True)
            names = {file.name for file in folder.iterdir()}
            if names - {_REQUIREMENTS} != {_MANIFEST, _SOURCE}:
                raise ProjectError("expected manifest.json, algorithm.py and optional requirements.txt")
            files = {_MANIFEST: _read(folder / _MANIFEST, _LIMIT),
                     _SOURCE: _read(folder / _SOURCE, 1024 * 1024)}
            if _REQUIREMENTS in names:
                files[_REQUIREMENTS] = _read(folder / _REQUIREMENTS, pins.MAX_BYTES, allow_empty=True)
            info = _parse(files[_MANIFEST])
            if info["id"] in ids:
                raise ProjectError("duplicate project id")
            ids.add(info["id"])
            if folder.name != info["id"]:
                raise ProjectError("project directory must match id")
            descriptions.append({**info, "digest": _digest(files)})
            if info["id"] == selected:
                matched = files
    except OSError as exc:
        raise ProjectError("cannot read project directory or files") from exc
    if selected is not None and not matched:
        raise ProjectError("unknown project id")
    return descriptions, matched


def discover(root: Path) -> list[dict]:
    return _scan(root)[0]


def _selected(root: Path, project_id: str) -> tuple[dict, dict[str, bytes]]:
    _check_id(project_id)
    infos, files = _scan(root, project_id)
    return next(info for info in infos if info["id"] == project_id), files


def describe(root: Path, project_id: str) -> dict:
    return _selected(root, project_id)[0]


def _inspect(source: bytes, *, tensor=False, imports=()) -> None:
    """Reject broken entry declarations and unprovided dependencies without imports."""
    try:
        tree = ast.parse(source.decode("utf-8"), filename=_SOURCE)
        compile(tree, _SOURCE, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ProjectError("invalid algorithm source") from exc
    if sum(isinstance(node, ast.ClassDef) and node.name == "Algorithm" for node in tree.body) != 1:
        raise ProjectError("declare one top-level Algorithm class")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if not node.level else [""]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if tensor and name in ("argos_research_lab.tensor", "torch", "torch.nn"):
                continue
            top = name.split(".")[0]
            if name != "argos_research_lab.learning" and top not in sys.stdlib_module_names and top not in imports:
                raise ProjectError("algorithm.py에 허용되지 않았거나 requirements.txt에 없는 모듈이 있습니다.")


def verified_sources(root: Path, description: dict) -> dict[str, bytes]:
    """Return a self-contained snapshot for copying to the isolated worker."""
    _validate(description, pinned=True)
    info, files = _selected(root, description["id"])
    if description != info:
        raise ProjectError("project declaration or digest changed")
    _inspect(files[_SOURCE], tensor=description.get("engine") == "torch", imports=dependency_imports(files))
    return files


def _record(workspace: Path, project_id: str) -> Path:
    _check_id(project_id)
    return workspace / "trusted" / f"{project_id}.json"


def trust(workspace: Path, root: Path, project_id: str, expected_digest: str) -> dict:
    info, files = _selected(root, project_id)
    if info["digest"] != expected_digest:
        raise ProjectError("project digest differs from reviewed digest")
    _inspect(files[_SOURCE], tensor=info.get("engine") == "torch", imports=dependency_imports(files))
    path = _record(workspace, project_id)
    try:
        _check_path(path.parent, directory=True, create=True)
        try:
            previous = _parse(_read(path, _LIMIT), pinned=True)
        except FileNotFoundError:
            pass
        else:
            if previous["id"] != project_id:
                raise ProjectError("conflicting project trust record")
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(json.dumps(info, sort_keys=True).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    except OSError as exc:
        raise ProjectError("cannot save project trust record") from exc
    return info


def require_trusted(workspace: Path, root: Path, project_id: str) -> dict:
    try:
        info = _parse(_read(_record(workspace, project_id), _LIMIT), pinned=True)
    except OSError as exc:
        raise ProjectError("project not trusted or trust record unreadable") from exc
    if info["id"] != project_id:
        raise ProjectError("conflicting project trust record")
    verified_sources(root, info)
    return info


def load_algorithm(root: Path, description: dict):
    """Worker only. Compile the verified bytes without consulting import caches."""
    files = verified_sources(root, description)
    from .learning import RLAlgorithmBase

    name = "_argos_project_" + description["digest"]
    module = ModuleType(name)
    module.__file__ = _SOURCE
    sys.modules[name] = module  # Required by dataclass annotations during execution.
    try:
        code = compile(files[_SOURCE].decode("utf-8"), _SOURCE, "exec", dont_inherit=True)
        exec(code, module.__dict__)
        cls = module.__dict__.get("Algorithm")
        if (not isinstance(cls, type) or cls.__module__ != name
                or not issubclass(cls, RLAlgorithmBase)):
            raise ProjectError("Algorithm must derive from RLAlgorithmBase")
        instance = cls()
        if not isinstance(instance, RLAlgorithmBase):
            raise ProjectError("invalid Algorithm instance")
        return instance
    except ProjectError:
        raise
    except Exception as exc:
        raise ProjectError("cannot initialize algorithm") from exc
    finally:
        sys.modules.pop(name, None)
