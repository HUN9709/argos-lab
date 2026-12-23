"""Per-project venv ownership, explicit dependency approvals and replay locks.

No user code runs in this controller. The local workspace is a trusted boundary.
A plain project needs only a pip-free venv. Custom packages are installed once
into a fresh private environment; an existing environment is never pip-upgraded.
"""
from dataclasses import dataclass
from email.parser import BytesParser
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
from time import monotonic

from . import projects
from .artifacts import digest, encode
from .env_bootstrap import FRAMEWORK, ROOTS, module_names, site
from .lease import research_lease


class EnvironmentError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise EnvironmentError(message)


def _child(exe, args, *, timeout=60, cwd=None, install=False):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive", "TMP", "TEMP") if k in os.environ}
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE="1")
    if install:
        env.update(USERPROFILE=str(cwd), HOME=str(cwd))
    try:
        return subprocess.check_output([str(exe), "-I", "-B", "-X", "utf8", *args], cwd=cwd,
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        if install:
            raise EnvironmentError("설치에 실패했습니다. 지정 버전, 하위 의존성, Python 호환 휠과 공급원을 확인하세요.") from None
        raise EnvironmentError("프로젝트의 Python 3.12/3.13과 가상환경 생성을 확인하세요.") from None


def _hash(path):
    projects._check_path(path, directory=False)
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _tree(root):
    """Check launcher, pyvenv.cfg and installed files, without importing any package."""
    files = {}
    def walk(folder):
        projects._check_path(folder, directory=True)
        for item in folder.iterdir():
            if item.is_dir():
                walk(item)
            else:
                files[item.relative_to(root).as_posix()] = _hash(item)
    walk(root)
    return digest(files)


def _name(value):
    return re.sub(r"[-_.]+", "-", value).lower()


def _packages(folder):
    result = {}
    for metadata in folder.glob("*.dist-info/METADATA"):
        with metadata.open("rb") as stream:
            message = BytesParser().parse(stream, headersonly=True)
        name = _name(message["Name"])
        _require(name not in result, "같은 패키지가 두 버전으로 설치됐습니다.")
        result[name] = (message["Version"].lower(), metadata)
    return result


def _interpreter(tensor):
    if tensor:
        from .training import runtime
        return runtime().absolute()
    return Path(sys.executable).absolute()


@lru_cache(maxsize=8)
def _base(exe, stamp):
    desc = json.loads(_child(exe, ["-c",
        "import sys,sysconfig,json;print(json.dumps([sys.version.split()[0],sysconfig.get_path('purelib')]))"]))
    _require(desc[0].startswith(("3.12.", "3.13.")), "Python 3.12 또는 3.13 환경을 선택하세요.")
    return desc[0], Path(desc[1])


def _framework(folder):
    # Read framework metadata, not packages inherited from the user's Python.
    result = {}
    for folder_info in folder.glob("*.dist-info"):
        name = _name(folder_info.name.split("-", 1)[0])
        if name in FRAMEWORK:
            metadata = folder_info / "METADATA"
            with metadata.open("rb") as stream:
                package = BytesParser().parse(stream, headersonly=True)
            _require(_name(package["Name"]) == name and name not in result, "학습 환경의 패키지 버전을 확인하세요.")
            result[name] = (package["Version"].lower(), metadata)
    _require({"torch", "psutil", "numpy"} <= result.keys(), "전용 학습 환경에서 torch, psutil, numpy를 확인하세요.")
    return result


@dataclass(frozen=True)
class Worker:
    python: Path | None
    framework: Path | None
    lock: dict


def _python(root):
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _wheels(folder):
    projects._check_path(folder, directory=True, create=True)
    return {f.name: _hash(f) for f in sorted(folder.glob("*.whl"))}


# Run pip from the controller's bundled wheel, not from any project or PATH.
# A new --without-pip venv contains only fixed framework metadata at this point.
_PIP = """
import runpy,sys
from urllib.parse import urlsplit
sys.path.insert(0,sys.argv.pop(1))
offline = '--no-index' in sys.argv
def restrict(event,args):
    if event in ('subprocess.Popen','os.system') or (
            offline and event.startswith(('socket.connect','socket.getaddrinfo'))):
        raise PermissionError('wheel installs only')
sys.addaudithook(restrict)
from pip._vendor.requests.sessions import Session
original = Session.send
def send(self, request, **kwargs):
    url = urlsplit(request.url)
    if not ((offline and url.scheme == 'file' and not url.netloc)
            or (not offline and url.scheme == 'https'
                and url.netloc in ('pypi.org','files.pythonhosted.org'))):
        raise PermissionError('unexpected wheel source')
    return original(self, request, **kwargs)
Session.send = send
runpy.run_module('pip',run_name='__main__')
"""


def _install(root, base, packages, plan, wheels):
    folder = site(root, plan["python"])
    folder.mkdir(exist_ok=True, parents=True)
    # Seed distribution metadata only, so pip can satisfy e.g. stable-baselines3's
    # torch requirement without installing or replacing a multi-GB CUDA runtime.
    for _, metadata in base.values():
        target = folder / metadata.parent.name
        target.mkdir()
        shutil.copyfile(metadata, target / "METADATA")
    bundled = Path(os.__file__).parent / "ensurepip" / "_bundled"
    pip = next(bundled.glob("pip-*.whl"), None)
    _require(pip is not None, "설치 관리용 Python의 ensurepip 패키지가 필요합니다.")
    with tempfile.TemporaryDirectory(prefix="lab-pip-") as tmp:
        scratch = Path(tmp)
        args = ["-c", _PIP, str(pip), "--isolated", "--no-input", "--disable-pip-version-check",
                "install", "--no-cache-dir", "--no-compile", "--only-binary=:all:", "--no-warn-script-location",
                "--report", str(scratch / "installed.json")]
        if base:
            constraints = scratch / "framework.txt"
            constraints.write_text("\n".join(f"{name}=={version}" for name,(version,_) in base.items()),
                                   encoding="utf-8")
            args.extend(["--constraint", str(constraints)])
        if plan["source"] == "offline":
            args.extend(["--no-index", "--find-links", str(wheels)])
        else:
            args.extend(["--index-url", "https://pypi.org/simple"])
        _child(_python(root), [*args, *packages], cwd=scratch, timeout=600, install=True)
        report = json.loads((scratch / "installed.json").read_text("utf-8"))
        archives = {}
        for entry in report["install"]:
            name = _name(entry["metadata"]["name"])
            archive = entry["download_info"]["archive_info"].get("hashes", {}).get("sha256")
            _require(archive and not entry.get("is_direct") and name not in base,
                     "허용되지 않은 직접 다운로드 또는 공통 라이브러리 교체입니다.")
            if plan["source"] == "offline":
                _require(archive in plan["wheels"].values(), "검토한 휠과 실제 파일이 다릅니다.")
            archives[name] = archive
    resolved = _packages(folder)
    _require(set(resolved) == set(archives) | set(base), "설치된 패키지 목록이 요청과 일치하지 않습니다.")
    for pin in packages:
        name, version = pin.split("==")
        _require(name in resolved and version == resolved[name][0], "요청한 패키지 버전과 다릅니다.")
    roots = module_names(folder)
    reserved = {"argos_research_lab","app","modules","sitecustomize","usercustomize","pip"}
    _require(not roots.intersection(reserved | set(sys.stdlib_module_names) | (ROOTS if base else set())),
             "패키지의 모듈 이름이 Python 또는 Lab 환경과 충돌합니다.")
    _require(set(plan["imports"]) <= roots | (ROOTS if base else set()),
             "패키지의 import 이름과 requirements.txt 선언을 확인하세요.")
    return sorted(f"{name}=={resolved[name][0]}" for name in archives), archives


class Environments:
    def __init__(self, workspace, projects_root):
        self.root = workspace / "environments"
        self.wheels = workspace / "wheels"
        self.projects = projects_root

    def _context(self, project, files):
        tensor = project.get("engine") == "torch"
        exe = _interpreter(tensor)
        py, folder = _base(exe, exe.stat().st_mtime_ns)
        framework = _framework(folder) if tensor else {}
        requirements = projects.dependencies(files)
        base = dict(python=py, framework=sorted(f"{name}=={v}" for name,(v,_) in framework.items()))
        key = digest(dict(schema=1, project=project["digest"], **base))
        # Separate physical installs when two launchers have identical versions.
        path = self.root / project["id"] / (key[:16] + "-" + digest(str(exe))[:8])
        return path, exe, folder if tensor else None, framework, dict(
            id=project["id"], digest=project["digest"], requirements=requirements, key=key, **base)

    def _read(self, path, meta, *, verify=True):
        record = json.loads(projects._read(path / "current.json", 1024 * 1024))
        _require(all(record[k] == v for k,v in meta.items()), "승인된 실행 환경이 달라졌습니다.")
        slot = record["slot"]
        _require(re.fullmatch("[0-9a-f]{12}", slot), "가상환경 경로가 손상됐습니다.")
        if verify:
            _require(_tree(path / slot) == record["tree"], "설치된 파일이 바뀌었습니다. 환경을 다시 준비하세요.")
        return record

    def status(self, project, files=None):
        info = dict(state="builtin", ready=True, source=None, python=None, packages=[],
                    message="프로젝트 전용 가상환경을 첫 실행에 준비합니다. 추가 설치가 필요 없습니다.",
                    key=project["digest"], requirements=[])
        try:
            if files is None:
                files = projects.verified_sources(self.projects, project)
            info["requirements"] = projects.dependencies(files)
            if not info["requirements"]:
                return info
            path, _, _, _, meta = self._context(project, files)
            info.update(meta)
            if not (path / "current.json").is_file():
                return dict(info, state="missing", ready=False, message="전용 환경에 필요한 패키지를 승인하고 설치하세요.")
            record = self._read(path, meta)
            return dict(info, source=record["source"], state="ready", packages=record["packages"],
                        message="전용 환경 준비 완료")
        except (OSError, ValueError, KeyError, TypeError):
            return dict(info, ready=False, state="changed", message="프로젝트 선언이나 설치 환경이 변경됐습니다. 다시 확인하세요.")

    def plan(self, name, source):
        _require(source in ("offline","pypi"), "오프라인 또는 PyPI를 선택하세요.")
        project = projects.require_trusted(self.root.parent, self.projects, name)
        files = projects.verified_sources(self.projects, project)
        _, _, _, _, meta = self._context(project, files)
        _require(meta["requirements"], "추가 설치가 없는 프로젝트입니다.")
        index = _wheels(self.wheels) if source == "offline" else {}
        plan = dict(meta, source=source, wheelhouse=str(self.wheels), wheels=index, packages=[],
                    imports=sorted(projects.dependency_imports(files)))
        return dict(plan, approval=digest(plan))

    def install(self, name, source, approval):
        plan = self.plan(name, source)
        _require(type(approval) is str and secrets.compare_digest(plan["approval"], approval),
                 "검토한 설치 계획이 변경됐습니다. 다시 확인하세요.")
        project = projects.require_trusted(self.root.parent, self.projects, name)
        _require(project["digest"] == plan["digest"], "프로젝트가 변경됐습니다.")
        self._prepare(project, projects.verified_sources(self.projects, project), plan)
        return self.status(project)

    def _prepare(self, project, files, plan=None):
        path, exe, folder, framework, meta = self._context(project, files)
        if plan:
            _require(all(plan[k] == v for k,v in meta.items()), "설치할 환경이 변경됐습니다.")
        projects._check_path(path, directory=True, create=True)
        with research_lease(path / "install.lock"):
            if (path / "current.json").is_file():
                try:
                    self._read(path, meta)
                    return
                except (OSError, ValueError, TypeError, KeyError):
                    # Never execute a modified environment. A pip-free project
                    # can be rebuilt locally without granting install rights.
                    pass
            _require(plan or not meta["requirements"], "의존성 설치를 승인하세요.")
            slot = secrets.token_hex(6)
            root = path / slot
            root.mkdir()
            try:
                _child(exe, ["-m", "venv", "--without-pip", "--copies", str(root)])
                packages, archives = [], {}
                if plan:
                    packages, archives = _install(root, framework, meta["requirements"], plan, self.wheels)
                    _require(self.plan(project["id"], plan["source"])["approval"] == plan["approval"],
                             "설치 중 프로젝트 또는 휠이 변경됐습니다.")
                record = dict(meta, slot=slot, source=plan["source"] if plan else None,
                              packages=packages, archives=archives, tree=_tree(root))
                with tempfile.NamedTemporaryFile(dir=path, delete=False) as fp:
                    fp.write(encode(record))
                os.replace(fp.name, path / "current.json")
            except BaseException:
                shutil.rmtree(root, ignore_errors=True)
                raise

    def resolve(self, project, files, *, launch=False):
        path, _, folder, _, meta = self._context(project, files)
        if not meta["requirements"] and not launch:
            return Worker(None, folder, dict(meta, packages=[], archives={}))
        if not meta["requirements"]:
            self._prepare(project, files)
        elif not (path / "current.json").is_file():
            raise EnvironmentError("먼저 프로젝트 환경을 검토하고 의존성 설치를 승인하세요.")
        try:
            record = self._read(path, meta)
        except (OSError, ValueError, TypeError, KeyError):
            raise EnvironmentError("설치된 파일이 변경됐습니다. 환경과 패키지를 확인하세요.") from None
        return Worker(_python(path / record["slot"]), folder,
                      dict(meta, packages=record["packages"], archives=record["archives"]))


class Approvals:
    """Single-use desktop approvals expire even when a dialog remains open."""
    def __init__(self, environments):
        self.environments = environments
        self._lock = Lock()
        self._pending = None

    def preview(self, name, source):
        with self._lock:
            self._pending = None
            plan = self.environments.plan(name, source)
            token = secrets.token_urlsafe(32)
            self._pending = token, plan, monotonic()
            return dict(plan, token=token)

    def apply(self, name, token, key, confirmed):
        with self._lock:
            pending, self._pending = self._pending, None
        _require(pending and confirmed is True and pending[0] == token and monotonic() - pending[2] < 300,
                 "설치 계획을 다시 확인하고 승인하세요.")
        plan = pending[1]
        _require(plan["id"] == name and plan["key"] == key, "프로젝트 또는 환경이 변경됐습니다.")
        return self.environments.install(name, plan["source"], plan["approval"])
