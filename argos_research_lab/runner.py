"""A bounded JSON pipe, no shell, no account profile or inherited secrets."""
import json
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from .projects import _check_id

LIMIT = 4 * 1024 * 1024


class WorkerError(ValueError):
    pass


def _read(pipe, inbox, limit):
    try:
        remaining = limit
        while line := pipe.readline(remaining + 1):
            remaining -= len(line)
            if remaining < 0:
                return
            inbox.put(line)
    finally:
        inbox.put(b"")


def invoke(files, request, progress=None, timeout=60, *, runtime=None, environment=None):
    _check_id(request["project"]["id"])
    with TemporaryDirectory(prefix="argos-research-") as tmp:
        snapshot = Path(tmp) / request["project"]["id"]
        snapshot.mkdir()
        for name in ("algorithm.py", "manifest.json", "requirements.txt"):
            if name == "requirements.txt" and name not in files:
                continue
            (snapshot / name).write_bytes(files[name])
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
        limit = LIMIT
        if runtime:
            env.update(TEMP=tmp, TMP=tmp, HOME=tmp, USERPROFILE=tmp, USERNAME="lab-worker",
                       TORCHINDUCTOR_CACHE_DIR=tmp, PYTHONNOUSERSITE="1")
            cmd = [str(runtime), "-I", "-B", "-u", str(Path(__file__).with_name("tensor_worker.py"))]
            limit = 64 * 1024 * 1024
        else:
            cmd = [sys.executable, "-I", "-S", "-B", "-u", str(Path(__file__).with_name("worker.py"))]
        if environment:
            script = "tensor_worker.py" if runtime else "worker.py"
            cmd = [str(environment.python), "-I", "-S", "-B", "-u",
                   str(Path(__file__).with_name(script)), "--project-env"]
            if environment.framework:
                cmd.append(str(environment.framework))
        elif "requirements.txt" in files:
            raise WorkerError("프로젝트 전용 환경을 먼저 준비하세요.")
        with subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, close_fds=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            inbox = Queue()
            reader = Thread(target=_read, args=(child.stdout, inbox, limit), daemon=True)
            reader.start()
            deadline = monotonic() + timeout
            try:
                child.stdin.write(json.dumps(request, allow_nan=False).encode("ascii") + b"\n")
                child.stdin.flush()
                while True:
                    line = inbox.get(timeout=max(0, deadline - monotonic()))
                    if not line or len(line) > limit:
                        raise WorkerError("연구 작업자가 중단됐거나 결과 크기를 초과했습니다.")
                    frame = json.loads(line)
                    if runtime and "error" in frame:
                        reasons = {"ram": "RAM 한도 초과", "device": "학습 장치 또는 VRAM 확인",
                                   "input": "텐서 입력, 정책 또는 체크포인트 불일치",
                                   "worker": "전용 학습 환경 또는 알고리즘 오류"}
                        raise WorkerError(reasons.get(frame["error"], reasons["worker"]))
                    if "result" in frame:
                        if child.wait(timeout=5) or not isinstance(frame["result"], dict):
                            raise WorkerError("작업자 결과가 올바르지 않습니다.")
                        return frame["result"]
                    if runtime and progress is not None and set(frame) == {"progress", "total", "metrics"}:
                        proceed = progress(frame["progress"], frame["total"], frame["metrics"])
                    elif not runtime and progress is not None and set(frame) == {"progress", "total"}:
                        proceed = progress(frame["progress"], frame["total"])
                    else:
                        raise WorkerError("작업자 응답 형식이 올바르지 않습니다.")
                    child.stdin.write(b"go\n" if proceed else b"stop\n")
                    child.stdin.flush()
            except (Empty, subprocess.TimeoutExpired) as exc:
                raise WorkerError("작업자 제한 시간을 초과했습니다.") from exc
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                reader.join(timeout=2)
