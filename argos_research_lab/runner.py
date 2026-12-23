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


def _read(pipe, inbox):
    try:
        remaining = LIMIT
        while line := pipe.readline(remaining + 1):
            remaining -= len(line)
            if remaining < 0:
                return
            inbox.put(line)
    finally:
        inbox.put(b"")


def invoke(files, request, progress=None, timeout=60):
    _check_id(request["project"]["id"])
    with TemporaryDirectory(prefix="argos-research-") as tmp:
        snapshot = Path(tmp) / request["project"]["id"]
        snapshot.mkdir()
        for name in ("algorithm.py", "manifest.json"):
            (snapshot / name).write_bytes(files[name])
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive") if k in os.environ}
        cmd = [sys.executable, "-I", "-S", "-B", "-u", str(Path(__file__).with_name("worker.py"))]
        with subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, close_fds=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            inbox = Queue()
            reader = Thread(target=_read, args=(child.stdout, inbox), daemon=True)
            reader.start()
            deadline = monotonic() + timeout
            try:
                child.stdin.write(json.dumps(request, allow_nan=False).encode("ascii") + b"\n")
                child.stdin.flush()
                while True:
                    line = inbox.get(timeout=max(0, deadline - monotonic()))
                    if not line or len(line) > LIMIT:
                        raise WorkerError("연구 작업자가 중단됐거나 결과 크기를 초과했습니다.")
                    frame = json.loads(line)
                    if "result" in frame:
                        if child.wait(timeout=5) or not isinstance(frame["result"], dict):
                            raise WorkerError("작업자 결과가 올바르지 않습니다.")
                        return frame["result"]
                    if progress is None or set(frame) != {"progress", "total"}:
                        raise WorkerError("작업자 응답 형식이 올바르지 않습니다.")
                    proceed = progress(frame["progress"], frame["total"])
                    child.stdin.write(b"go\n" if proceed else b"stop\n")
                    child.stdin.flush()
            except (Empty, subprocess.TimeoutExpired) as exc:
                raise WorkerError("작업자 제한 시간을 초과했습니다.") from exc
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                reader.join(timeout=2)
