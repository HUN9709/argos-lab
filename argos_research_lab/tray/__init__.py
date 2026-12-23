"""Windows Lab tray. No broker imports, global keystrokes or session URL files."""
from hashlib import sha256
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import threading
import time
import webbrowser


def workspace_key(workspace):
    path = os.path.normcase(os.path.realpath(workspace))
    return sha256(os.fsencode(path)).hexdigest()[:32]


def gpu_percent():
    """Device-wide utilization, not the learner's share. No PATH lookup."""
    root = os.environ.get("SystemRoot")
    if not root or not Path(root).is_absolute():
        return None
    program = Path(root) / "System32" / "nvidia-smi.exe"
    if not program.is_file():
        return None
    try:
        result = subprocess.run([program, "-i", "0", "--query-gpu=utilization.gpu",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, check=True, timeout=2,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        value = int(result.stdout.strip())
        return value if 0 <= value <= 100 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def label(state, gpu=None):
    if state["closing"]:
        return "현재 작업 완료 후 종료"
    if state["control"] == "resume":
        return "일시정지 · 재개 가능"
    if not state["busy"]:
        return {"done": "작업 완료", "failed": "실패 · 화면에서 확인"}.get(state["state"], "대기 중")
    cmd = state["cmd"]
    text = {"train": "학습", "resume": "학습", "batch_run": "일괄 실험",
            "example_train": "예제 학습", "check": "프로젝트 검사"}.get(cmd, "연구 작업")
    if state["total"]:
        text += f" {state['done']}/{state['total']}"
    if state["pausing"]:
        text += " · 정지 대기"
    if gpu is not None:
        text += f" · GPU 0 전체 {gpu}%"
    if state["vram"]:
        text += f" · 학습 최대 VRAM {state['vram']/1048576:.0f} MiB"
    return text


def run(httpd, browser, *, factory=None, opener=None, sample=None):
    if factory is None:
        if os.name != "nt":
            raise ValueError("시스템 트레이는 Windows에서만 지원합니다.")
        from .native import Tray
        factory = Tray
    opener = opener or webbrowser.open
    sample = sample or gpu_percent
    app = httpd.session
    inbox = Queue()
    icon = factory(workspace_key(app.manager.workspace), inbox.put)
    stopped = threading.Event()
    gpu = None

    def monitor():
        nonlocal gpu
        while not stopped.is_set():
            state = app.activity()
            if state["busy"] and state["cmd"] in ("train", "resume", "batch_run", "check"):
                gpu = sample()
                stopped.wait(4)
            else:
                gpu = None
                stopped.wait(.6)

    def commands():
        previous = None
        notice = None
        while not stopped.is_set():
            state = app.activity()
            text = notice[0] if notice and notice[1] >= time.monotonic() else label(state, gpu)
            current = (text, state["control"], state["busy"])
            if previous != current:
                icon.update(*current)
                previous = current
            try:
                action = inbox.get(timeout=.25)
            except Empty:
                continue
            try:
                if action == "exit":
                    app.finish(httpd)
                elif action == "open":
                    if not opener(httpd.url):
                        raise OSError("브라우저 오류")
                elif action in ("pause", "resume"):
                    app.control(action)
                notice = None
            except (ValueError, OSError, webbrowser.Error):
                notice = ("브라우저 열기 실패" if action == "open" else "작업 상태를 확인하세요.",
                          time.monotonic() + 4)

    workers = []
    try:
        if not icon.start():
            return
        app.tray_enabled = True
        for name, fn in (("Lab actions", commands), ("Lab GPU", monitor)):
            thread = threading.Thread(target=fn, name=name, daemon=True)
            thread.start()
            workers.append(thread)
        if browser:
            inbox.put("open")
        httpd.serve_forever(poll_interval=.15)
    finally:
        stopped.set()
        for thread in workers:
            thread.join(3)
        icon.close()
