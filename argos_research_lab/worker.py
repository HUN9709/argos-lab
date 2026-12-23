"""Disposable worker. Only reviewed local Python is supported."""
import contextlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site):
        sys.exit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argos_research_lab.learning import train, infer, replay
from argos_research_lab.projects import load_algorithm
from argos_research_lab.env_bootstrap import activate, module_names, ROOTS


def project_paths():
    if sys.argv[1:2] == ["--project-env"]:
        return activate()
    return None, None


def restrict(root, *, tensor=False, paths=(None, None)):
    """Guard against accidental I/O. Python audit hooks are not a hostile-code sandbox."""
    library = Path(os.__file__).resolve().parent
    local, framework = paths
    installed = module_names(local) if local else set()
    if framework:
        installed.update(ROOTS)
    blocked = ("subprocess.", "socket.", "sqlite3.", "ctypes.", "winreg.", "os.system",
               "os.exec", "os.spawn", "os.fork", "os.startfile", "os.kill", "os.remove",
               "os.rmdir", "os.rename", "os.mkdir", "os.truncate", "os.link", "os.symlink",
               "os.chmod", "os.chdir", "os.putenv", "os.posix_spawn", "shutil.")

    def audit(event, args):
        if event.startswith(blocked):
            raise PermissionError("restricted operation")
        if event == "import":
            name = args[0]
            if tensor and name in sys.modules:
                return
            if (name != "argos_research_lab.learning"
                    and name.split(".")[0] not in sys.stdlib_module_names
                    and name.split(".")[0] not in installed):
                raise PermissionError("restricted import")
        if event in ("open", "os.scandir", "os.listdir"):
            if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                raise PermissionError("read only")
            path = Path(args[0] or ".").resolve()
            if local and path.is_relative_to(local):
                return
            if framework and path.is_relative_to(framework):
                relative = path.relative_to(framework)
                if relative.parts and relative.parts[0].split(".")[0] in ROOTS:
                    return
            if tensor and path.is_relative_to(Path(sys.prefix).resolve() / "Lib" / "site-packages" / "torch"):
                return
            if not (path.is_relative_to(root) or path.is_relative_to(library)):
                raise PermissionError("restricted path")

    sys.addaudithook(audit)


def emit(frame):
    line = json.dumps(frame, allow_nan=False, separators=(",", ":"))
    sys.__stdout__.buffer.write(line.encode("ascii") + b"\n")
    sys.__stdout__.buffer.flush()


class Interrupted(BaseException):
    pass


def execute(request):
    root = Path.cwd().resolve()
    restrict(root, paths=project_paths())
    algorithm = load_algorithm(root, request["project"])
    mode, cost = request["mode"], request["cost_bps"]
    if mode == "infer":
        return infer(algorithm, request["weights"], cost, request["step"])
    if mode == "replay":
        return replay(algorithm, request["weights"], cost)
    if mode != "train":
        raise ValueError("unsupported mode")
    checkpoint = request["resume"]

    def capture(state):
        nonlocal checkpoint
        checkpoint = state

    def progress(done, total):
        emit({"progress": done, "total": total})
        if sys.stdin.buffer.readline() != b"go\n":
            raise Interrupted

    try:
        result = train(algorithm, request["seed"], request["epochs"], cost, progress,
                       resume=request["resume"], checkpoint_callback=capture)
    except Interrupted:
        return {"checkpoint": checkpoint}
    return {"training": result, "checkpoint": checkpoint,
            "evaluation": replay(algorithm, result["weights"], cost)}


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
            response = execute(json.loads(sys.stdin.buffer.readline()))
        emit({"result": response})
    except BaseException:
        sys.exit(1)
