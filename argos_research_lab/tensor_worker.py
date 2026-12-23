"""Disposable torch process. Parent passes a verified project and just one time slice."""
import contextlib
import json
import os
from pathlib import Path
import sys
import threading

if __name__ == "__main__":
    if not sys.flags.isolated:
        sys.exit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argos_research_lab import portfolio, projects
from argos_research_lab.worker import emit, restrict, Interrupted, project_paths


def monitor(max_mb):
    import psutil
    child = psutil.Process()
    owner = child.parent()
    if not owner:
        os._exit(1)
    stop = threading.Event()

    def check():
        while not stop.wait(.25):
            if not owner.is_running():
                os._exit(1)
            if child.memory_info().rss > max_mb * 2**20:
                emit({"error": "ram"})
                os._exit(1)

    threading.Thread(target=check, daemon=True).start()
    return stop


def execute(request):
    from argos_research_lab import tensor
    import torch
    from argos_research_lab.compatibility import effective_inputs
    from argos_research_lab.evaluation import timing
    from argos_research_lab.inference import step_through
    cfg, limits = request["training"], request["limits"]
    device = cfg["device"]
    torch.set_num_threads(cfg["threads"])
    if device == "cuda":
        if not torch.cuda.is_available():
            return {"error": "device"}
        total = torch.cuda.get_device_properties(0).total_memory
        allowed = limits["vram_mb"] * 2**20
        if allowed > total:
            return {"error": "device"}
        torch.cuda.set_per_process_memory_fraction(allowed / total)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1, device=device))])
    import psutil
    process = psutil.Process()
    root = Path.cwd().resolve()
    restrict(root, tensor=True, paths=paths)
    project = request["project"]
    algorithm = projects.load_algorithm(root, project)
    algorithm.input_spec = effective_inputs(project, request)
    algorithm.external_dimension = request.get("external_dimension", 0)
    frames, account = request["frames"], request["account"]
    if request["mode"] == "train":
        checkpoint = request.get("resume")

        def progress(done, total_epochs, state, stats):
            nonlocal checkpoint
            checkpoint = state
            usage = {"vram": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                     "ram": process.memory_info().rss}
            emit(dict(progress=done, total=total_epochs, metrics={**stats, **usage}))
            if sys.stdin.buffer.readline() != b"go\n":
                raise Interrupted

        try:
            trained = tensor.train(algorithm, frames, account, cfg, resume=checkpoint, progress=progress)
        except Interrupted:
            return {"result": {"checkpoint": checkpoint}}
        return {"result": trained}

    def factory():
        return tensor.predictor(algorithm, request["policy"], device=device)

    if request["mode"] == "step":
        return {"result": step_through(frames, factory(), account, request.get("state"))}
    if request["mode"] == "timing":
        return {"result": timing(frames, factory, account, separable=project["options"].get("separable", True))}
    if request["mode"] != "replay":
        raise ValueError("unknown mode")
    result = portfolio.simulate(frames, factory(), account)
    result["strategy"] = project["id"]
    return {"result": result}


if __name__ == "__main__":
    try:
        paths = project_paths()
        request = json.loads(sys.stdin.buffer.readline())
        stop = monitor(request["limits"]["ram_mb"])
        with contextlib.redirect_stdout(None), contextlib.redirect_stderr(None):
            result = execute(request)
        stop.set()
        emit(result)
    except (KeyError, TypeError, ValueError):
        emit({"error": "input"})
    except BaseException:
        emit({"error": "worker"})
