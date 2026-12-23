"""Loopback-only research window. All operations use the regular CLI controllers."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import webbrowser

from . import projects
from .evaluation import evaluate
from .inference import fixed
from .study import Studies
from .artifacts import digest

UI = Path(__file__).parent / "ui"


class Desktop:
    def __init__(self, manager):
        self.manager = manager
        self.studies = Studies(manager)
        self.lock = threading.RLock()
        self.task = {"state": "idle"}
        self.serial = 0
        self.active = None
        self.pending = None
        self.pause_requested = False
        self.closing = False
        self.tray_enabled = False
        self.last_form = None
        self.running = None
        self.stop_batch = False
        self.imports = manager.workspace / "imports"
        self.imports.mkdir(exist_ok=True)

    def _path(self, filename, suffix):
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.lower().endswith(suffix):
            raise ValueError("imports 안의 파일명만 지정하세요.")
        path = self.imports / filename
        projects._check_path(path, directory=False)
        return str(path)

    def _recipe(self, source):
        recipe = deepcopy(source)
        if type(recipe) is not dict:
            raise ValueError("레시피 형식 오류")
        if recipe.get("features"):
            recipe["features"] = self._path(recipe["features"], ".json")
        if recipe.get("source", {}).get("type") == "csv":
            recipe["source"]["path"] = self._path(recipe["source"]["path"], ".csv")
        return recipe

    def info(self):
        root = self.manager.projects
        catalog = []
        for project in projects.discover(root):
            try:
                projects.require_trusted(self.manager.workspace, root, project["id"])
                trusted = True
            except ValueError:
                trusted = False
            catalog.append({**project, "trusted": trusted})
        return dict(projects=catalog, jobs=self.manager.registry.list(), storage=self.studies.store.info(),
                    imports=str(self.imports))

    def progress(self, rid, done, total, metrics):
        with self.lock:
            self.task.update(id=rid, done=done, total=total, metrics=metrics)
            # The learner reads the registry immediately after this callback.
            # Never interrupt validation or the final policy write.
            if self.pause_requested and done < total:
                job = self.manager.registry.get(rid)
                if job["status"] == "running":
                    self.manager.request(rid, job["revision"], "pause")

    def _registered(self, job):
        with self.lock:
            self.task["id"] = job["id"]

    def activity(self):
        with self.lock:
            task = self.task
            busy = task["state"] == "running"
            control = None
            if not self.closing:
                if busy and self.active and not self.pause_requested:
                    if self.active[0] == "batch_run" or task.get("done", 0) < task.get("total", 1):
                        control = "pause"
                elif not busy and self.pending:
                    control = "resume"
            metrics = task.get("metrics", {})
            return dict(state=task["state"], cmd=task.get("cmd"), serial=self.serial, busy=busy,
                        tray=self.tray_enabled, closing=self.closing, control=control,
                        pausing=busy and self.pause_requested, done=task.get("done"), total=task.get("total"),
                        vram=metrics.get("vram") if isinstance(metrics, dict) else None)

    def control(self, action):
        with self.lock:
            if action not in ("pause", "resume") or self.activity()["control"] != action:
                raise ValueError("현재 작업 상태에서는 요청을 처리할 수 없습니다.")
            if action == "pause":
                self.pause_requested = True
                if self.active[0] == "batch_run":
                    self.stop_batch = True
                return {"pausing": True}
            cmd, args = self.pending
            return self._launch(cmd, deepcopy(args))

    def finish(self, httpd):
        with self.lock:
            if self.closing:
                return
            self.closing = True
            worker = self.running
            if self.active and self.active[0] == "batch_run":
                self.stop_batch = True

        def drain():
            if worker:
                worker.join()
            httpd.shutdown()

        threading.Thread(target=drain, name="Lab shutdown", daemon=True).start()

    def _batch_progress(self, done, total, item):
        with self.lock:
            self.task.update(done=done, total=total, metrics=item)
            return not self.stop_batch

    def _execute(self, cmd, args):
        if cmd == "check":
            from .inspection import check
            return check(self.manager, args["project"])
        if cmd == "example_train":
            job = self.manager.register(args["project"], seed=args["seed"], epochs=args["epochs"])
            return self.manager.run(job["id"], job["revision"])
        if cmd == "example_compare":
            return self.manager.compare([args["left"], args["right"]])
        if cmd in ("example_step", "example_replay"):
            return self.manager.evaluate(args["id"], args["step"] if cmd == "example_step" else None)
        if cmd == "plan":
            from .feeds import plan
            values = args["query"]
            return plan(values["provider"], values["symbols"], values["start"], values["end"],
                        store=self.studies.store)
        if cmd.startswith("batch_"):
            from .batch import Batch
            engine = Batch(self.studies)
            if cmd == "batch_list":
                return engine.list()
            if cmd == "batch_plan":
                return engine.plan([self._recipe(r) for r in args["recipes"]], args["seeds"])
            if cmd == "batch_run":
                return engine.run(args["id"], retry_failed=args.get("retry", False), on_progress=self._batch_progress)
            if cmd == "batch_compare":
                return engine.compare(args["id"])
            if cmd == "batch_status":
                return engine.status(args["id"])
        r = self._recipe(args["recipe"])
        if cmd == "preview":
            return self.studies.preview(r)
        if cmd in ("train", "resume"):
            resume = (args["id"], args["revision"]) if cmd == "resume" else None
            return self.studies.execute(r, expected=args["expected"], resume=resume, on_progress=self.progress,
                                        on_registered=self._registered)
        if cmd == "replay":
            result = self.studies.replay(args["id"], r)
            job = self.manager.registry.get(args["id"])
            name = job["spec"]["project"]["id"]
            payload = self.manager.artifacts.load(job, "policy")
            with self.studies.prepare(r, frozen=payload["preprocessing"], replay=True) as (data, spec, _):
                if spec != job["spec"]:
                    raise ValueError("재생 자료 변경")
                report = evaluate(data["validation"], result[name], result["hold"], spec["account"])
            return dict(name=name, policy=result[name], hold=result["hold"], metrics=report,
                        fingerprint=digest(spec), comparisons=job["detail"]["validation"])
        if cmd in ("step", "timing", "score"):
            return fixed(self.studies, args["id"], r, mode=cmd, step=args.get("step"),
                         new_period=args.get("new_period", False))
        raise ValueError("지원하지 않는 동작입니다.")

    def _work(self, cmd, args):
        try:
            result = self._execute(cmd, args)
            json.dumps(result, allow_nan=False)
            outcome = {"state": "done", "result": result}
        except Exception as exc:
            message = str(exc)[:250] if isinstance(exc, ValueError) else "작업 입력과 실행 환경을 확인하세요."
            outcome = {"state": "failed", "error": message}
        with self.lock:
            if self.active and outcome["state"] == "done":
                if cmd == "batch_run" and self.stop_batch and result.get("can_resume"):
                    # Resuming a list must not silently retry failed experiments.
                    self.pending = ("batch_run", {"id": args["id"]})
                elif cmd in ("train", "resume") and result.get("status") == "paused":
                    self.pending = ("resume", dict(args, id=result["id"], revision=result["revision"]))
            self.active = None
            self.task = dict(outcome, serial=self.serial, cmd=cmd)

    def _launch(self, cmd, args):
        if self.closing or self.task["state"] == "running":
            raise ValueError("현재 작업이 끝난 뒤 다시 시도하세요.")
        if not isinstance(cmd, str) or not isinstance(args.get("recipe", {}), dict):
            raise ValueError("요청 또는 레시피 형식을 확인하세요.")
        self.stop_batch = self.pause_requested = False
        self.serial += 1
        self.task = {"state": "running", "cmd": cmd, "serial": self.serial}
        if cmd in ("train", "resume", "batch_run", "example_train"):
            self.pending = None
        if cmd in ("train", "resume", "batch_run"):
            self.last_form = args.get("form")
        if cmd == "batch_run" or (cmd in ("train", "resume") and args.get("recipe", {}).get("project")):
            self.active = (cmd, args)
            if cmd == "resume":
                self.task["id"] = args.get("id")
        self.running = threading.Thread(target=self._work, args=(cmd, args), daemon=False)
        self.running.start()
        return {"state": "running", "serial": self.serial}

    def call(self, cmd, args):
        if cmd == "activity":
            return self.activity()
        if cmd == "last_form":
            with self.lock:
                return self.last_form
        if cmd == "control":
            return self.control(args["action"])
        if self.closing and cmd not in ("info", "status"):
            raise ValueError("종료를 준비하고 있습니다.")
        if cmd == "info":
            return self.info()
        if cmd == "status":
            with self.lock:
                return self.task.copy()
        if cmd == "review":
            info = projects.describe(self.manager.projects, args["id"])
            files = projects.verified_sources(self.manager.projects, info)
            return dict(project=info, source=files["algorithm.py"].decode("utf-8"))
        if cmd == "trust":
            return projects.trust(self.manager.workspace, self.manager.projects, args["id"], args["digest"])
        if cmd == "limits":
            self.studies.store.configure(max_bytes=args["max"], free_bytes=args["free"], on_full=args["policy"])
            return self.studies.store.info()
        if cmd == "protect":
            self.studies.store.protect(args["id"], args["enabled"])
            return self.studies.store.info()
        if cmd in ("pause", "cancel"):
            with self.lock:
                if cmd == "pause" and self.active and self.task.get("id") == args["id"]:
                    if self.manager.registry.get(args["id"])["revision"] != args["revision"]:
                        raise ValueError("작업 상태가 바뀌었습니다.")
                    return self.control("pause")
                result = self.manager.request(args["id"], args["revision"], cmd)
                if self.pending and self.pending[1]["id"] == args["id"]:
                    self.pending = None
                return result
        if cmd == "batch_stop":
            with self.lock:
                self.stop_batch = True
                if self.active and self.active[0] == "batch_run":
                    self.pause_requested = True
            return {"stop": True}
        with self.lock:
            return self._launch(cmd, args)


def server(manager, port=0):
    token = secrets.token_urlsafe(32)
    app = Desktop(manager)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, payload, mime="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            types = {"/": "text/html", "/lab.css": "text/css", "/lab.js": "text/javascript"}
            if self.headers.get("Host") != host or self.path not in types:
                return self.send(404, {})
            file = UI / (self.path[1:] or "index.html")
            self.send(200, file.read_bytes(), types[self.path])

        def do_POST(self):
            key = self.headers.get("X-Lab", "")
            if (any(len(self.headers.get_all(k, [])) != 1 for k in ("Host", "Origin", "X-Lab", "Content-Length"))
                    or self.headers.get_content_type() != "application/json"
                    or self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host
                    or self.path != "/api" or not key.isascii() or not secrets.compare_digest(key, token)):
                return self.send(403, {})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 256*1024:
                    return self.send(413, {})
                args = json.loads(self.rfile.read(n), object_pairs_hook=projects._unique)
                cmd = args.pop("cmd")
                if cmd == "exit":
                    app.finish(self.server)
                    return self.send(200, {"stopping": True})
                return self.send(200, app.call(cmd, args))
            except Exception as exc:
                message = str(exc)[:250] if isinstance(exc, ValueError) else "요청을 확인하세요."
                self.send(400, {"error": message})

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = "127.0.0.1:" + str(httpd.server_port)
    httpd.url = "http://" + host + "/#" + token
    httpd.session = app
    return httpd


def serve(manager, *, browser=True, tray=False):
    with server(manager) as httpd:
        if tray:
            from .tray import run
            return run(httpd, browser)
        if not browser or not webbrowser.open(httpd.url):
            print(httpd.url, flush=True)
        httpd.serve_forever(poll_interval=.2)
