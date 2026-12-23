"""Account-free LAB-01/02 task manager shared by CLI and future front ends."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys

from . import __version__, projects
from .artifacts import Artifacts, digest
from .environments import Environments
from .learning import dataset_info
from .lease import research_lease, ResearchBusy
from .registry import Registry, RegistryError
from .runner import invoke


def _spec(project, seed, epochs, cost_bps):
    for value, low, high in ((seed, 0, 2147483647), (epochs, 1, 1000), (cost_bps, 0, 500)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("시드, 학습 횟수, 편도 비용을 확인하세요.")
    code = {p.name: sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")}
    return dict(recipe="synthetic-q.v1", project=project, dataset=dataset_info(),
                benchmark="same-candidate-next-open-hold", hypothesis="entry-exit-timing",
                seed=seed, epochs=epochs, cost_bps=cost_bps,
                environment=dict(lab=__version__, core=digest(code), python=sys.version.split()[0],
                                 implementation=sys.implementation.name, platform=sys.platform, device="cpu"))


class TaskManager:
    def __init__(self, workspace, project_root, *, environments=None):
        self.workspace = Path(workspace).absolute()
        self.projects = Path(project_root).absolute()
        self.environments = environments or Environments(self.workspace, self.projects)
        self.registry = Registry(self.workspace)
        self.artifacts = Artifacts(self.workspace)
        # An active owner must never be mistaken for a crashed worker by another CLI.
        try:
            with self._lease():
                self.registry.recover()
        except ResearchBusy:
            pass

    @contextmanager
    def _lease(self):
        # The workspace may be opened by two shells with different temp directories.
        with research_lease(), research_lease(self.workspace / "worker.lock"):
            yield

    def register(self, project_id, *, seed=42, epochs=20, cost_bps=10, budget=3):
        project = projects.require_trusted(self.workspace, self.projects, project_id)
        if project["schema"] != 1:
            raise ValueError("다종목 프로젝트에는 study 명령을 사용하세요.")
        spec = _spec(project, seed, epochs, cost_bps)
        files = projects.verified_sources(self.projects, project)
        spec["environment"]["project"] = self.environments.resolve(project, files).lock
        return self.registry.register(spec, budget)

    def _sources(self, run):
        spec = run["spec"]
        project = projects.require_trusted(self.workspace, self.projects, spec["project"]["id"])
        expected = _spec(project, spec["seed"], spec["epochs"], spec["cost_bps"])
        files = projects.verified_sources(self.projects, project)
        expected["environment"]["project"] = self.environments.resolve(project, files).lock
        if spec != expected:
            raise ValueError("등록 후 코드, 데이터 또는 실행 환경이 바뀌었습니다.")
        return files

    def _invoke(self, files, request, spec, progress=None):
        worker = self.environments.resolve(spec["project"], files, launch=True)
        if worker.lock != spec["environment"]["project"]:
            raise ValueError("등록된 프로젝트 환경과 다릅니다.")
        return invoke(files, request, progress, environment=worker)

    def request(self, rid, revision, action):
        job = self.registry.get(rid)
        if action == "cancel":
            state = "cancelled" if job["status"] in ("queued", "paused") else "cancel_requested"
        elif action == "pause":
            state = "pause_requested"
        else:
            raise ValueError("알 수 없는 요청입니다.")
        result = self.registry.transition(rid, revision, state)
        if state == "cancelled" and "checkpoint" in result["detail"]:
            self.artifacts.discard(result, "checkpoint")
        return result

    def run(self, rid, revision, *, resume=False, pause_after=None):
        with self._lease():
            self.registry.recover()
            job = self.registry.get(rid)
            if (type(revision) is not int or revision != job["revision"]
                    or job["status"] != ("paused" if resume else "queued")):
                raise RegistryError("실행 상태 또는 수정 번호를 다시 확인하세요.")
            start = job["detail"].get("done", 0)
            if pause_after is not None and (type(pause_after) is not int or
                                           not start < pause_after <= job["spec"]["epochs"]):
                raise ValueError("일시정지 시점을 확인하세요.")
            if resume:
                job = self.registry.transition(rid, revision, "queued")
            job = self.registry.transition(rid, job["revision"], "running")
            try:
                return self._train(job, pause_after)
            except BaseException:
                self._fail(rid)
                raise

    def _fail(self, rid):
        # Re-read if a concurrent pause or cancellation wins the revision race.
        for _ in range(3):
            job = self.registry.get(rid)
            if job["status"] not in ("running", "pause_requested", "cancel_requested"):
                return
            status = "cancelled" if job["status"] == "cancel_requested" else "failed"
            try:
                self.registry.transition(rid, job["revision"], status, detail={"reason": "worker_or_input"})
            except RegistryError:
                continue
            for kind in ("checkpoint", "policy"):
                self.artifacts.discard(job, kind)
            return
        raise RegistryError("작업 종료 이력을 확인하세요.")

    def _train(self, job, pause_after):
        rid, spec = job["id"], job["spec"]
        files = self._sources(job)
        saved = self.artifacts.load(job, "checkpoint") if "checkpoint" in job["detail"] else None
        completed = saved["done"] if saved else 0

        def progress(done, total):
            nonlocal completed
            if type(done) is not int or done != completed + 1 or total != spec["epochs"] or done > total:
                raise ValueError("학습 진행 순서가 올바르지 않습니다.")
            completed = done
            current = self.registry.get(rid)
            if done == pause_after and current["status"] == "running":
                try:
                    self.request(rid, current["revision"], "pause")
                except RegistryError:
                    if self.registry.get(rid)["status"] == "running":
                        raise
                return False
            return current["status"] == "running"

        request = dict(project=spec["project"], cost_bps=spec["cost_bps"])
        output = self._invoke(files, dict(request, mode="train", seed=spec["seed"], epochs=spec["epochs"],
                                          resume=saved), spec, progress)
        if "training" in output:
            training = output["training"]
            if completed != spec["epochs"]:
                raise ValueError("등록한 학습을 완료하지 못했습니다.")
            # Check against a clean process with no training instance or mutable memory.
            replay = self._invoke(files, dict(request, mode="replay", weights=training["weights"]), spec)
            if digest(replay) != digest(output["evaluation"]):
                raise ValueError("독립 재생 결과가 학습 직후의 판단과 다릅니다.")
            self._sources(job)
        for _ in range(3):
            current = self.registry.get(rid)
            status = current["status"]
            if status == "cancel_requested":
                end, detail = "cancelled", {"done": completed}
            elif status == "pause_requested":
                snapshot = output["checkpoint"]
                if not snapshot or snapshot["done"] != completed:
                    raise ValueError("복원 가능한 경계가 없습니다.")
                end = "paused"
                detail = dict(done=completed, checkpoint=self.artifacts.save(job, "checkpoint", snapshot))
            elif status == "running" and "training" in output:
                payload = dict(weights=training["weights"], replay=digest(replay),
                               decisions=[digest(d) for d in replay["decisions"]])
                end = "succeeded"
                detail = dict(done=completed, policy=self.artifacts.save(job, "policy", payload),
                              metrics=training["metrics"], initial=digest(training["initial_weights"]),
                              learned=digest(training["weights"]), replay=payload["replay"],
                              excess_pct=replay["excess_pct"])
            else:
                raise RegistryError("학습 완료 상태를 확인하세요.")
            try:
                result = self.registry.transition(rid, current["revision"], end, detail=detail)
            except RegistryError:
                if self.registry.get(rid)["revision"] == current["revision"]:
                    raise
                continue
            if end != "paused":
                self.artifacts.discard(job, "checkpoint")
            if end != "succeeded":
                self.artifacts.discard(job, "policy")
            return result
        raise RegistryError("완료 요청 충돌")

    def _evaluate(self, job, step):
        if job["status"] != "succeeded":
            raise ValueError("완료된 실험만 추론할 수 있습니다.")
        files = self._sources(job)
        policy = self.artifacts.load(job, "policy")
        spec = job["spec"]
        request = dict(project=spec["project"], weights=policy["weights"], cost_bps=spec["cost_bps"])
        if step is None:
            result = self._invoke(files, dict(request, mode="replay"), spec)
            expected = policy["replay"]
        else:
            if type(step) is not int or not 0 <= step < len(policy["decisions"]):
                raise ValueError("단건 판단 시점을 확인하세요.")
            result = self._invoke(files, dict(request, mode="infer", step=step), spec)
            expected = policy["decisions"][step]
        if digest(result) != expected:
            raise ValueError("저장 당시와 판단이 다릅니다.")
        return result

    def evaluate(self, rid, step=None):
        with self._lease():
            return self._evaluate(self.registry.get(rid), step)

    def compare(self, ids):
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("서로 다른 실행 ID가 두 개 이상 필요합니다.")
        with self._lease():
            jobs = [self.registry.get(rid) for rid in ids]
            conditions = []
            for job in jobs:
                spec = job["spec"]
                condition = {k: v for k, v in spec.items() if k != "project"}
                # Each policy's own library lock is verified by _evaluate.
                condition["environment"] = {k: v for k, v in spec["environment"].items() if k != "project"}
                conditions.append(condition)
            if any(c != conditions[0] for c in conditions):
                raise ValueError("프로젝트 이외의 실험 조건이 다릅니다.")
            rows = []
            baseline = None
            for job in jobs:
                result = self._evaluate(job, None)
                if baseline is not None and baseline != result["baseline"]:
                    raise ValueError("대조군이 다릅니다.")
                baseline = result["baseline"]
                rows.append(dict(id=job["id"], project=job["spec"]["project"]["id"],
                                 policy=result["policy"], excess_pct=result["excess_pct"]))
            return dict(baseline=baseline, results=rows)
