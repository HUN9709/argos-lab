"""Point-in-time inputs and shared cash experiments. No dependency on a broker."""
from contextlib import contextmanager
from pathlib import Path
import json
import sys

from . import dataset, portfolio
from .artifacts import digest
from .projects import _read, _unique, describe
from .storage import Storage, canonical_rows


def load_recipe(path):
    if path is None:
        return {}
    value = json.loads(_read(Path(path), 256 * 1024).decode("utf-8-sig"), object_pairs_hook=_unique)
    if type(value) is not dict:
        raise ValueError("연구 설정은 JSON 객체여야 합니다.")
    return value


def _keys(value, allowed):
    if type(value) is not dict or set(value) - set(allowed):
        raise ValueError("연구 설정에 지원되지 않는 항목이 있습니다.")


def import_limits(store, settings):
    """Accept an explicitly supplied copy of ARGOS storage settings, never its DB."""
    cap, floor, action = (settings.get(k) for k in ("max_gb", "free_gb", "on_full"))
    if (type(cap) is not int or not 1 <= cap <= 5000 or type(floor) is not int
            or not 1 <= floor <= 1000 or action not in ("stop", "oldest", "warn")):
        raise ValueError("기존 한도 설정을 확인하세요.")
    store.configure(max_bytes=cap * 10**9, free_bytes=floor * 10**9,
                    on_full="oldest" if action == "oldest" else "stop")
    return store.info()


def _training(value):
    _keys(value, ("seed", "epochs"))
    params = {"seed": 42, "epochs": 5, **value}
    for key, lo, hi in (("seed", 0, 2**31 - 1), ("epochs", 1, 1000)):
        if type(params[key]) is not int or not lo <= params[key] <= hi:
            raise ValueError("시드와 학습 횟수를 확인하세요.")
    return params


@contextmanager
def data_source(store, source):
    kind = source.get("type", "synthetic")
    if kind == "saved":
        _keys(source, ("type", "id"))
        with store.open(source["id"]) as rows:
            yield rows, source["id"]
        return
    if kind == "synthetic":
        _keys(source, ("type", "symbols", "days", "market", "exchange", "start", "interval",
                       "mode", "calendar", "session"))
        options = {k: v for k, v in source.items() if k not in ("type", "mode")}
        rows = dataset.synthetic(**options)
    elif kind == "csv":
        _keys(source, ("type", "path", "mode"))
        rows = dataset.read_csv(Path(source["path"]))
    else:
        raise ValueError("합성, CSV 또는 저장한 자료를 선택하세요.")
    rows = canonical_rows(rows)
    mode = source.get("mode", "temporary")
    if mode not in ("temporary", "cache", "persistent"):
        raise ValueError("저장 방식을 확인하세요.")
    # Validate the data, preview and attempt budget before evicting any cache.
    yield rows, None


def summary_of(sim):
    return {k: v for k, v in sim["summary"].items() if type(v) in (int, float, bool)}


class Studies:
    def __init__(self, manager):
        self.manager = manager
        self.registry = manager.registry
        self.store = Storage(manager.workspace)

    @contextmanager
    def prepare(self, recipe, *, frozen=None, replay=False):
        from .compatibility import dimension_limit, effective_inputs

        _keys(recipe, ("source", "selection", "inputs", "account", "training", "budget", "project", "limits", "features"))
        source = recipe.get("source", {})
        if type(source) is not dict:
            raise ValueError("자료 유형을 확인하세요.")
        account = portfolio.normalize_config(recipe.get("account"))
        project = {"id": "shared_q", "version": "1.0.0"}
        if "project" in recipe:
            project = describe(self.manager.projects, recipe["project"])
            if project["schema"] != 2:
                raise ValueError("다종목 프로젝트가 필요합니다.")
        inputs = effective_inputs(project, recipe)
        if project.get("engine") == "torch":
            from .training import parameters
            params, limits, device = parameters(project, recipe.get("training", {}), recipe.get("limits", {}))
            from .projects import verified_sources
            files = verified_sources(self.manager.projects, project)
            device["project"] = self.manager.environments.resolve(project, files).lock
        else:
            params = _training(recipe.get("training", {}))
            limits, device = {}, {}
        with data_source(self.store, source) as (rows, ref):
            selection = dict(recipe.get("selection", {}))
            intraday = account["session_mode"] == "intraday"
            if selection.get("intraday", intraday) is not intraday:
                raise ValueError("계좌와 입력의 일중 청산 설정이 다릅니다.")
            selection["intraday"] = intraday
            if recipe.get("features"):
                from .features import build
                data = build(rows, selection, inputs, features=recipe["features"], frozen=frozen, replay=replay)
            else:
                data = dataset.build(rows, selection, inputs, frozen=frozen, replay=replay)
            if project.get("engine") == "torch":
                dimension_limit(data["summary"]["dimension"])
            spans = {}
            for name in ("train", "validation", "test"):
                frames = data.get(name, [])
                if frames:
                    spans[name] = {"start": frames[0]["ts"], "end": frames[-1]["ts"], "count": len(frames)}
            spec = dict(recipe="portfolio.v1", data=digest(rows), spans=spans, selection=selection,
                        inputs=inputs, account=account, training=params, preprocessing=digest(data["preprocessing"]),
                        project=project, market=data["summary"]["selection"]["market"], limits=limits,
                        features=data["summary"].get("features"),
                        benchmark=["cash", "hold", "rule", "all_hold"], scope="exploration",
                        environment={"python": sys.version.split()[0], "platform": sys.platform, "runtime": device,
                                     "engine": digest({p.name: p.read_text(encoding="utf-8") for p in
                                                       Path(__file__).parent.glob("*.py")})})
            @contextmanager
            def retain():
                mode = source.get("mode", "temporary")
                if ref or mode == "temporary":
                    yield ref
                else:
                    saved = self.store.save(rows, mode=mode)
                    with self.store.open(saved):
                        yield saved

            yield data, spec, retain

    def preview(self, recipe):
        with self.prepare(recipe) as (data, spec, _):
            return dict(conditions=spec, fingerprint=digest(spec), summary=data["summary"],
                        preview=dataset.preview(data, split="train", limit=80))

    def execute(self, recipe, *, expected=None, resume=None, pause_after=None, on_progress=None,
                on_registered=None, batch_once=False):
        from . import inference, training
        with self.manager._lease(), self.prepare(recipe) as (data, spec, retain):
            if expected is not None and digest(spec) != expected:
                raise ValueError("미리보기 이후 입력 자료 또는 실행 조건이 바뀌었습니다.")
            tensor = spec["project"].get("engine") == "torch"
            if training.priority():
                raise ValueError("장중 관찰 종료 후 다시 시도하세요.")
            if tensor:
                training.trusted(self.manager, spec)
            elif "project" in recipe or pause_after is not None or (resume and not batch_once):
                raise ValueError("전용 학습기와 재개 모드를 확인하세요.")
            if pause_after is not None and (type(pause_after) is not int
                    or not 0 < pause_after <= spec["training"]["epochs"]):
                raise ValueError("중지할 에폭을 확인하세요.")
            if resume:
                rid, revision = resume
                job = self.registry.get(rid)
                queued = batch_once and job["status"] == "queued"
                if ((not queued and job["status"] != "paused") or spec != job["spec"]
                        or type(revision) is not int or revision != job["revision"]):
                    raise ValueError("재개할 작업의 상태 또는 조건 불일치")
                if pause_after is not None and pause_after <= job["detail"]["done"]:
                    raise ValueError("이미 완료된 중지 경계입니다.")
                if not queued:
                    job = self.registry.transition(rid, revision, "queued")
            else:
                if batch_once:
                    for prior in reversed(self.registry.list()):
                        if prior["status"] == "succeeded" and prior["spec"] == spec:
                            self.manager.artifacts.load(prior, "policy")
                            return prior
                job = self.registry.register(spec, recipe.get("budget", 3))
                if on_registered:
                    on_registered(job)
            rid = job["id"]
            job = self.registry.transition(rid, job["revision"], "running")
            try:
                with retain() as ref:
                    frames = dataset.training_copy(data)
                    detail = {"saved": ref}
                    payload = dict(schema=1, preprocessing=data["preprocessing"])
                    params = {k: spec["training"][k] for k in ("seed", "epochs")}
                    if tensor:
                        trained = training.fit(self.manager, job, frames, pause_after, on_progress)
                        if trained is None:
                            return self.registry.get(rid)
                        payload["policy"] = trained["policy"]
                        detail.update(metrics=trained["metrics"], usage=trained["usage"],
                                      learned=digest(trained["policy"]))
                    payload["weights"] = portfolio.train_shared_q(frames, spec["account"], **params)
                    result = inference.validation(self.manager, spec, data["validation"], payload)
                payload["validation"] = digest(result)
                detail["validation"] = {k: summary_of(v) for k, v in result.items()}
                if tensor:
                    training.trusted(self.manager, spec)
                detail["policy"] = self.manager.artifacts.save(job, "policy", payload)
                current = self.registry.get(rid)
                if current["status"] != "running":
                    self.manager._fail(rid)
                    return self.registry.get(rid)
                final = self.registry.transition(rid, job["revision"], "succeeded", detail=detail)
                self.manager.artifacts.discard(job, "checkpoint")
                return final
            except BaseException:
                self.manager._fail(rid)
                raise

    def replay(self, rid, recipe):
        from .inference import validation
        with self.manager._lease():
            job = self.registry.get(rid)
            if job["status"] != "succeeded" or job["spec"]["recipe"] != "portfolio.v1":
                raise ValueError("완료된 다종목 실험을 선택하세요.")
            saved = self.manager.artifacts.load(job, "policy")
            with self.prepare(recipe, frozen=saved["preprocessing"], replay=True) as (data, spec, _):
                if spec != job["spec"]:
                    raise ValueError("등록한 자료와 설정이 필요합니다.")
                replay = validation(self.manager, spec, data["validation"], saved)
                if digest(replay) != saved["validation"]:
                    raise ValueError("저장 당시의 원장과 일치하지 않습니다.")
                return replay

    def walk(self, recipe, **options):
        from . import walkforward
        from .inference import fixed
        with data_source(self.store, recipe.get("source", {})) as (rows, _):
            selections = walkforward.windows(rows, recipe.get("selection", {}), **options)
        reports, ids = [], []
        for selection in selections:
            current = {**recipe, "selection": selection}
            job = self.execute(current)
            ids.append(job["id"])
            reports.append(fixed(self, job["id"], current, mode="walk")["metrics"])
        return dict(ids=ids, aggregate=walkforward.aggregate(reports), reports=reports)
