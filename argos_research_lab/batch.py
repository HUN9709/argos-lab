"""LAB-08. Durable plans over the existing local Studies runner and registry."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .artifacts import digest, encode
from .lease import ResearchBusy, research_lease
from .projects import _check_path, _read, _unique


_MAX_BYTES = 8 * 1024 * 1024
_RETRY = {"failed", "cancelled"}
_SOURCES = {
    "synthetic": {"type", "symbols", "days", "market", "exchange", "start", "interval",
                  "mode", "calendar", "session"},
    "csv": {"type", "path", "mode"},
    "saved": {"type", "id"},
}


def _require(condition, message="일괄 실험의 항목이나 설정을 확인하세요."):
    if not condition:
        raise ValueError(message)


def _local_path(path):
    _require(type(path) is str and path and not path.startswith(("//", "\\\\")) and "://" not in path)
    return str(Path(path).absolute())


def _recipe(recipe, seed):
    """Only replayable local source descriptors, never provider requests or rows."""
    _require(type(recipe) is dict and type(recipe.get("training", {})) is dict)
    out = deepcopy(recipe)
    source = out.get("source", {})
    _require(type(source) is dict)
    kind = source.get("type", "synthetic")
    _require(type(kind) is str and kind in _SOURCES and not source.keys() - _SOURCES[kind],
             "일괄 실험에는 합성, 로컬 CSV, 저장한 자료만 사용할 수 있습니다.")
    if kind == "csv":
        source["path"] = _local_path(source.get("path"))
    if "features" in out:
        out["features"] = _local_path(out["features"])
    _require(type(seed) is int and 0 <= seed < 2**31, "시드 범위를 확인하세요.")
    out.setdefault("training", {})["seed"] = seed
    budget = out.get("budget", 3)
    _require(type(budget) is int and budget > 0, "시도 예산은 양의 정수여야 합니다.")
    return out


def _differences(left, right, name=""):
    """Report specific conflicting fields without copying their contents."""
    if type(left) is dict and type(right) is dict:
        result = set()
        for key in left.keys() | right.keys():
            path = f"{name}.{key}" if name else key
            if key in left and key in right:
                result.update(_differences(left[key], right[key], path))
            else:
                result.add(path)
        return result
    return set() if digest(left) == digest(right) else {name}


def _conditions(job):
    result = deepcopy(job["spec"])
    del result["project"]
    del result["training"]["seed"]
    # Project-specific wheels may differ. Keep the shared interpreter and
    # framework comparable. fixed() still validates each complete lock.
    runtime = result.get("environment", {}).get("runtime", {})
    if "project" in runtime:
        runtime["project"] = {k: runtime["project"][k] for k in ("python", "framework")}
    return result


class Batch:
    """One workspace-wide batch writer. Training remains subject to TaskManager leases."""

    def __init__(self, studies):
        self.studies = studies
        self.registry = studies.registry
        self.root = studies.manager.workspace / "batches"
        _check_path(self.root, directory=True, create=True)

    def _path(self, bid):
        _require(type(bid) is str and re.fullmatch("[0-9a-f]{32}", bid), "일괄 실험 ID 오류")
        _check_path(self.root, directory=True)
        return self.root / (bid + ".json")

    def _write(self, plan):
        path = self._path(plan["id"])
        data = encode({"plan": plan, "sha256": digest(plan)})
        _require(len(data) <= _MAX_BYTES, "일괄 실험의 항목 수를 줄이세요.")
        if path.exists() or path.is_symlink():
            _check_path(path, directory=False)
        with NamedTemporaryFile(dir=self.root, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(tmp, path)
            finally:
                stream.close()
                tmp.unlink(missing_ok=True)

    def _read(self, bid):
        path = self._path(bid)
        record = json.loads(_read(path, _MAX_BYTES), object_pairs_hook=_unique)
        plan = record.get("plan") if type(record) is dict else None
        _require(type(plan) is dict and plan.get("id") == bid and plan.get("schema") == 1
                 and digest(plan) == record.get("sha256"), "일괄 실험 기록이 손상됐습니다.")
        return plan

    def _refresh(self, plan):
        """Registry wins even if the process exited after training but before plan publication."""
        runs = defaultdict(list)
        for job in self.registry.list():
            runs[digest(job["spec"])].append(job)
        for item in plan["items"]:
            jobs = runs[item["fingerprint"]]
            if jobs:
                _require(jobs[0]["budget"] == item["budget"], "등록된 시도 예산을 변경할 수 없습니다.")
            ids = [j["id"] for j in jobs]
            _require(set(item.get("run_ids", [])) <= set(ids), "등록된 실험 이력이 없어졌습니다.")
            # Never select the best-looking seed/attempt or repeat an exact success.
            chosen = next((j for j in jobs if j["status"] == "succeeded"), jobs[-1] if jobs else None)
            item.update(attempts=len(ids), run_ids=ids, remaining_budget=item["budget"] - len(ids),
                        run_id=chosen["id"] if chosen else None)
            if chosen:
                item["status"] = chosen["status"]
                if item["status"] == "succeeded":
                    item.pop("error", None)
                    metrics = chosen["detail"]["validation"][item["project"]]
                    item["cost"]["validation"] = sum(metrics[k] for k in ("fees", "taxes", "slippage"))
            elif not item.get("error"):
                item["status"] = "planned"
            item["can_resume"] = item["status"] in ("paused", "queued")
            item["can_retry"] = item["status"] in _RETRY and item["remaining_budget"] > 0
            item["exhausted"] = item["remaining_budget"] == 0 and item["status"] in _RETRY
        return plan

    @staticmethod
    def _view(plan):
        items = deepcopy(plan["items"])
        counts = Counter(i["status"] for i in items)
        return dict(id=plan["id"], count=len(items), completed=counts["succeeded"], counts=dict(counts),
                    remaining_budget=sum(i["remaining_budget"] for i in items),
                    can_resume=any(i["status"] == "planned" or i["can_resume"] for i in items),
                    api_calls=0, items=items)

    def plan(self, recipes, seeds):
        _require(isinstance(recipes, (list, tuple)) and recipes
                 and isinstance(seeds, (list, tuple)) and seeds)
        _require(len(recipes) * len(seeds) <= 1000, "한 번에 최대 1000개의 실험을 등록하세요.")
        _require(all(type(seed) is int and 0 <= seed < 2**31 for seed in seeds)
                 and len(set(seeds)) == len(seeds), "시드 중복 또는 범위 오류")
        plan = dict(schema=1, id=uuid4().hex, recipes=[], items=[])
        seen = set()
        for index, recipe in enumerate(recipes):
            local = _recipe(recipe, seeds[0])
            # All seeds use the same immutable data and preprocessing. Never save
            # the preview's raw samples, derived features or per-bar timestamps.
            conditions = self.studies.preview(local)["conditions"]
            plan["recipes"].append(local)
            for seed in seeds:
                spec = {**conditions, "training": {**conditions["training"], "seed": seed}}
                fingerprint = digest(spec)
                _require(fingerprint not in seen, "동일한 실험 조건과 시드가 중복됐습니다.")
                seen.add(fingerprint)
                account = spec["account"]
                cost = {k: account[k] for k in ("fee_bps", "tax_bps", "slip_bps")}
                cost.update(round_trip_bps=2*(cost["fee_bps"] + cost["slip_bps"]) + cost["tax_bps"],
                            api_calls=0, validation=None)
                plan["items"].append(dict(index=len(plan["items"]), recipe_index=index,
                                          seed=seed, project=spec["project"]["id"],
                                          fingerprint=fingerprint, budget=local.get("budget", 3),
                                          cost=cost, epochs=spec["training"]["epochs"]))
        self._refresh(plan)
        self._write(plan)
        return self._view(plan)

    def status(self, batch_id):
        return self._view(self._refresh(self._read(batch_id)))

    def list(self):
        return [self.status(p.stem) for p in sorted(self.root.glob("*.json"))]

    def run(self, batch_id, *, on_progress=None, retry_failed=False):
        _require(type(retry_failed) is bool and (on_progress is None or callable(on_progress)))
        with research_lease(self.root / "writer.lock"):
            plan = self._refresh(self._read(batch_id))
            for item in plan["items"]:
                if not (item["status"] == "planned" or item["can_resume"]
                        or retry_failed and item["can_retry"]):
                    continue
                recipe = _recipe(plan["recipes"][item["recipe_index"]], item["seed"])
                resume = None
                if item["can_resume"]:
                    prior = self.registry.get(item["run_id"])
                    resume = (prior["id"], prior["revision"])
                item.pop("error", None)

                def registered(job):
                    item.update(status=job["status"], run_id=job["id"])
                    item["run_ids"].append(job["id"])
                    self._write(plan)

                try:
                    self.studies.execute(recipe, expected=item["fingerprint"], resume=resume,
                                         on_registered=registered, batch_once=True)
                except ResearchBusy:
                    # Another process owns the trainer. Keep the item available.
                    break
                except Exception:
                    # Registry contains the attempt if admission succeeded. Do
                    # not persist exception text, credentials or local paths.
                    item.update(status="failed", error="execution_or_conditions")
                finally:
                    self._refresh(plan)
                    self._write(plan)
                finished = sum(i["status"] in ("failed", "cancelled", "succeeded") for i in plan["items"])
                if on_progress and on_progress(finished, len(plan["items"]), deepcopy(item)) is False:
                    break
                if item["can_resume"]:
                    break
            return self._view(plan)

    def compare(self, batch_id, indices=None):
        """Re-evaluate only the validation period. Never consume a final holdout."""
        from .inference import fixed

        plan = self._refresh(self._read(batch_id))
        items = plan["items"]
        if indices is not None:
            _require(isinstance(indices, (list, tuple)) and indices
                     and all(type(i) is int and 0 <= i < len(items) for i in indices)
                     and len(set(indices)) == len(indices))
            items = [items[i] for i in indices]
        differences = set()
        seeds = defaultdict(set)
        common = None
        rows = []
        for item in items:
            keys = ("index", "recipe_index", "seed", "project", "run_id", "status")
            rows.append({k: item[k] for k in keys})
            seeds[item["recipe_index"]].add(item["seed"])
            if item["status"] != "succeeded":
                differences.add("status")
                continue
            conditions = _conditions(self.registry.get(item["run_id"]))
            if common is None:
                common = conditions
            else:
                differences.update(_differences(common, conditions))
        if len({frozenset(s) for s in seeds.values()}) != 1:
            differences.add("training.seed")
        if len(items) < 2:
            differences.add("count")
        if not differences:
            baselines = set()
            for row in rows:
                recipe = _recipe(plan["recipes"][row["recipe_index"]], row["seed"])
                report = fixed(self.studies, row["run_id"], recipe, mode="score")["metrics"]
                baselines.add(report["comparison_id"])
                for key in ("return_pct", "baseline_pct", "excess_pct", "max_drawdown_pct", "sharpe"):
                    row[key] = report[key]
            baseline = rows[0]["baseline_pct"]
            if len(baselines) != 1 or any(not math.isclose(row["baseline_pct"], baseline, abs_tol=1e-9)
                                          for row in rows):
                differences.add("baseline")
        ranking = []
        if not differences:
            for idx in seeds:
                group = [r for r in rows if r["recipe_index"] == idx]
                ranking.append(dict(recipe_index=idx, project=group[0]["project"], seeds=sorted(seeds[idx]),
                                    excess_pct=fmean(r["excess_pct"] for r in group),
                                    return_pct=fmean(r["return_pct"] for r in group)))
            ranking.sort(key=lambda r: (-r["excess_pct"], r["recipe_index"]))
        return dict(id=batch_id, comparable=not differences, differences=sorted(differences),
                    rows=rows, ranking=ranking, period="validation", scope="exploration")
