"""Stable JSON responses for interactive shells and integration tests."""
import argparse
import json
from pathlib import Path
import sys

from . import projects
from .legacy import reconcile
from .runtime import TaskManager


def parse(args):
    parser = argparse.ArgumentParser(prog="argos_research_lab", description="ARGOS Lab 연구용 CLI")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--projects", type=Path, default=Path(__file__).resolve().parents[1] / "projects")
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("projects", help="프로젝트 목록과 검토용 지문")
    for name in ("env-status", "env-plan", "env-install"):
        env = commands.add_parser(name, help="전용 가상환경과 의존성 검토")
        env.add_argument("project")
        if name != "env-status":
            env.add_argument("--source", choices=("offline", "pypi"), default="offline")
        if name == "env-install":
            env.add_argument("--approve", required=True, help="검토한 env-plan의 approval 값")
    check = commands.add_parser("check", help="승인된 프로젝트로 임시 학습·복원·재생 검사")
    check.add_argument("project")
    check.add_argument("--recipe", type=Path)
    trust = commands.add_parser("trust", help="검토한 프로젝트 버전 승인")
    trust.add_argument("project")
    trust.add_argument("--digest", required=True)
    register = commands.add_parser("register", help="새 실험 등록 후 대기")
    register.add_argument("project")
    register.add_argument("--seed", type=int, default=42)
    register.add_argument("--epochs", type=int, default=20)
    register.add_argument("--cost-bps", type=int, default=10)
    register.add_argument("--budget", type=int, default=3)
    commands.add_parser("list", help="등록 이력 조회")
    for name in ("preview", "study", "portfolio"):
        task = commands.add_parser(name)
        task.add_argument("--recipe", type=Path)
        if name == "study":
            task.add_argument("--expected", help="미리보기의 조건 지문")
            task.add_argument("--pause-after", type=int)
            task.add_argument("--resume")
            task.add_argument("--revision", type=int)
        elif name == "portfolio":
            task.add_argument("id")
    commands.add_parser("datasets", help="저장한 자료와 한도 조회")
    commands.add_parser("device", help="전용 학습 환경 확인")
    ui = commands.add_parser("ui", help="로컬 연구 화면 열기")
    ui.add_argument("--datasets", action="store_true", help="데이터셋 관리 화면에서 시작")
    window = ui.add_mutually_exclusive_group()
    window.add_argument("--no-browser", action="store_true", help="콘솔에 로컬 주소만 출력")
    window.add_argument("--tray", action="store_true", help="Windows 알림 영역에서만 시작")
    window.add_argument("--no-tray", action="store_true", help="트레이 없이 브라우저 열기")
    feeds = commands.add_parser("feed", help="조회 계획과 저장 응답 대조")
    feeds.add_argument("query", type=Path)
    feeds.add_argument("--responses", type=Path)
    feeds.add_argument("--mode", choices=("temporary","cache","persistent"), default="temporary")
    batch = commands.add_parser("batch")
    batch.add_argument("action", choices=("plan", "run", "retry", "status", "compare", "list"))
    batch.add_argument("--recipes", type=Path, nargs="+")
    batch.add_argument("--seeds", type=int, nargs="+")
    batch.add_argument("--id")
    commands.add_parser("receipts", help="평가 구간 열람 이력")
    score = commands.add_parser("evaluate")
    score.add_argument("id")
    score.add_argument("--recipe", type=Path)
    score.add_argument("--mode", choices=("step", "score", "timing", "final", "reproduce"), default="score")
    score.add_argument("--step", type=int)
    score.add_argument("--snapshot", type=Path)
    score.add_argument("--receipt")
    score.add_argument("--new-period", action="store_true")
    walk = commands.add_parser("walk")
    walk.add_argument("--recipe", type=Path, required=True)
    walk.add_argument("--mode", choices=("rolling", "expanding"), default="rolling")
    for key in ("train-days", "validation-days", "test-days", "step-days"):
        walk.add_argument("--" + key, type=int, required=key != "step-days")
    commands.add_parser("import-limits", help="기존 저장 설정 사본 적용").add_argument("path", type=Path)
    limits = commands.add_parser("limits")
    limits.add_argument("--max-bytes", type=int, required=True)
    limits.add_argument("--free-bytes", type=int, required=True)
    limits.add_argument("--on-full", choices=("oldest", "stop"), required=True)
    protect = commands.add_parser("protect")
    protect.add_argument("id")
    protect.add_argument("value", choices=("on", "off"))
    for cmd in ("show", "history", "pause", "cancel", "run", "resume", "infer", "replay"):
        p = commands.add_parser(cmd)
        p.add_argument("id")
        if cmd in ("pause", "cancel", "run", "resume"):
            p.add_argument("--revision", type=int, required=True)
        if cmd in ("run", "resume"):
            p.add_argument("--pause-after", type=int, help="지정한 에폭까지 실행하고 저장")
        if cmd == "infer":
            p.add_argument("--step", type=int, required=True, help="시험 구간 판단 번호 0~15")
    commands.add_parser("compare", help="동일 조건 결과 대조").add_argument("ids", nargs="+")
    commands.add_parser("reconcile", help="기존 ARGOS의 저장본 검증 및 지문 대조").add_argument(
        "archives", type=Path, nargs="+")
    parsed = parser.parse_args(args)
    if parsed.workspace is None:
        try:
            parsed.workspace = Path.home() / ".argos-lab"
        except RuntimeError:
            parser.error("사용자 홈을 찾을 수 없습니다. --workspace로 작업 공간을 지정하세요.")
    return parsed


def dispatch(args):
    cmd = args.command
    if cmd == "projects":
        return projects.discover(args.projects)
    if cmd == "device":
        from .training import probe
        return probe()
    manager = TaskManager(args.workspace, args.projects)
    if cmd == "env-status":
        return manager.environments.status(projects.describe(manager.projects, args.project))
    if cmd == "env-plan":
        return manager.environments.plan(args.project, args.source)
    if cmd == "env-install":
        return manager.environments.install(args.project, args.source, args.approve)
    if cmd == "check":
        from .inspection import check
        from .study import load_recipe
        return check(manager, args.project, load_recipe(args.recipe) if args.recipe else None)
    if cmd == "ui":
        from .desktop import serve
        use_icon = args.tray or (sys.platform == "win32" and not args.no_browser and not args.no_tray)
        serve(manager, browser=not (args.no_browser or args.tray), tray=use_icon, datasets=args.datasets)
        return {"stopped": True}
    if cmd in ("feed", "batch"):
        from .study import Studies, load_recipe
        studies = Studies(manager)
        if cmd == "batch":
            from .batch import Batch
            batch = Batch(studies)
            if args.action == "plan":
                return batch.plan([load_recipe(r) for r in args.recipes or []], args.seeds or [])
            if args.action == "list":
                return batch.list()
            if args.action in ("run","retry"):
                return batch.run(args.id, retry_failed=args.action == "retry")
            if args.action == "compare":
                return batch.compare(args.id)
            return batch.status(args.id)
        from .feeds import plan, collect
        query = plan(**load_recipe(args.query), store=studies.store)
        if not args.responses:
            return query
        root = Path(__file__).resolve().parents[2]
        if not (root / "app/argos_lab_quotes.py").is_file():
            raise ValueError("응답 대조는 상위 ARGOS 소스판에서 실행하세요.")
        sys.path.insert(0, str(root))
        from app.argos_lab_quotes import fixture
        pages = json.loads(projects._read(args.responses, 128*1024*1024), object_pairs_hook=projects._unique)
        return collect(query, fixture(query["provider"], pages), store=studies.store, mode=args.mode)["report"]
    if cmd == "receipts":
        from .holdout import Holdouts
        return Holdouts(manager.workspace).list()
    if cmd in ("preview", "study", "portfolio", "datasets", "limits", "protect", "import-limits", "evaluate", "walk"):
        from .study import Studies, load_recipe, import_limits
        studies = Studies(manager)
        if cmd == "import-limits":
            return import_limits(studies.store, load_recipe(args.path))
        if cmd == "preview":
            return studies.preview(load_recipe(args.recipe))
        if cmd == "study":
            if (args.resume is None) != (args.revision is None):
                raise ValueError("재개 작업 ID와 수정 번호를 함께 입력하세요.")
            resume = (args.resume, args.revision) if args.resume else None
            return studies.execute(load_recipe(args.recipe), expected=args.expected, resume=resume,
                                   pause_after=args.pause_after)
        if cmd == "evaluate":
            from .inference import fixed
            snap = load_recipe(args.snapshot) if args.snapshot else None
            return fixed(studies, args.id, load_recipe(args.recipe), mode=args.mode, step=args.step,
                         snapshot=snap, receipt=args.receipt, new_period=args.new_period)
        if cmd == "walk":
            return studies.walk(load_recipe(args.recipe), train_days=args.train_days,
                                validation_days=args.validation_days, test_days=args.test_days,
                                mode=args.mode, step_days=args.step_days)
        if cmd == "portfolio":
            return studies.replay(args.id, load_recipe(args.recipe))
        if cmd == "protect":
            studies.store.protect(args.id, args.value == "on")
        if cmd == "limits":
            studies.store.configure(max_bytes=args.max_bytes, free_bytes=args.free_bytes, on_full=args.on_full)
        return studies.store.info()
    if cmd == "trust":
        return projects.trust(args.workspace, args.projects, args.project, args.digest)
    if cmd == "register":
        return manager.register(args.project, seed=args.seed, epochs=args.epochs,
                                cost_bps=args.cost_bps, budget=args.budget)
    if cmd == "reconcile":
        return reconcile(args.workspace, args.archives)
    if cmd == "list":
        return manager.registry.list()
    if cmd == "show":
        return manager.registry.get(args.id)
    if cmd == "history":
        return manager.registry.history(args.id)
    if cmd in ("pause", "cancel"):
        return manager.request(args.id, args.revision, cmd)
    if cmd in ("run", "resume"):
        return manager.run(args.id, args.revision, resume=cmd == "resume", pause_after=args.pause_after)
    if cmd == "compare":
        return manager.compare(args.ids)
    if cmd in ("infer", "replay"):
        return manager.evaluate(args.id, getattr(args, "step", None))
    raise ValueError("지원하지 않는 요청입니다.")


def main():
    args = parse(None)
    try:
        print(json.dumps(dispatch(args), allow_nan=False, sort_keys=True))
        return 0
    except (ValueError, OSError, TypeError, KeyError, RecursionError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "작업 경로와 저장본을 확인하세요."
        print(json.dumps({"error": message}), file=sys.stderr)
        return 1
