"""Stable JSON responses for interactive shells and integration tests."""
import argparse
import json
from pathlib import Path
import sys

from . import projects
from .legacy import reconcile
from .runtime import TaskManager


def parse(args):
    parser = argparse.ArgumentParser(prog="argos_research_lab", description="ARGOS Lab 합성 연구용 CLI")
    parser.add_argument("--workspace", type=Path, default=Path.home() / ".argos-lab")
    parser.add_argument("--projects", type=Path, default=Path(__file__).resolve().parents[1] / "projects")
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("projects", help="프로젝트 목록과 검토용 지문")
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
    return parser.parse_args(args)


def dispatch(args):
    cmd = args.command
    if cmd == "projects":
        return projects.discover(args.projects)
    manager = TaskManager(args.workspace, args.projects)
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
