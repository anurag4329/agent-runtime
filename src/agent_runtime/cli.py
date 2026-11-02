"""agent: validate the seeded bugs, run the agent on one task, or benchmark it on many."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from .agent import Agent, load, save
from .evaluate import summarize, trajectory_metrics
from .llm import OpenAIChat
from .memory import FixMemory
from .sandbox import DockerSandbox, LocalSandbox, Sandbox
from .tasks import load_tasks, materialise
from .tools import Workspace

PROJECT = "bench/project"
BUGS = "bench/bugs.yaml"


def _sandbox(kind: str) -> Sandbox:
    return DockerSandbox() if kind == "docker" else LocalSandbox()


def cmd_check(args: argparse.Namespace) -> int:
    """The clean project passes; every bug applies cleanly and breaks at least one test."""
    sandbox = _sandbox(args.sandbox)
    clean = materialise(args.project, None)
    base = sandbox.run_tests(clean)
    shutil.rmtree(clean)
    print(f"clean project: {base.passed} passed, {base.failed} failed")
    ok = base.ok
    for task in load_tasks(args.bugs):
        root = materialise(args.project, task)
        run = sandbox.run_tests(root)
        shutil.rmtree(root)
        good = run.failed > 0
        ok &= good
        print(f"  {task.id:<26} {'breaks' if good else 'DOES NOT BREAK'} {run.failed} test(s)")
    return 0 if ok else 1


def _run_one(task, args, memory: FixMemory | None):
    root = materialise(args.project, task)
    ws = Workspace(root, _sandbox(args.sandbox))
    model = OpenAIChat(args.model, os.environ.get("LLM_BASE_URL", args.base_url))
    traj = Agent(model, max_steps=args.max_steps, memory=memory).run(task.id, task.issue, ws)
    if not args.keep:
        shutil.rmtree(root)
    return traj


def cmd_run(args: argparse.Namespace) -> int:
    task = next(t for t in load_tasks(args.bugs) if t.id == args.task)
    traj = _run_one(task, args, FixMemory(args.memory) if args.memory else None)
    for s in traj.steps:
        label = s.tool or s.kind
        print(f"[{s.n:2d}] {label:<16} {json.dumps(s.arguments)[:90] if s.arguments else ''}")
        print("     " + s.result[:200].replace("\n", "\n     "))
    print(json.dumps(trajectory_metrics(traj, task), indent=2))
    return 0 if traj.success else 1


def cmd_bench(args: argparse.Namespace) -> int:
    """Run tasks and save one trajectory each. Tasks that already have a trajectory in the
    output directory are skipped, so a long benchmark can run in batches; the summary always
    covers every trajectory in the directory."""
    all_tasks = load_tasks(args.bugs)
    tasks = [t for t in all_tasks if not args.tasks or t.id in args.tasks.split(",")]
    memory = FixMemory(args.memory) if args.memory else None
    out = Path(args.out) / (args.name or args.model.replace(":", "_"))
    for task in tasks:
        path = out / "trajectories" / f"{task.id}.json"
        if path.exists():
            print(f"{task.id}: already done, skipping", file=sys.stderr)
            continue
        print(f"{task.id} ...", end=" ", flush=True, file=sys.stderr)
        traj = _run_one(task, args, memory)
        save(traj, out / "trajectories")
        m = trajectory_metrics(traj, task)
        trace_note = f", trace {traj.trace_id}" if traj.trace_id else ""
        print(f"{m['outcome']} ({m['actions']} actions, {m['seconds']}s{trace_note})", file=sys.stderr)
    rows = [trajectory_metrics(load(p), t) for t in all_tasks if (p := out / "trajectories" / f"{t.id}.json").exists()]
    summary = {"model": args.model, "sandbox": args.sandbox, "max_steps": args.max_steps, **summarize(rows)}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "tasks": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent", description=__doc__)
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--bugs", default=BUGS)
    p.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="validate the seeded bugs").set_defaults(fn=cmd_check)
    for name, fn in (("run", cmd_run), ("bench", cmd_bench)):
        sp = sub.add_parser(name)
        if name == "run":
            sp.add_argument("task")
        else:
            sp.add_argument("--tasks", help="comma-separated task ids (default: all)")
            sp.add_argument("--out", default="results")
            sp.add_argument("--name", help="results subdirectory (default: the model name)")
        sp.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5:14b-instruct"))
        sp.add_argument("--base-url", default="http://localhost:11434/v1")
        sp.add_argument("--max-steps", type=int, default=20)
        sp.add_argument("--memory", help="path to a fix-memory JSON file (enables memory)")
        sp.add_argument("--keep", action="store_true", help="keep the workspace directory")
        sp.set_defaults(fn=fn)
    args = p.parse_args(argv)
    from .telemetry import configure

    if configure("agent-runtime") is not None:
        print(f"tracing to {os.environ['OTEL_EXPORTER_OTLP_ENDPOINT']}", file=sys.stderr)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
