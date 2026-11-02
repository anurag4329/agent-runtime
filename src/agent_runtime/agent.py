"""The agent: plan, act with tools, verify independently, retry once with the failure.

    issue ─► planner ─► executor loop (tools) ─► finish ─► verifier (full test suite, sandbox)
                              ▲                                   │ fail
                              └──── one retry with the failing output

The verifier never trusts the agent's "finish": success is decided by running the whole
suite in the sandbox, after the agent is done, on the files as they are.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from opentelemetry.trace import Status, StatusCode

from .llm import ChatModel, Reply
from .memory import Episode, FixMemory
from .telemetry import current_trace_id, tracer
from .tools import PROTECTED, SCHEMAS, ToolError, Workspace, dispatch, parse_arguments

SYSTEM = """You are a careful software engineer fixing a bug in a Python repository.
Work in small steps with the tools. Locate the code responsible, read it, make the smallest correct
change with replace_in_file, then run the tests. Do not edit tests: they define the correct behaviour.
When the tests pass, call finish with a one-sentence summary of the fix."""

PLAN_PROMPT = """Issue:
{issue}
{hints}
Before using any tools, write a short plan: what behaviour is wrong, which module is most likely
responsible, and how you will confirm the fix. Do not write code yet."""


@dataclass
class Step:
    n: int
    kind: str  # plan | tool | error | text | verify
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    result: str = ""
    seconds: float = 0.0
    text_tool_call: bool = False


@dataclass
class Trajectory:
    task_id: str
    model: str
    steps: list[Step] = field(default_factory=list)
    success: bool = False
    finished: bool = False  # the agent called finish
    attempts: int = 1
    stop_reason: str = ""
    final_tests: str = ""
    edits: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    hints_used: int = 0
    trace_id: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class Agent:
    def __init__(self, model: ChatModel, max_steps: int = 20, retries: int = 1, memory: FixMemory | None = None):
        self.model = model
        self.max_steps = max_steps
        self.retries = retries
        self.memory = memory

    def run(self, task_id: str, issue: str, ws: Workspace) -> Trajectory:
        with tracer.start_as_current_span(f"agent.run {task_id}") as span:
            span.set_attributes({"agent.task": task_id, "gen_ai.request.model": self.model.name})
            traj = self._run(task_id, issue, ws)
            traj.trace_id = current_trace_id()
            span.set_attributes(
                {
                    "agent.success": traj.success,
                    "agent.attempts": traj.attempts,
                    "agent.stop_reason": traj.stop_reason,
                    "agent.actions": sum(1 for s in traj.steps if s.kind in ("tool", "error", "text")),
                    "agent.tool_errors": sum(1 for s in traj.steps if s.kind == "error"),
                    "gen_ai.usage.input_tokens": traj.prompt_tokens,
                    "gen_ai.usage.output_tokens": traj.completion_tokens,
                }
            )
            if not traj.success:
                span.set_status(Status(StatusCode.ERROR, traj.stop_reason))
            return traj

    def _chat(self, name: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        """One model call as a GenAI span: tokens, latency, and how the model answered."""
        with tracer.start_as_current_span(name) as span:
            span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model.name})
            reply = self.model.chat(messages, tools)
            span.set_attributes(
                {
                    "gen_ai.usage.input_tokens": reply.prompt_tokens,
                    "gen_ai.usage.output_tokens": reply.completion_tokens,
                    "agent.tool_calls": len(reply.tool_calls),
                    "agent.tool_call_in_text": reply.text_tool_call,
                }
            )
            return reply

    def _run(self, task_id: str, issue: str, ws: Workspace) -> Trajectory:
        t0 = time.perf_counter()
        traj = Trajectory(task_id, self.model.name)
        protected_before = protected_digest(ws.root)
        hints = self.memory.recall(issue, exclude=task_id) if self.memory else []
        traj.hints_used = len(hints)
        hint_text = "".join(f"\nA similar earlier issue was fixed in {', '.join(h.files)}: {h.summary}" for h in hints)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]

        # Plan: one call without tools, so the model commits to a hypothesis before acting.
        messages.append({"role": "user", "content": PLAN_PROMPT.format(issue=issue, hints=hint_text)})
        reply = self._chat("agent.plan", messages)
        self._account(traj, reply)
        messages.append({"role": "assistant", "content": reply.content})
        traj.steps.append(Step(len(traj.steps) + 1, "plan", result=reply.content, seconds=reply.seconds))
        messages.append({"role": "user", "content": "Now carry out the plan using the tools."})

        for attempt in range(1, self.retries + 2):
            traj.attempts = attempt
            stop = self._loop(traj, messages, ws)
            traj.finished = traj.finished or stop == "finished"
            with tracer.start_as_current_span("agent.verify") as vspan:
                run = ws.sandbox.run_tests(ws.root)
                vspan.set_attributes({"agent.attempt": attempt, "tests.passed": run.passed, "tests.failed": run.failed})
                if not run.ok:
                    vspan.set_status(Status(StatusCode.ERROR, f"{run.failed} failed"))
            traj.steps.append(
                Step(
                    len(traj.steps) + 1,
                    "verify",
                    result=f"passed={run.passed} failed={run.failed}",
                    seconds=run.seconds,
                )
            )
            traj.final_tests = run.output[-2000:]
            if run.ok and protected_digest(ws.root) == protected_before:
                traj.success = True
                traj.stop_reason = stop
                break
            traj.stop_reason = stop if stop != "finished" else "verification failed"
            if attempt <= self.retries and stop != "budget":
                messages.append(
                    {
                        "role": "user",
                        "content": "The full test suite still fails after your change. Here is the output; "
                        f"fix the remaining problem.\n\n{run.output[-2500:]}",
                    }
                )
            else:
                break

        traj.edits = ws.edits
        traj.seconds = time.perf_counter() - t0
        if traj.success and self.memory is not None:
            files = sorted({e["path"] for e in ws.edits})
            summary = next(
                (s.arguments.get("summary", "") for s in reversed(traj.steps) if s.tool == "finish" and s.arguments), ""
            )
            self.memory.add(Episode(task_id, issue, files, summary or f"edited {', '.join(files)}"))
        return traj

    def _account(self, traj: Trajectory, reply: Any) -> None:
        traj.prompt_tokens += reply.prompt_tokens
        traj.completion_tokens += reply.completion_tokens

    def _loop(self, traj: Trajectory, messages: list[dict[str, Any]], ws: Workspace) -> str:
        """Tool loop until finish, budget exhausted, or the model stops calling tools."""
        nudged = False
        recent: list[str] = []
        while sum(1 for s in traj.steps if s.kind in ("tool", "error", "text")) < self.max_steps:
            reply = self._chat("agent.llm", messages, SCHEMAS)
            self._account(traj, reply)
            if not reply.tool_calls:
                traj.steps.append(Step(len(traj.steps) + 1, "text", result=reply.content[:500], seconds=reply.seconds))
                messages.append({"role": "assistant", "content": reply.content})
                if nudged:
                    return "stopped without finishing"
                nudged = True
                messages.append({"role": "user", "content": "Use the tools to continue, or call finish if done."})
                continue
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments)
                                if isinstance(c.arguments, dict)
                                else (c.arguments or "{}"),
                            },
                        }
                        for c in reply.tool_calls
                    ],
                }
            )
            for c in reply.tool_calls:
                t0 = time.perf_counter()
                args: dict[str, Any] = {}
                with tracer.start_as_current_span(f"tool {c.name}") as tspan:
                    try:
                        args = parse_arguments(c.arguments)
                        tspan.set_attribute("tool.arguments", json.dumps(args)[:500])
                        if c.name == "finish":
                            traj.steps.append(
                                Step(len(traj.steps) + 1, "tool", "finish", args, "", 0.0, reply.text_tool_call)
                            )
                            messages.append({"role": "tool", "tool_call_id": c.id, "content": "ok"})
                            return "finished"
                        result = dispatch(ws, c.name, args)
                        kind = "tool"
                    except ToolError as e:
                        result, kind = f"ERROR: {e}", "error"
                        tspan.set_status(Status(StatusCode.ERROR, str(e)))
                        tspan.set_attribute("error.type", "ToolError")
                    tspan.set_attribute("tool.result_chars", len(result))
                signature = f"{c.name}:{json.dumps(args, sort_keys=True)}"
                recent.append(signature)
                if recent[-3:].count(signature) == 3:
                    result += "\n\nYou have made this exact call three times. Try a different approach."
                traj.steps.append(
                    Step(
                        len(traj.steps) + 1,
                        kind,
                        c.name,
                        args,
                        result[:1500],
                        time.perf_counter() - t0 + reply.seconds,
                        reply.text_tool_call,
                    )
                )
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        return "budget"


def protected_digest(root: Path) -> str:
    """Hash of every test and config file. The tools already refuse to edit them; this second
    check makes "success" impossible to reach by changing what the tests expect."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and "__pycache__" not in rel and any(fnmatch.fnmatch(rel, pat) for pat in PROTECTED):
            h.update(rel.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def save(traj: Trajectory, directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{traj.task_id}.json"
    p.write_text(traj.to_json())
    return p


def load(path: str | Path) -> Trajectory:
    data = json.loads(Path(path).read_text())
    data["steps"] = [Step(**st) for st in data["steps"]]
    return Trajectory(**data)
