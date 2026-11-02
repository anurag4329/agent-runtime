"""Trajectory evaluation: not just whether the agent succeeded, but how it got there or failed.

Failure categories, checked in this order:
  no_edit        the agent never changed a file
  edit_rejected  it tried to edit but every edit was refused (no match, protected file)
  wrong_file     it edited, but not the file the bug is in
  wrong_fix      it edited the right file and the suite still fails
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .agent import Trajectory
from .tasks import Task


def classify(traj: Trajectory, task: Task) -> str:
    if traj.success:
        return "success"
    gold = {e.file for e in task.edits}
    edited = {e["path"] for e in traj.edits}
    if not edited:
        tried = any(s.tool == "replace_in_file" for s in traj.steps)
        return "edit_rejected" if tried else "no_edit"
    if not edited & gold:
        return "wrong_file"
    return "wrong_fix"


def trajectory_metrics(traj: Trajectory, task: Task) -> dict[str, Any]:
    gold = {e.file for e in task.edits}
    acting = [s for s in traj.steps if s.kind in ("tool", "error", "text")]
    tools = Counter(s.tool for s in acting if s.tool)
    first_edit = next((s.n for s in traj.steps if s.tool == "replace_in_file" and s.kind == "tool"), None)
    read_gold_first = any(
        s.tool == "read_file"
        and s.kind == "tool"
        and (s.arguments or {}).get("path", "").lstrip("./") in gold
        and (first_edit is None or s.n < first_edit)
        for s in traj.steps
    )
    return {
        "task": traj.task_id,
        "success": traj.success,
        "outcome": classify(traj, task),
        "finished": traj.finished,
        "stop_reason": traj.stop_reason,
        "attempts": traj.attempts,
        "actions": len(acting),
        "tool_errors": sum(1 for s in acting if s.kind == "error"),
        "text_only_turns": sum(1 for s in acting if s.kind == "text"),
        "tool_calls_in_text": sum(1 for s in acting if s.text_tool_call),
        "test_runs": tools.get("run_tests", 0),
        "read_buggy_file_before_editing": read_gold_first,
        "edited_files": sorted({e["path"] for e in traj.edits}),
        "tools": dict(tools),
        "seconds": round(traj.seconds, 1),
        "tokens": traj.prompt_tokens + traj.completion_tokens,
        "hints_used": traj.hints_used,
        "trace_id": traj.trace_id,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    return {
        "tasks": n,
        "solved": len(ok),
        "solve_rate": round(len(ok) / n, 3) if n else 0.0,
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "mean_actions_when_solved": round(sum(r["actions"] for r in ok) / len(ok), 1) if ok else None,
        "tool_error_rate": round(sum(r["tool_errors"] for r in rows) / max(1, sum(r["actions"] for r in rows)), 3),
        "localised_before_editing": sum(r["read_buggy_file_before_editing"] for r in rows),
        "seconds_total": round(sum(r["seconds"] for r in rows), 1),
        "tokens_total": sum(r["tokens"] for r in rows),
    }
