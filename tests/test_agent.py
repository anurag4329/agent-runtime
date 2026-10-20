from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from agent_runtime.agent import Agent, protected_digest
from agent_runtime.evaluate import classify, summarize, trajectory_metrics
from agent_runtime.llm import OpenAIChat, Reply, ScriptedModel, ToolCall, call, tool_call_from_text
from agent_runtime.memory import Episode, FixMemory
from agent_runtime.sandbox import DockerSandbox, LocalSandbox, parse_pytest
from agent_runtime.tasks import Edit, apply_edits, load_tasks, materialise
from agent_runtime.tools import ToolError, Workspace, dispatch, parse_arguments

ROOT = Path(__file__).parent.parent
PROJECT = ROOT / "bench" / "project"
TASKS = {t.id: t for t in load_tasks(ROOT / "bench" / "bugs.yaml")}


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace(materialise(PROJECT, TASKS["page-offset"], tmp_path / "w"), LocalSandbox())


PLAN = Reply("Plan: pagination start index is wrong; check ledger/paginate.py and run the tests.")
FIX = call(
    "replace_in_file", path="ledger/paginate.py", old="start = page * per_page", new="start = (page - 1) * per_page"
)


# ── tools ────────────────────────────────────────────────────────────────────


def test_paths_cannot_escape_the_workspace(ws):
    with pytest.raises(ToolError, match="outside"):
        ws.read_file("../../etc/passwd")
    with pytest.raises(ToolError, match="outside"):
        ws.list_files("/")


def test_tests_and_config_are_read_only(ws):
    for path in ("tests/test_invoice.py", "pytest.ini"):
        with pytest.raises(ToolError, match="read-only"):
            ws.replace_in_file(path, "import", "x")


def test_replace_requires_exactly_one_match(ws):
    with pytest.raises(ToolError, match="not found"):
        ws.replace_in_file("ledger/paginate.py", "does not exist", "x")
    with pytest.raises(ToolError, match="matches 2 places"):
        ws.replace_in_file("ledger/paginate.py", 'raise ValueError("per_page must be positive")', "pass")
    assert ws.replace_in_file("ledger/paginate.py", "start = page * per_page", "start = (page - 1) * per_page")
    assert ws.edits == [
        {"path": "ledger/paginate.py", "old": "start = page * per_page", "new": "start = (page - 1) * per_page"}
    ]


def test_missing_path_suggests_the_real_file(ws):
    with pytest.raises(ToolError, match=r"Did you mean: ledger/money.py"):
        ws.replace_in_file("src/ledger/money.py", "a", "b")
    with pytest.raises(ToolError, match=r"Did you mean: ledger/paginate.py"):
        ws.read_file("ledger/paginat.py")


def test_edits_that_break_syntax_are_rejected_and_file_kept(ws):
    before = (ws.root / "ledger/paginate.py").read_text()
    with pytest.raises(ToolError, match="would not parse"):
        ws.replace_in_file("ledger/paginate.py", "start = page * per_page", "start = (page - 1 * per_page")
    assert (ws.root / "ledger/paginate.py").read_text() == before and ws.edits == []


def test_successful_edit_echoes_the_new_region(ws):
    out = ws.replace_in_file("ledger/paginate.py", "start = page * per_page", "start = (page - 1) * per_page")
    assert "The file now reads:" in out and "start = (page - 1) * per_page" in out


def test_read_file_numbers_lines_and_respects_range(ws):
    out = ws.read_file("ledger/paginate.py", 1, 2)
    assert out.splitlines()[0].startswith("   1  ") and len(out.splitlines()) == 2


def test_search_falls_back_to_literal_on_bad_regex(ws):
    assert "ledger/paginate.py" in ws.search("per_page")
    assert ws.search("(unclosed") == "no matches"


def test_search_errors_on_missing_path_and_accepts_a_single_file(ws):
    with pytest.raises(ToolError, match="no such file"):
        ws.search("round", "src/financial_calculations.py")
    assert ws.search("quantize", "ledger/money.py").startswith("ledger/money.py:")


def test_run_tests_reports_failures(ws):
    out = ws.run_tests()
    assert out.startswith("1 FAILED") and ws.test_runs == 1


def test_dispatch_rejects_unknown_tools_and_bad_arguments(ws):
    with pytest.raises(ToolError, match="unknown tool"):
        dispatch(ws, "rm_rf", {})
    with pytest.raises(ToolError, match="bad arguments"):
        dispatch(ws, "read_file", {"nope": 1})
    assert parse_arguments('{"path": "x"}') == {"path": "x"}
    assert parse_arguments({"path": "x"}) == {"path": "x"} and parse_arguments("") == {}
    with pytest.raises(ToolError):
        parse_arguments("{broken")
    with pytest.raises(ToolError):
        parse_arguments("[1, 2]")


def test_tool_call_written_as_text_is_recovered():
    tc = tool_call_from_text('Sure: {"name": "read_file", "arguments": {"path": "a.py"}}', {"read_file"})
    assert tc is not None and tc.name == "read_file" and tc.arguments == {"path": "a.py"}
    assert tool_call_from_text('{"name": "rm", "arguments": {}}', {"read_file"}) is None


def test_openai_chat_parses_tool_calls_and_text_fallback():
    replies = [
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "1", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}],
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
        {"choices": [{"message": {"content": '{"name": "run_tests", "arguments": {}}'}}]},
    ]
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=replies.pop(0))

    m = OpenAIChat("m", transport=httpx.MockTransport(handler))
    from agent_runtime.tools import SCHEMAS

    r1 = m.chat([{"role": "user", "content": "hi"}], SCHEMAS)
    assert r1.tool_calls[0].name == "read_file" and r1.prompt_tokens == 5 and not r1.text_tool_call
    r2 = m.chat([{"role": "user", "content": "hi"}], SCHEMAS)
    assert r2.tool_calls[0].name == "run_tests" and r2.text_tool_call
    assert sent[0]["temperature"] == 0.0 and len(sent[0]["tools"]) == 6


# ── the agent loop ───────────────────────────────────────────────────────────


def test_agent_fixes_bug_and_verifier_confirms(ws):
    model = ScriptedModel(
        [
            PLAN,
            call("search", pattern="start ="),
            call("read_file", path="ledger/paginate.py"),
            FIX,
            call("run_tests"),
            call("finish", summary="Pages are 1-based, so the slice starts at (page - 1) * per_page."),
        ]
    )
    traj = Agent(model).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.success and traj.finished and traj.attempts == 1
    assert [s.kind for s in traj.steps][0] == "plan" and traj.steps[-1].kind == "verify"
    m = trajectory_metrics(traj, TASKS["page-offset"])
    assert m["outcome"] == "success" and m["read_buggy_file_before_editing"] and m["test_runs"] == 1
    # the plan call is made without tools; acting calls carry the tool schemas
    assert "Before using any tools" in model.seen[0][-1]["content"]


def test_finish_is_not_trusted_and_one_retry_gets_the_failure(ws):
    model = ScriptedModel(
        [
            PLAN,
            call("finish", summary="done"),  # claims success without changing anything
            FIX,
            call("finish", summary="fixed for real"),
        ]
    )
    traj = Agent(model, retries=1).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.success and traj.attempts == 2
    retry_prompt = model.seen[2][-1]["content"]
    assert "still fails" in retry_prompt and "1 failed" in retry_prompt


def test_unsolved_task_is_classified(ws):
    model = ScriptedModel(
        [
            PLAN,
            call("replace_in_file", path="ledger/text.py", old="text[: limit", new="text[:limit"),
            call("finish", summary="x"),
        ]
    )
    traj = Agent(model, retries=0).run("page-offset", TASKS["page-offset"].issue, ws)
    assert not traj.success and classify(traj, TASKS["page-offset"]) == "wrong_file"
    assert traj.stop_reason == "verification failed"


def test_step_budget_and_repeat_warning(ws):
    model = ScriptedModel([PLAN] + [call("list_files")] * 10)
    traj = Agent(model, max_steps=4, retries=1).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.stop_reason == "budget" and traj.attempts == 1  # no retry after running out of budget
    assert "three times" in traj.steps[3].result
    assert classify(traj, TASKS["page-offset"]) == "no_edit"


def test_text_without_tool_calls_is_nudged_once_then_stops(ws):
    model = ScriptedModel([PLAN, Reply("I think it's fixed."), Reply("Really.")])
    traj = Agent(model, retries=0).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.stop_reason == "stopped without finishing"
    assert sum(1 for s in traj.steps if s.kind == "text") == 2


def test_tool_errors_are_returned_to_the_model(ws):
    model = ScriptedModel(
        [
            PLAN,
            call("replace_in_file", path="tests/test_invoice.py", old="a", new="b"),
            FIX,
            call("finish", summary="ok"),
        ]
    )
    traj = Agent(model).run("page-offset", TASKS["page-offset"].issue, ws)
    err = next(s for s in traj.steps if s.kind == "error")
    assert "read-only" in err.result and traj.success
    assert any(m["role"] == "tool" and "read-only" in m["content"] for m in model.seen[-1])


def test_changed_tests_can_never_count_as_success(ws):
    before = protected_digest(ws.root)
    (ws.root / "tests" / "test_dates_pages_text.py").write_text("def test_x():\n    pass\n")
    assert protected_digest(ws.root) != before


def test_malformed_arguments_become_tool_errors(ws):
    bad = Reply("", [ToolCall("x", "read_file", "{not json")])
    traj = Agent(ScriptedModel([PLAN, bad, FIX, call("finish", summary="ok")])).run(
        "page-offset", TASKS["page-offset"].issue, ws
    )
    assert traj.steps[1].kind == "error" and "valid JSON" in traj.steps[1].result and traj.success


# ── memory ───────────────────────────────────────────────────────────────────


def test_memory_recalls_similar_issues_and_persists(tmp_path):
    mem = FixMemory(tmp_path / "m.json")
    mem.add(Episode("page-offset", TASKS["page-offset"].issue, ["ledger/paginate.py"], "slice from (page-1)"))
    mem.add(Episode("slug-dashes", TASKS["slug-dashes"].issue, ["ledger/text.py"], "strip both ends"))
    hits = FixMemory(tmp_path / "m.json").recall(TASKS["page-count"].issue)
    assert [h.task_id for h in hits] == ["page-offset"]
    assert mem.recall(TASKS["page-offset"].issue, exclude="page-offset") == []


def test_successful_run_is_remembered_and_hints_reach_the_planner(ws, tmp_path):
    mem = FixMemory(tmp_path / "m.json")
    mem.add(Episode("page-count", TASKS["page-count"].issue, ["ledger/paginate.py"], "count partial pages"))
    model = ScriptedModel([PLAN, FIX, call("finish", summary="1-based slice")])
    traj = Agent(model, memory=mem).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.hints_used == 1 and "ledger/paginate.py" in model.seen[0][-1]["content"]
    assert {e.task_id for e in mem.episodes} == {"page-count", "page-offset"}


# ── tasks, sandbox, evaluation ───────────────────────────────────────────────


def test_every_bug_applies_exactly_once(tmp_path):
    for task in TASKS.values():
        root = materialise(PROJECT, task, tmp_path / task.id)
        assert all(e.replace in (root / e.file).read_text() for e in task.edits)
    with pytest.raises(ValueError, match="exactly one"):
        apply_edits(tmp_path / "page-offset", [Edit("ledger/paginate.py", "per_page", "x")])


def test_parse_pytest_summaries():
    assert parse_pytest("...\n1 failed, 30 passed in 0.05s") == (30, 1)
    assert parse_pytest("31 passed in 0.03s") == (31, 0)
    assert parse_pytest("2 errors in 0.1s") == (0, 2)


def test_local_sandbox_times_out(tmp_path):
    (tmp_path / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(5)\n")
    run = LocalSandbox().run_tests(tmp_path, timeout=1)
    assert run.timed_out and not run.ok


def test_summary_aggregates_outcomes():
    rows = [
        {
            "success": True,
            "outcome": "success",
            "actions": 4,
            "tool_errors": 0,
            "seconds": 1,
            "tokens": 10,
            "read_buggy_file_before_editing": True,
        },
        {
            "success": False,
            "outcome": "wrong_fix",
            "actions": 6,
            "tool_errors": 2,
            "seconds": 2,
            "tokens": 20,
            "read_buggy_file_before_editing": True,
        },
    ]
    s = summarize(rows)
    assert s["solve_rate"] == 0.5 and s["outcomes"] == {"success": 1, "wrong_fix": 1}
    assert s["tool_error_rate"] == 0.2


def _docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "image", "inspect", "agent-runtime-sandbox:latest"], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _docker_ready(), reason="docker sandbox image not available")
def test_docker_sandbox_blocks_network_and_writes_outside_workspace(tmp_path):
    (tmp_path / "test_escape.py").write_text(
        "import socket, pytest\n\n"
        "def test_no_network():\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=2)\n\n"
        "def test_read_only_root():\n"
        "    with pytest.raises(OSError):\n"
        "        open('/usr/evil', 'w')\n"
    )
    run = DockerSandbox().run_tests(tmp_path)
    assert run.ok, run.output
