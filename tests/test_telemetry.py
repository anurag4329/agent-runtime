"""One trace per agent run: plan, each model call, each tool call, each verification."""

from __future__ import annotations

import json

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from test_agent import FIX, PLAN, PROJECT, TASKS

from agent_runtime.agent import Agent
from agent_runtime.llm import OpenAIChat, ScriptedModel, call
from agent_runtime.sandbox import LocalSandbox
from agent_runtime.tasks import materialise
from agent_runtime.telemetry import configure, tracer
from agent_runtime.tools import Workspace

_exporter = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def _provider():
    configure("test", exporter=_exporter, simple=True)


@pytest.fixture
def ws(tmp_path):
    return Workspace(materialise(PROJECT, TASKS["page-offset"], tmp_path / "w"), LocalSandbox())


@pytest.fixture
def spans():
    _exporter.clear()
    yield _exporter
    _exporter.clear()


def test_run_trace_mirrors_the_trajectory(ws, spans):
    model = ScriptedModel(
        [
            PLAN,
            call("replace_in_file", path="tests/test_invoice.py", old="a", new="b"),  # refused: read-only
            FIX,
            call("run_tests"),
            call("finish", summary="done"),
        ]
    )
    traj = Agent(model).run("page-offset", TASKS["page-offset"].issue, ws)
    assert traj.success
    finished = sorted(spans.get_finished_spans(), key=lambda s: s.end_time)  # root ends last
    assert [s.name for s in finished] == [
        "agent.plan",
        "agent.llm",
        "tool replace_in_file",
        "agent.llm",
        "tool replace_in_file",
        "agent.llm",
        "tool run_tests",
        "agent.llm",
        "tool finish",
        "agent.verify",
        "agent.run page-offset",
    ]
    by_order = {s.name: s for s in finished}
    root = by_order["agent.run page-offset"]
    assert root.attributes["agent.success"] is True and root.attributes["agent.tool_errors"] == 1
    assert root.attributes["agent.actions"] == 4 and root.status.status_code != StatusCode.ERROR
    assert all(s.parent.span_id == root.context.span_id for s in finished if s is not root)
    refused = next(s for s in finished if s.name == "tool replace_in_file")
    assert refused.status.status_code == StatusCode.ERROR and "read-only" in refused.status.description
    assert json.loads(refused.attributes["tool.arguments"])["path"] == "tests/test_invoice.py"
    verify = by_order["agent.verify"]
    assert verify.attributes["tests.passed"] == 31 and verify.attributes["tests.failed"] == 0
    assert traj.trace_id == format(root.context.trace_id, "032x")


def test_failed_run_marks_the_root_span(ws, spans):
    traj = Agent(ScriptedModel([PLAN, call("finish", summary="nothing")]), retries=0).run(
        "page-offset", TASKS["page-offset"].issue, ws
    )
    assert not traj.success
    root = next(s for s in spans.get_finished_spans() if s.name.startswith("agent.run"))
    assert root.status.status_code == StatusCode.ERROR and root.status.description == "verification failed"
    verify = next(s for s in spans.get_finished_spans() if s.name == "agent.verify")
    assert verify.status.status_code == StatusCode.ERROR


def test_model_calls_carry_the_trace(spans):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    m = OpenAIChat("m", transport=httpx.MockTransport(handler))
    with tracer.start_as_current_span("caller") as span:
        m.chat([{"role": "user", "content": "x"}])
    assert seen["traceparent"].split("-")[1] == format(span.context.trace_id, "032x")
