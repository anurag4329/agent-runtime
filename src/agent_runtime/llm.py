"""Chat models with tool calling, through any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .telemetry import trace_headers


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Any  # dict, or a JSON string still to be parsed


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    text_tool_call: bool = False  # the call was written in the text, not the tool-call field


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply: ...


_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def tool_call_from_text(text: str, names: set[str]) -> ToolCall | None:
    """Some local models write {"name": ..., "arguments": {...}} in the message text instead of
    using the tool-call field. Recover it, and let the trajectory record that it happened."""
    m = _JSON_OBJ.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("name") in names:
        return ToolCall("text-0", obj["name"], obj.get("arguments") or obj.get("parameters") or {})
    return None


class OpenAIChat:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        temperature: float = 0.0,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = model
        self.temperature = temperature
        # Ollama ignores the key; llm-gateway and hosted providers require one (LLM_API_KEY).
        key = api_key if api_key is not None else os.environ.get("LLM_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=300, transport=transport)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        body: dict[str, Any] = {"model": self.name, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        t0 = time.perf_counter()
        r = self._http.post("/chat/completions", json=body, headers=trace_headers())
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        calls = [
            ToolCall(c.get("id") or f"call-{i}", c["function"]["name"], c["function"].get("arguments"))
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        reply = Reply(
            msg.get("content") or "",
            calls,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            time.perf_counter() - t0,
        )
        if not calls and tools:
            recovered = tool_call_from_text(reply.content, {t["function"]["name"] for t in tools})
            if recovered:
                reply.tool_calls, reply.text_tool_call = [recovered], True
        return reply


class ScriptedModel:
    """Replays a fixed sequence of replies; for tests."""

    name = "scripted"

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = deque(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.replies:
            return Reply("I have nothing more to do.")
        return self.replies.popleft()


def call(name: str, **arguments: Any) -> Reply:
    """Shorthand for a scripted reply that makes one tool call."""
    return Reply("", [ToolCall(f"c-{name}", name, json.dumps(arguments))])
