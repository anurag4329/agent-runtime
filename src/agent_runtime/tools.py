"""The agent's tools, confined to one workspace directory.

Guardrails live here, not in the prompt: paths cannot leave the workspace, test files are
read-only (an agent that can edit the tests can make any bug "pass"), edits must match
exactly once, and every result is truncated so a large file cannot flood the context.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .sandbox import Sandbox

MAX_RESULT_CHARS = 4000
PROTECTED = ("tests/*", "tests/**", "conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg")


class ToolError(Exception):
    """A tool call that cannot be carried out. The message goes back to the model."""


def _truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n... [{len(text) - limit} characters omitted] ...\n{tail}"


@dataclass
class Workspace:
    root: Path
    sandbox: Sandbox
    edits: list[dict[str, Any]] = field(default_factory=list)
    test_runs: int = 0

    def resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise ToolError(f"path {path!r} is outside the workspace")
        return p

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root.resolve()).as_posix()

    def missing(self, path: str) -> ToolError:
        """'No such file', plus the files the model most likely meant.

        Added after a benchmark run where the model found the right fix but sent it to an
        invented `src/ledger/money.py` four times in a row (results/baseline-v1_*)."""
        files = [self.rel(p) for p in self.root.rglob("*.py") if "__pycache__" not in p.parts]
        suffix = [f for f in files if path.endswith(f) or f.endswith(path.lstrip("./"))]
        close = suffix or difflib.get_close_matches(path, files, n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else " Use list_files to see the repository layout."
        return ToolError(f"no such file: {path}.{hint}")

    # ── tools ────────────────────────────────────────────────────────────────

    def list_files(self, path: str = ".") -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise ToolError(f"{path!r} is not a directory")
        files = sorted(self.rel(p) for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        return "\n".join(files) or "(empty)"

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise self.missing(path)
        lines = p.read_text().splitlines()
        end = min(len(lines), end_line or len(lines))
        start = max(1, start_line)
        numbered = [f"{i:4d}  {lines[i - 1]}" for i in range(start, end + 1)]
        return _truncate("\n".join(numbered)) or "(empty file)"

    def search(self, pattern: str, path: str = ".") -> str:
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        base = self.resolve(path)
        if not base.exists():
            # Without this, searching an invented path quietly returned "no matches" and the
            # agent concluded the code it was looking for did not exist.
            raise self.missing(path)
        files = [base] if base.is_file() else sorted(base.rglob("*.py"))
        hits = []
        for p in files:
            for n, line in enumerate(p.read_text().splitlines(), start=1):
                if rx.search(line):
                    hits.append(f"{self.rel(p)}:{n}: {line.strip()}")
        return _truncate("\n".join(hits[:80])) or "no matches"

    def replace_in_file(self, path: str, old: str, new: str) -> str:
        rel = self.rel(self.resolve(path))
        if any(fnmatch.fnmatch(rel, pat) for pat in PROTECTED):
            raise ToolError(f"{rel} is a test or config file and is read-only; fix the code instead")
        p = self.resolve(path)
        if not p.is_file():
            raise self.missing(path)
        text = p.read_text()
        count = text.count(old)
        if count == 0:
            raise ToolError("`old` text not found; read the file again and copy the exact lines, including indentation")
        if count > 1:
            raise ToolError(f"`old` text matches {count} places; include more surrounding lines to make it unique")
        updated = text.replace(old, new)
        if p.suffix == ".py":
            # Refuse edits that leave the file unparseable. In the baseline run one broken edit
            # made every later `old` snippet stale and the agent never recovered.
            try:
                compile(updated, rel, "exec")
            except SyntaxError as e:
                raise ToolError(
                    f"edit rejected: the result would not parse ({e.msg} at line {e.lineno}). "
                    "The file is unchanged; check indentation and brackets in `new`."
                ) from None
        p.write_text(updated)
        self.edits.append({"path": rel, "old": old, "new": new})
        start = text[: text.index(old)].count("\n") + 1
        end = start + new.count("\n")
        region = self.read_file(rel, max(1, start - 3), end + 3)
        return f"edited {rel}. The file now reads:\n{region}"

    def run_tests(self, target: str = "") -> str:
        if target:
            self.resolve(target.split("::")[0])
        self.test_runs += 1
        run = self.sandbox.run_tests(self.root, target)
        status = "ALL TESTS PASSED" if run.ok else f"{run.failed} FAILED, {run.passed} passed"
        return f"{status}\n\n{_truncate(run.output, 3000)}"


SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory of the repository.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file with line numbers, optionally a line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search Python files for a regular expression; returns file:line matches.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replace an exact snippet of a source file. `old` must match exactly once, "
            "including indentation. Test files cannot be edited.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the test suite (or one test file / test id) and see the results.",
            "parameters": {"type": "object", "properties": {"target": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call when the bug is fixed and the tests pass. Summarise the fix.",
            "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
        },
    },
]

TOOL_NAMES = {s["function"]["name"] for s in SCHEMAS}


def dispatch(ws: Workspace, name: str, args: dict[str, Any]) -> str:
    """Run one tool call. Raises ToolError for anything the model should correct."""
    if name not in TOOL_NAMES or name == "finish":
        raise ToolError(f"unknown tool {name!r}; available: {', '.join(sorted(TOOL_NAMES))}")
    fn = getattr(ws, name)
    try:
        return fn(**args)
    except TypeError as e:
        raise ToolError(f"bad arguments for {name}: {e}") from e


def parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ToolError(f"arguments are not valid JSON: {e}") from e
    if not isinstance(value, dict):
        raise ToolError("arguments must be a JSON object")
    return value
