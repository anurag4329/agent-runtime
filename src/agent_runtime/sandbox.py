"""Running the project's tests somewhere the agent's code cannot do damage.

DockerSandbox is the default for real runs: no network, capped memory, CPU and processes, a
read-only root filesystem, and a time limit. The agent's edits run as code in there, never
on the host. LocalSandbox runs pytest in a subprocess with a timeout; it is for the offline
test suite and CI, where the code under test is our own.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_SUMMARY = re.compile(r"(\d+) (passed|failed|error|errors)")


@dataclass
class TestRun:
    passed: int
    failed: int
    output: str
    seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.failed == 0 and self.passed > 0 and not self.timed_out


def parse_pytest(output: str) -> tuple[int, int]:
    passed = failed = 0
    tail = "\n".join(output.strip().splitlines()[-3:])
    for n, kind in _SUMMARY.findall(tail):
        if kind == "passed":
            passed = int(n)
        else:
            failed += int(n)
    return passed, failed


class Sandbox(Protocol):
    def run_tests(self, workdir: Path, target: str = "", timeout: float = 60) -> TestRun: ...


PYTEST_ARGS = ["-q", "-p", "no:cacheprovider", "--no-header", "-rN", "--tb=short"]


class LocalSandbox:
    def run_tests(self, workdir: Path, target: str = "", timeout: float = 60) -> TestRun:
        cmd = [sys.executable, "-m", "pytest", *PYTEST_ARGS, *([target] if target else [])]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                cmd,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") if isinstance(e.stdout, str) else ""
            return TestRun(0, 1, out + "\n[timed out]", time.perf_counter() - t0, timed_out=True)
        out = p.stdout + p.stderr
        passed, failed = parse_pytest(out)
        if p.returncode != 0 and failed == 0:
            failed = 1  # collection error, syntax error: the run failed even with no test failures
        return TestRun(passed, failed, out, time.perf_counter() - t0)


class DockerSandbox:
    def __init__(self, image: str = "agent-runtime-sandbox:latest") -> None:
        self.image = image

    def run_tests(self, workdir: Path, target: str = "", timeout: float = 60) -> TestRun:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "128",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--user",
            "1000:1000",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{workdir.resolve()}:/work",
            "-w",
            "/work",
            self.image,
            "python",
            "-m",
            "pytest",
            *PYTEST_ARGS,
            *([target] if target else []),
        ]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        except subprocess.TimeoutExpired:
            return TestRun(0, 1, "[timed out]", time.perf_counter() - t0, timed_out=True)
        out = p.stdout + p.stderr
        passed, failed = parse_pytest(out)
        if p.returncode != 0 and failed == 0:
            failed = 1
        return TestRun(passed, failed, out, time.perf_counter() - t0)
