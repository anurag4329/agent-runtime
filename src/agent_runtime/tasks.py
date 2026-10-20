"""Benchmark tasks: a clean project plus a seeded bug, materialised into a fresh workspace."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Edit:
    file: str
    find: str
    replace: str


@dataclass
class Task:
    id: str
    issue: str
    edits: list[Edit]


def load_tasks(path: str | Path) -> list[Task]:
    raw = yaml.safe_load(Path(path).read_text())
    return [Task(t["id"], t["issue"].strip(), [Edit(**e) for e in t["edits"]]) for t in raw]


def apply_edits(root: Path, edits: list[Edit]) -> None:
    for e in edits:
        path = root / e.file
        text = path.read_text()
        count = text.count(e.find)
        if count != 1:
            raise ValueError(f"{e.file}: expected exactly one match for {e.find!r}, found {count}")
        path.write_text(text.replace(e.find, e.replace))


IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")


def materialise(project: str | Path, task: Task | None, dest: str | Path | None = None) -> Path:
    """Copy the clean project into a new directory and inject the task's bug."""
    root = Path(dest) if dest else Path(tempfile.mkdtemp(prefix="agent-task-"))
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(project, root, ignore=IGNORE)
    if task is not None:
        apply_edits(root, task.edits)
    return root
