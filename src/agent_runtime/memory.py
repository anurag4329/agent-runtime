"""Episodic memory of past fixes: what the issue said, where the fix was, what it changed.

Recall is by word overlap with the new issue. It is deliberately simple and transparent: the
agent gets at most a couple of short hints ("a similar issue was fixed in ledger/money.py by
..."), never a stored patch to apply blindly.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_WORD = re.compile(r"[a-z_]{3,}")
_STOP = {"the", "and", "for", "with", "but", "should", "that", "this", "our", "are", "from", "when", "not", "out"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


@dataclass
class Episode:
    task_id: str
    issue: str
    files: list[str]
    summary: str


class FixMemory:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.episodes: list[Episode] = []
        if self.path and self.path.exists():
            self.episodes = [Episode(**e) for e in json.loads(self.path.read_text())]

    def add(self, episode: Episode) -> None:
        self.episodes = [e for e in self.episodes if e.task_id != episode.task_id] + [episode]
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(e) for e in self.episodes], indent=2))

    # On the seeded issues, the one related pair (two pagination bugs) overlaps at 0.087 and
    # every unrelated pair at 0.043 or less, so 0.06 recalls the first and none of the rest.
    def recall(self, issue: str, k: int = 2, min_overlap: float = 0.06, exclude: str | None = None) -> list[Episode]:
        q = _words(issue)
        scored = []
        for e in self.episodes:
            if e.task_id == exclude:
                continue
            w = _words(e.issue)
            jaccard = len(q & w) / len(q | w) if q | w else 0.0
            if jaccard >= min_overlap:
                scored.append((jaccard, e))
        return [e for _, e in sorted(scored, key=lambda x: -x[0])[:k]]
