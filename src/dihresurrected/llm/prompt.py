"""Prompt assembly in cache-stable order.

Order matters for DeepSeek's prefix cache: most stable first, most volatile last.
  persona -> system.md rules -> memory index -> transcript (sticky) -> dynamic tail
The persona goes first (not after the rules) so the character frames everything else;
it changes rarely, so the cache cost is the same.
Tool schemas travel in the API's `tools` field and are sorted by the registry.
Never put timestamps or anything random before the tail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptParts:
    system: str
    persona: str
    memory_index: str
    transcript: str
    tail: str


def prompt_changes(old: PromptParts | None, new: PromptParts, live_lines: int = 0) -> str:
    """Which part of the cacheable prefix changed since the last turn, for the logs.

    The first changed section is where DeepSeek's cache stops matching, so everything after
    it is paid in full. live_lines: the last N transcript lines may change anyway (reactions).
    """
    if old is None:
        return "first turn since start"
    for name in ("persona", "system", "memory_index"):
        if getattr(old, name) != getattr(new, name):
            return f"{name} changed (cache resets from there)"
    old_lines = old.transcript.splitlines()
    stable = old_lines[: max(0, len(old_lines) - live_lines)]
    if new.transcript.splitlines()[: len(stable)] == stable:
        return "stable (transcript only appended)"
    return "transcript trimmed (cache resets from the chat)"


def build_messages(p: PromptParts) -> list[dict[str, Any]]:
    system = "# Who you are\n" + p.persona.strip() + "\n\n" + p.system.strip()
    if p.memory_index.strip():
        system += (
            "\n\n# Things you remember\n"
            "Read the full note with memory_search before relying on it.\n" + p.memory_index.strip()
        )
    user = "# Chat (oldest first)\n" + p.transcript + "\n\n---\n" + p.tail.strip()
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
