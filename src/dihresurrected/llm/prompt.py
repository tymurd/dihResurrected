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
