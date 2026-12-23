"""Prompt assembly in cache-stable order.

Order matters for DeepSeek's prefix cache: most stable first, most volatile last.
  system.md -> persona -> memory index -> transcript (sticky) -> dynamic tail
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
    system = p.system.strip() + "\n\n" + p.persona.strip()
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
