"""Self-editing persona: data/persona.md. Every change is snapshotted with its reason.

prompts/system.md is never touched by these tools.
"""

from __future__ import annotations

from .registry import ToolContext, tool
from .snapshots import snapshot

MAX_PERSONA_CHARS = 6000


def _history(ctx: ToolContext):
    return ctx.settings.data_dir / "persona_history"


@tool
async def persona_view(ctx: ToolContext) -> str:
    """Read your current persona: who you are, how you talk, what you care about."""
    return ctx.settings.persona_path.read_text()


@tool
async def persona_edit(ctx: ToolContext, old: str, new: str, reason: str) -> str:
    """Change part of your persona. `old` must appear exactly once. Do this rarely.

    Args:
        old: exact text from your persona to replace
        new: replacement text; empty to delete `old`
        reason: why you are changing, e.g. what happened in chat
    """
    path = ctx.settings.persona_path
    text = path.read_text()
    count = text.count(old) if old else 0
    if count != 1:
        where = "not found" if count == 0 else f"found {count} times, include more context"
        return f"error: `old` text {where} in your persona. Use persona_view to see it"
    updated = text.replace(old, new, 1)
    if len(updated) > MAX_PERSONA_CHARS:
        return f"error: persona would be over {MAX_PERSONA_CHARS} characters, cut something"
    if not reason.strip():
        return "error: give a reason"
    snapshot(path, _history(ctx), reason)
    path.write_text(updated)
    ctx.notes.append(f"edited persona: {reason}")
    return "persona updated"


@tool
async def persona_rewrite(ctx: ToolContext, text: str, reason: str) -> str:
    """Replace your whole persona. Only for big changes; prefer persona_edit.

    Args:
        text: the complete new persona, markdown
        reason: why you are changing, e.g. what happened in chat
    """
    if not text.strip():
        return "error: persona must not be empty"
    if len(text) > MAX_PERSONA_CHARS:
        return f"error: persona is over {MAX_PERSONA_CHARS} characters, cut something"
    if not reason.strip():
        return "error: give a reason"
    path = ctx.settings.persona_path
    snapshot(path, _history(ctx), reason)
    path.write_text(text.strip() + "\n")
    ctx.notes.append(f"rewrote persona: {reason}")
    return "persona rewritten"
