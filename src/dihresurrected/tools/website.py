"""The bot's personal website: a single data/site/index.html served by nginx.

CSS and JS go inline in <style> and <script> tags, so one file is the whole site and no
other path can ever be written. Every write is snapshotted to data/site_history/.
nginx serves straight from the folder with no-cache, so edits show up on the next page load.
"""

from __future__ import annotations

from pathlib import Path

from .registry import ToolContext, tool
from .snapshots import snapshot

SITE_FILE = "index.html"
MAX_SITE_CHARS = 150_000


def _path(ctx: ToolContext) -> Path:
    return ctx.settings.site_dir / SITE_FILE


def _snapshot(ctx: ToolContext, reason: str) -> None:
    snapshot(_path(ctx), ctx.settings.data_dir / "site_history", reason)


@tool
async def site_read(ctx: ToolContext) -> str:
    """Read your personal website: one index.html with inline <style> and <script>."""
    path = _path(ctx)
    return path.read_text() if path.exists() else "(empty, no page yet)"


@tool
async def site_write(ctx: ToolContext, content: str) -> str:
    """Replace your whole website with a new index.html. Put CSS and JS inline.

    Args:
        content: the complete HTML document
    """
    if not content.strip():
        return "error: content is empty"
    if len(content) > MAX_SITE_CHARS:
        return f"error: page is over {MAX_SITE_CHARS} characters"
    _snapshot(ctx, "site_write")
    _path(ctx).write_text(content)
    ctx.notes.append("rewrote site")
    return f"wrote index.html ({len(content)} chars)"


@tool
async def site_edit(ctx: ToolContext, old: str, new: str) -> str:
    """Change part of your website. `old` must appear exactly once in index.html.

    Args:
        old: exact text to replace
        new: replacement text; empty to delete `old`
    """
    path = _path(ctx)
    text = path.read_text() if path.exists() else ""
    count = text.count(old) if old else 0
    if count != 1:
        where = "not found" if count == 0 else f"found {count} times, include more context"
        return f"error: `old` text {where} in index.html. Use site_read to see it"
    updated = text.replace(old, new, 1)
    if len(updated) > MAX_SITE_CHARS:
        return f"error: page would be over {MAX_SITE_CHARS} characters"
    _snapshot(ctx, "site_edit")
    path.write_text(updated)
    ctx.notes.append("edited site")
    return "edited index.html"
