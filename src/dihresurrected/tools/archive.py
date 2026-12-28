"""Searching the whole channel history: dig up old messages, e.g. to prove a point.

Reads the local archive (the `messages` table), which discord_io/archive.py fills with the
channel's full history. Messages deleted while the bot watched are removed from it; ones
deleted or edited while it was offline are caught by show_message, which checks Discord
before presenting a message as proof.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import discord

from ..discord_io.history import stored_text, view_from_message
from ..storage.db import snowflake_at
from .registry import ToolContext, tool

SEARCH_TEXT_CHARS = 300
SHOW_TEXT_CHARS = 1500


def _day_start(day: str, tz: ZoneInfo) -> int:
    """'2026-03-14' -> the first message id of that day (local time). Raises ValueError."""
    dt = datetime.strptime(day.strip(), "%Y-%m-%d").replace(tzinfo=tz)
    if not 2015 <= dt.year <= 2080:  # Discord ids only exist from 2015; 2084+ overflows sqlite
        raise ValueError("year out of range")
    return snowflake_at(dt)


def _when(message_id: int, tz: ZoneInfo) -> str:
    return discord.utils.snowflake_time(message_id).astimezone(tz).strftime("%Y-%m-%d %H:%M")


def _flat(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def message_link(ctx: ToolContext, message_id: int) -> str:
    guild = getattr(getattr(ctx.channel, "guild", None), "id", None) or "@me"
    channel = getattr(ctx.channel, "id", None) or ctx.settings.channel_id
    return f"https://discord.com/channels/{guild}/{channel}/{message_id}"


@tool
async def search_messages(
    ctx: ToolContext,
    query: str = "",
    author: str = "",
    after: str = "",
    before: str = "",
    limit: int = 10,
) -> str:
    """Search the whole channel history, not just the transcript. Newest matches first.

    Use it to dig up what someone said before: to prove a point, call out a contradiction,
    or bring back an old joke. Then show_message gives the full message and a link to it.

    Args:
        query: words that must all appear (any order, any case). Put a phrase in double
            quotes to match it exactly. Leave empty to list an author's messages.
        author: only messages from this person (part of their display name is enough)
        after: only messages from this day on, YYYY-MM-DD
        before: only messages before this day, YYYY-MM-DD
        limit: how many to show, 1 to 25
    """
    if not query.strip() and not author.strip():
        return "error: give a query, an author, or both"
    tz = ZoneInfo(ctx.settings.tz)
    try:
        after_id = _day_start(after, tz) if after.strip() else None
        before_id = _day_start(before, tz) if before.strip() else None
    except ValueError:
        return "error: dates must look like 2026-03-14 (years 2015 to 2080)"
    limit = max(1, min(limit, 25))
    total, rows = await ctx.store.search_messages(query, author, after_id, before_id, limit)
    if not rows:
        return "no messages found. Try fewer or shorter words, or drop the author or dates"
    lines = [
        f"#{await ctx.store.ref_for(mid)} | {_when(mid, tz)} | {who}: "
        f"{_flat(text, SEARCH_TEXT_CHARS)}"
        for mid, who, text in rows
    ]
    head = f"{total} found, showing the newest {len(rows)}:" if total > len(rows) else ""
    return "\n".join([head, *lines] if head else lines)


async def _check_with_discord(ctx: ToolContext, message_id: int) -> str | None:
    """Make sure the archive matches Discord: it may have missed a deletion or an edit
    made while the bot was offline. Returns an error to show, or None to go on."""
    fetch = getattr(ctx.channel, "fetch_message", None)
    if fetch is None:
        return None
    try:
        m = await fetch(message_id)
    except discord.NotFound:
        await ctx.store.archive_forget(message_id)
        return "error: that message was deleted, so it can't be shown or linked"
    except discord.HTTPException:
        return None  # Discord is having a moment: fall back to the archive
    text = stored_text(view_from_message(m, 0))
    if text and text != await ctx.store.message_text(message_id):
        await ctx.store.archive_refresh(message_id, m.author.display_name, text)
    return None


@tool
async def show_message(ctx: ToolContext, ref: str, context: int = 3) -> str:
    """Show one message in full with the messages around it, plus a link to it.

    Paste the link in chat to point everyone at the original message (receipts).

    Args:
        ref: a message ref, e.g. "#a7f", from the transcript or search_messages
        context: how many messages to show before and after it, 0 to 10
    """
    message_id = await ctx.store.message_for(ref)
    if message_id is None:
        return f"error: unknown ref {ref!r}. Use a #ref from the transcript or search_messages"
    note = await _check_with_discord(ctx, message_id)
    if note:
        return note
    context = max(0, min(context, 10))
    rows = await ctx.store.messages_around(message_id, context, context)
    if not any(mid == message_id for mid, _, _ in rows):
        return f"error: {ref} is not in the archive (deleted, or not copied yet)"
    tz = ZoneInfo(ctx.settings.tz)
    lines = []
    for mid, who, text in rows:
        if mid == message_id:
            lines.append(
                f">> #{await ctx.store.ref_for(mid)} | {_when(mid, tz)} | {who}: "
                f"{_flat(text, SHOW_TEXT_CHARS)}"
            )
        else:
            lines.append(
                f"   #{await ctx.store.ref_for(mid)} | {_when(mid, tz)} | {who}: "
                f"{_flat(text, SEARCH_TEXT_CHARS)}"
            )
    lines.append(f"link: {message_link(ctx, message_id)}")
    return "\n".join(lines)
