"""Tools that act on Discord directly: reactions, and choosing not to talk."""

from __future__ import annotations

import discord

from ..discord_io.history import message_text, view_from_message
from .registry import ToolContext, tool

MAX_REACTIONS_PER_TURN = 3


def _find_custom_emoji(channel, name: str):
    """A server emoji by name (with or without colons), or None."""
    guild = getattr(channel, "guild", None)
    if guild is None:
        return None
    name = name.strip(":")
    return discord.utils.get(guild.emojis, name=name)


@tool
async def react(ctx: ToolContext, ref: str, emoji: str) -> str:
    """Add an emoji reaction to a message. Often better than replying.

    Args:
        ref: the message ref from the transcript, e.g. "#a7f"
        emoji: a unicode emoji like "💀", or a server emoji name like "kekw"
    """
    done = sum(n.startswith("reacted") for n in ctx.notes)
    if done >= MAX_REACTIONS_PER_TURN:
        return f"error: at most {MAX_REACTIONS_PER_TURN} reactions per turn"
    message_id = await ctx.store.message_for(ref)
    if message_id is None:
        return f"error: unknown ref {ref!r}. Use a #ref shown in the transcript"

    target = _find_custom_emoji(ctx.channel, emoji) or emoji.strip()
    try:
        await ctx.channel.get_partial_message(message_id).add_reaction(target)
    except discord.NotFound:
        return "error: that message no longer exists"
    except discord.HTTPException as e:
        if e.code == 10014:  # Unknown Emoji
            return f"error: {emoji!r} is not an emoji you can use here"
        return f"error: Discord refused the reaction: {e.text or e}"
    ctx.notes.append(f"reacted {emoji} to {ref}")
    return f"reacted {emoji}"


@tool
async def stay_silent(ctx: ToolContext, reason: str = "") -> str:
    """End your turn without sending a message.

    Args:
        reason: optional, for the logs
    """
    ctx.silent = True
    ctx.notes.append(f"stayed silent: {reason}" if reason else "stayed silent")
    return "ok, staying quiet"


PIN_TEXT_CHARS = 300


@tool
async def pinned_messages(ctx: ToolContext, limit: int = 15) -> str:
    """List the messages pinned in this channel, newest pin first.

    Args:
        limit: how many pins to show, 1 to 50
    """
    limit = max(1, min(limit, 50))
    lines = []
    try:
        async for m in ctx.channel.pins(limit=limit):
            ref = await ctx.store.ref_for(m.id)
            text = " ".join(message_text(view_from_message(m, 0)).split())
            if len(text) > PIN_TEXT_CHARS:
                text = text[:PIN_TEXT_CHARS] + "…"
            day = m.created_at.strftime("%Y-%m-%d")
            lines.append(f"#{ref} | {day} | {m.author.display_name}: {text or '(no text)'}")
    except discord.HTTPException as e:
        return f"error: couldn't load pins: {e.text or e}"
    return "\n".join(lines) if lines else "nothing is pinned"
