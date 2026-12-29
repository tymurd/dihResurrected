"""Send replies like a person: typing indicator, split into a few messages."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any

import discord

MAX_LEN = 2000
MAX_PARTS = 3
# The owner's choice: the bot may ping anyone, roles, and @everyone/@here.
ALLOWED_MENTIONS = discord.AllowedMentions(everyone=True, roles=True, users=True)


def chunk(text: str, limit: int = MAX_LEN) -> list[str]:
    """Split text into pieces under `limit`, preferring newline then space boundaries."""
    out: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        out.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        out.append(text)
    return out


def split_reply(text: str, max_parts: int = MAX_PARTS) -> list[str]:
    """Blank lines separate messages; anything past max_parts is merged into the last one.

    Text with a code block isn't split at blank lines, which would cut the block in two.
    Never more than max_parts messages: what doesn't fit is dropped.
    """
    parts = [text] if "```" in text else re.split(r"\n\s*\n", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > max_parts:
        parts = parts[: max_parts - 1] + ["\n\n".join(parts[max_parts - 1 :])]
    return [piece for p in parts for piece in chunk(p)][:max_parts]


def typing_delay(text: str) -> float:
    """Roughly 12 chars/s. The cap keeps 3 parts under the 30s a shutdown waits for a reply."""
    return min(0.8 + len(text) * 0.08, 9.0)


async def send_reply(
    channel: Any,
    text: str,
    reply_to: Any = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[Any]:
    sent = []
    for i, part in enumerate(split_reply(text)):
        async with channel.typing():
            await sleep(typing_delay(part))
        kwargs: dict[str, Any] = {"allowed_mentions": ALLOWED_MENTIONS}
        if i == 0 and reply_to is not None:
            kwargs.update(reference=reply_to, mention_author=False)
        sent.append(await channel.send(part, **kwargs))
    return sent
