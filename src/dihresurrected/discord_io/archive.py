"""Copies the channel's history into the local archive, so search_messages can find anything.

Discord has no message search for bots, so the bot keeps its own copy: the `messages` table.
New messages land there live (on_message). This fills the rest, in the background, 100
messages per request (discord.py waits out rate limits by itself):

  1. messages sent while the bot was offline: everything after the newest stored one
  2. one full pass from the newest message back to the start of the channel. Messages
     already stored are skipped (INSERT OR IGNORE), so this also fills the gaps from
     earlier times the bot was offline.

Step 2 runs once: when it reaches the beginning, kv 'archive_complete' is set. Its progress
(the oldest message it has walked past) is saved in kv 'archive_cursor', so a restart halfway
carries on from there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import discord

log = logging.getLogger(__name__)

DONE_KEY = "archive_complete"
CURSOR_KEY = "archive_cursor"
BATCH = 500


async def _copy(
    history: Any,
    store: Any,
    text_of: Callable[[Any], str],
    label: str,
    progress: Callable[[int], Any] | None = None,
) -> int:
    """Store every message `history` yields. progress(last id) runs after each saved batch."""
    rows: list[tuple[int, str, str]] = []
    seen = 0
    last_id = None
    for_log = 0
    async for m in history:
        seen += 1
        last_id = m.id
        text = text_of(m)
        if text:
            rows.append((m.id, m.author.display_name, text))
        if seen % BATCH == 0:
            await store.archive_many(rows)
            rows = []
            if progress:
                await progress(last_id)
            if seen // 5000 > for_log:
                for_log = seen // 5000
                log.info("archive: %s, %d messages so far", label, seen)
    if rows:
        await store.archive_many(rows)
    if progress and last_id is not None:
        await progress(last_id)
    return seen


async def backfill(
    channel: Any,
    store: Any,
    text_of: Callable[[Any], str],
    newest: int | None,
) -> None:
    """newest: the newest stored message id, read before the gateway connected, so live
    messages that arrive meanwhile can't hide the offline gap."""
    try:
        if newest is not None:
            n = await _copy(
                channel.history(limit=None, after=discord.Object(newest), oldest_first=True),
                store,
                text_of,
                "catching up",
            )
            log.info("archive: caught up on %d messages from while offline", n)
        if await store.kv_get(DONE_KEY) != "1":
            cursor = await store.kv_get(CURSOR_KEY)
            before = discord.Object(int(cursor)) if cursor else None
            log.info("archive: copying the channel history in the background")

            async def save_cursor(oldest_id: int) -> None:
                await store.kv_set(CURSOR_KEY, str(oldest_id))

            n = await _copy(
                channel.history(limit=None, before=before),
                store,
                text_of,
                "full pass",
                progress=save_cursor,
            )
            await store.kv_set(DONE_KEY, "1")
            log.info("archive: complete, walked %d messages", n)
    except discord.HTTPException:
        log.exception("archive: stopped by a Discord error; will continue on the next start")
