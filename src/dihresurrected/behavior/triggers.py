"""Deciding when to run a turn.

Three reasons to run a turn:
  addressed  a mention (user or bot role), a reply to the bot, or its name in the text: always a full turn
  chatter    any other message: the brain asks the gate whether to jump in
  heartbeat  a random wakeup when the chat is quiet (behavior/heartbeat.py)

Turns are debounced so a burst of messages (each less than `debounce` seconds after the last)
becomes one turn, and they never overlap. A burst that never pauses still gets its turn after
`max_wait` seconds.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trigger:
    reason: str  # addressed | chatter | heartbeat (the brain may turn chatter into reply/react)
    message_id: int | None = None
    author: str | None = None


def is_addressed(message: Any, bot_user: Any, names: Iterable[str]) -> bool:
    if any(u.id == bot_user.id for u in message.mentions):
        return True
    # The bot's own role has its name too, so people pick it in the @ menu by mistake.
    if message.guild and message.guild.self_role in message.role_mentions:
        return True
    ref = message.reference
    resolved = getattr(ref, "resolved", None) if ref else None
    author = getattr(resolved, "author", None)
    if author is not None and author.id == bot_user.id:
        return True
    content = message.content or ""
    return any(
        re.search(rf"(?<!\w){re.escape(n)}(?!\w)", content, re.IGNORECASE) for n in names if n
    )


# When a burst mixes reasons, the strongest one wins: being talked to beats chatter.
PRIORITY = {"addressed": 3, "chatter": 2, "heartbeat": 1}


class TurnScheduler:
    """Debounce turn requests and run them one at a time.

    A request starts (or restarts) a timer. When it fires, the pending trigger runs: the
    strongest of the burst, the newest among equals. A request that arrives while a turn is
    running starts a new burst, which waits for that turn to finish.
    """

    def __init__(
        self,
        run: Callable[[Trigger], Awaitable[None]],
        debounce: float,
        max_wait: float | None = None,
        turn_timeout: float = 300,
    ):
        self._run = run
        self._turn_timeout = turn_timeout
        self._running: asyncio.Task | None = None
        self._debounce = debounce
        self._max_wait = max_wait if max_wait is not None else debounce * 4
        self._pending: Trigger | None = None
        self._timer: asyncio.Task | None = None
        self._burst_start = 0.0
        self._lock = asyncio.Lock()
        self._closed = False

    def request(self, trigger: Trigger) -> None:
        if self._closed:
            return
        old = self._pending
        if old is None or PRIORITY.get(trigger.reason, 0) >= PRIORITY.get(old.reason, 0):
            self._pending = trigger
        now = asyncio.get_running_loop().time()
        if self._timer is None:
            self._burst_start = now
        else:
            self._timer.cancel()
        delay = min(self._debounce, max(0.0, self._burst_start + self._max_wait - now))
        self._timer = asyncio.create_task(self._fire(delay))

    async def _fire(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self._timer = None  # past the debounce: new requests must not cancel this run
        async with self._lock:
            trigger, self._pending = self._pending, None
            if trigger is None:
                return
            self._running = asyncio.current_task()
            try:
                async with asyncio.timeout(self._turn_timeout):
                    await self._run(trigger)
            except TimeoutError:
                log.error("turn %s gave up after %.0fs", trigger.reason, self._turn_timeout)
            except asyncio.CancelledError:
                if self._closed:
                    raise
                log.info("turn %s cancelled", trigger.reason)  # cancel(): don't end the task
            except Exception:
                log.exception("turn failed for %s", trigger)
            finally:
                self._running = None

    def cancel(self) -> None:
        """Drop the waiting turn and stop the running one (used by !shutup)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._pending = None
        if self._running is not None:
            self._running.cancel()

    async def drain(self) -> None:
        """Wait for any scheduled or running turn (used in tests and shutdown)."""
        while self._timer is not None:
            await asyncio.sleep(0.01)
        async with self._lock:
            pass

    async def shutdown(self, timeout: float = 30.0) -> None:
        """Stop for good: drop a turn that hasn't started, wait (bounded) for a running one."""
        self._closed = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._pending = None
        try:
            async with asyncio.timeout(timeout), self._lock:
                pass
        except TimeoutError:
            log.warning("turn still running after %.0fs, shutting down anyway", timeout)
