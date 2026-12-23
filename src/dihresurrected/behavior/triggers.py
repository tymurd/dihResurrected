"""Deciding when to run a turn.

Phase 2: only when addressed (mention, reply to the bot, or its name in the text).
Turns are debounced so a burst of messages becomes one turn, and never overlap.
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
    reason: str  # "addressed" for now; later "engaged", "heartbeat", ...
    message_id: int | None = None
    author: str | None = None


def is_addressed(message: Any, bot_user: Any, names: Iterable[str]) -> bool:
    if any(u.id == bot_user.id for u in message.mentions):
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


class TurnScheduler:
    """Debounce turn requests and run them one at a time.

    A request starts (or restarts) a timer. When it fires, the latest trigger runs. A request
    that arrives while a turn is running waits for it, then runs with its own debounce.
    """

    def __init__(self, run: Callable[[Trigger], Awaitable[None]], debounce: float):
        self._run = run
        self._debounce = debounce
        self._pending: Trigger | None = None
        self._timer: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    def request(self, trigger: Trigger) -> None:
        if self._closed:
            return
        self._pending = trigger
        if self._timer is not None:
            self._timer.cancel()
        self._timer = asyncio.create_task(self._fire())

    async def _fire(self) -> None:
        await asyncio.sleep(self._debounce)
        self._timer = None  # past the debounce: new requests must not cancel this run
        async with self._lock:
            trigger, self._pending = self._pending, None
            if trigger is None:
                return
            try:
                await self._run(trigger)
            except Exception:
                log.exception("turn failed for %s", trigger)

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
