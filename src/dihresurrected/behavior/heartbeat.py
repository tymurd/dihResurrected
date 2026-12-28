"""Random wakeups: the bot gets a turn now and then even when nobody talks.

The gap between wakeups is drawn from an exponential distribution, so they feel irregular
(sometimes 20 minutes apart, sometimes 6 hours) but average heartbeat_mean_hours. A wakeup that
lands in quiet hours is dropped and another gap is drawn from there, so the first wakeup of the
morning is just as random as the rest (not piled up at the end of quiet hours). The next wakeup
time is kept in the kv table, so restarting the bot doesn't reset the clock.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .triggers import Trigger

log = logging.getLogger(__name__)

KV_KEY = "heartbeat_at"


def _minutes(text: str) -> int:
    """'8' -> 480, '8:30' -> 510 (minutes after midnight)."""
    h, _, m = text.strip().partition(":")
    hours, minutes = int(h), int(m or 0)
    if not (0 <= hours < 24 and 0 <= minutes < 60):
        raise ValueError(f"bad time of day: {text!r}")
    return hours * 60 + minutes


def parse_quiet_hours(spec: str) -> tuple[int, int] | None:
    """'0:00-8:30' -> (0, 510), in minutes after midnight; '2-9' works too.

    '23-7' wraps past midnight. '' or 'off' -> None.
    """
    spec = (spec or "").strip().lower()
    if spec in ("", "off", "none"):
        return None
    start, end = (_minutes(x) for x in spec.split("-"))
    return None if start == end else (start, end)


def in_quiet_hours(local: datetime, quiet: tuple[int, int] | None) -> bool:
    if quiet is None:
        return False
    start, end = quiet
    t = local.hour * 60 + local.minute
    return start <= t < end if start < end else t >= start or t < end


def next_wakeup(
    now: datetime, mean_hours: float, quiet: tuple[int, int] | None, rng: random.Random
) -> datetime:
    """now (aware) + a random gap. Wakeups in quiet hours are dropped: draw again from there."""
    at = now
    for _ in range(10_000):  # each draw moves forward, so this ends long before the cap
        at += timedelta(hours=rng.expovariate(1 / mean_hours))
        if not in_quiet_hours(at.astimezone(now.tzinfo), quiet):
            return at
    return at


class Heartbeat:
    """Sleeps until the next wakeup, asks for a heartbeat turn, repeats."""

    def __init__(
        self,
        settings: Any,
        store: Any,
        request: Callable[[Trigger], None],
        rng: random.Random | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.tz = ZoneInfo(settings.tz)
        self.mean = settings.heartbeat_mean_hours
        self.quiet = parse_quiet_hours(settings.quiet_hours)
        self.store = store
        self.request = request
        self.rng = rng or random.Random()
        self.clock = clock
        self._task: asyncio.Task | None = None

    def now(self) -> datetime:
        return self.clock().astimezone(self.tz)

    async def scheduled(self) -> datetime:
        """The saved wakeup time, or a fresh one if none is saved or it's already past."""
        now = self.now()
        saved = await self.store.kv_get(KV_KEY)
        if saved:
            at = datetime.fromisoformat(saved)
            if at > now:
                return at
        at = next_wakeup(now, self.mean, self.quiet, self.rng)
        await self.store.kv_set(KV_KEY, at.isoformat())
        log.info("next heartbeat at %s", at.astimezone(self.tz).strftime("%a %H:%M"))
        return at

    async def tick(self) -> None:
        """Fire the heartbeat and plan the next one."""
        await self.store.kv_set(KV_KEY, "")
        if not in_quiet_hours(self.now(), self.quiet):
            self.request(Trigger("heartbeat"))
        await self.scheduled()

    async def run(self) -> None:
        while True:
            try:
                at = await self.scheduled()
                # Short naps instead of one long sleep: stays right after a suspend.
                while (left := (at - self.now()).total_seconds()) > 0:
                    await asyncio.sleep(min(left, 600))
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # never let the heartbeat die quietly
                log.exception("heartbeat failed, trying again in a minute")
                with contextlib.suppress(Exception):  # the database may be what failed
                    await self.store.kv_set(KV_KEY, "")  # a bad saved value must not loop
                await asyncio.sleep(60)

    def start(self) -> None:
        self._task = asyncio.create_task(self.run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(BaseException):  # shutdown must go on regardless
                await self._task
