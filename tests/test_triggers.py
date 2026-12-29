import asyncio
from types import SimpleNamespace as NS

from dihresurrected.behavior.triggers import Trigger, TurnScheduler, is_addressed

BOT = NS(id=99)
BOT_ROLE = NS(id=500)


def msg(content="", mentions=(), reply_author=None, roles=()):
    ref = NS(resolved=NS(author=NS(id=reply_author))) if reply_author else None
    return NS(
        content=content,
        mentions=list(mentions),
        role_mentions=list(roles),
        guild=NS(self_role=BOT_ROLE),
        reference=ref,
    )


def test_is_addressed():
    assert is_addressed(msg(mentions=[BOT]), BOT, [])
    assert is_addressed(msg(reply_author=99), BOT, [])
    assert is_addressed(msg(roles=[BOT_ROLE]), BOT, [])
    assert not is_addressed(msg(roles=[NS(id=501)]), BOT, [])
    assert not is_addressed(msg(reply_author=5), BOT, [])
    assert is_addressed(msg("yo DIH what's up"), BOT, ["dih"])
    assert not is_addressed(msg("dihydrogen monoxide"), BOT, ["dih"])
    assert not is_addressed(msg("hello"), BOT, ["dih", ""])


async def test_scheduler_debounces_burst_into_one_turn():
    ran = []

    async def run(t):
        ran.append(t.message_id)

    s = TurnScheduler(run, debounce=0.02)
    for i in range(3):
        s.request(Trigger("addressed", i))
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)
    await s.drain()
    assert ran == [2]


async def test_scheduler_runs_followup_after_running_turn():
    ran, gate = [], asyncio.Event()

    async def run(t):
        ran.append(t.message_id)
        if t.message_id == 1:
            await gate.wait()

    s = TurnScheduler(run, debounce=0.01)
    s.request(Trigger("addressed", 1))
    await asyncio.sleep(0.03)  # turn 1 is now running
    s.request(Trigger("addressed", 2))  # must not cancel turn 1
    await asyncio.sleep(0.03)
    gate.set()
    await asyncio.sleep(0.03)
    await s.drain()
    assert ran == [1, 2]


async def test_shutdown_drops_unstarted_turn_and_ignores_new_requests():
    ran = []

    async def run(t):
        ran.append(t.message_id)

    s = TurnScheduler(run, debounce=0.05)
    s.request(Trigger("addressed", 1))  # still in debounce
    await s.shutdown()
    s.request(Trigger("addressed", 2))  # after shutdown: ignored
    await asyncio.sleep(0.1)
    assert ran == []


async def test_shutdown_waits_for_running_turn():
    done = []

    async def run(t):
        await asyncio.sleep(0.05)
        done.append(t.message_id)

    s = TurnScheduler(run, debounce=0.01)
    s.request(Trigger("addressed", 1))
    await asyncio.sleep(0.02)  # turn is running
    await s.shutdown()
    assert done == [1]


async def test_shutdown_gives_up_after_timeout():
    async def run(t):
        await asyncio.sleep(10)

    s = TurnScheduler(run, debounce=0.01)
    s.request(Trigger("addressed", 1))
    await asyncio.sleep(0.02)
    await asyncio.wait_for(s.shutdown(timeout=0.05), timeout=1)  # returns, doesn't hang
