"""Phase 5: chatter gate, engaged window, heartbeat, quiet hours, !shutup."""

import asyncio
import random
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

import pytest
from conftest import T0, FakeLLM, make_view, text

import dihresurrected.brain as brain_mod
from dihresurrected.behavior.heartbeat import (
    KV_KEY,
    Heartbeat,
    in_quiet_hours,
    next_wakeup,
    parse_quiet_hours,
)
from dihresurrected.behavior.triggers import Trigger, TurnScheduler
from dihresurrected.brain import GATE_TAIL, Brain
from dihresurrected.tools.registry import ToolRegistry


class Rng:
    """A predictable stand-in for random.Random. Gaps repeat the last one when they run out."""

    def __init__(self, value=0.5, gap_hours=1.0, gaps=None):
        self.value = value
        self.gaps = list(gaps or [gap_hours])

    def random(self):
        return self.value

    def expovariate(self, _rate):
        return self.gaps.pop(0) if len(self.gaps) > 1 else self.gaps[0]


# --- scheduler ------------------------------------------------------------------


async def test_burst_keeps_the_strongest_trigger():
    ran = []

    async def run(t):
        ran.append(t)

    s = TurnScheduler(run, debounce=0.02)
    s.request(Trigger("chatter", 1))
    s.request(Trigger("addressed", 2))
    s.request(Trigger("chatter", 3))  # weaker: doesn't replace the mention
    await asyncio.sleep(0.05)
    s.request(Trigger("chatter", 4))
    s.request(Trigger("chatter", 5))  # equal: the newest wins
    await asyncio.sleep(0.05)
    await s.drain()
    assert [(t.reason, t.message_id) for t in ran] == [("addressed", 2), ("chatter", 5)]


async def test_burst_that_never_pauses_still_runs_after_max_wait():
    ran = []

    async def run(t):
        ran.append(t.message_id)

    s = TurnScheduler(run, debounce=0.05, max_wait=0.1)
    for i in range(15):  # a message every 20 ms for 300 ms: the debounce never runs out
        s.request(Trigger("chatter", i))
        await asyncio.sleep(0.02)
    assert ran  # a turn ran mid-burst anyway
    await s.drain()


# --- quiet hours and wakeup times -----------------------------------------------


def test_quiet_hours():
    assert parse_quiet_hours("2-9") == (120, 540)
    assert parse_quiet_hours("0:00-8:30") == (0, 510)
    assert parse_quiet_hours("off") is None and parse_quiet_hours("") is None
    with pytest.raises(ValueError):
        parse_quiet_hours("2-25")
    with pytest.raises(ValueError):
        parse_quiet_hours("1:60-3")
    day = datetime(2026, 12, 28, 0, 0)
    q = parse_quiet_hours("0:00-8:30")
    assert in_quiet_hours(day, q)
    assert in_quiet_hours(day.replace(hour=8, minute=29), q)
    assert not in_quiet_hours(day.replace(hour=8, minute=30), q)
    assert not in_quiet_hours(day.replace(hour=23, minute=59), q)
    wrap = parse_quiet_hours("23-7")  # wraps past midnight
    assert in_quiet_hours(day.replace(hour=23), wrap)
    assert in_quiet_hours(day.replace(hour=3), wrap)
    assert not in_quiet_hours(day.replace(hour=12), wrap)


def test_next_wakeup_drops_quiet_hours():
    kyiv = ZoneInfo("Europe/Kyiv")
    now = datetime(2026, 12, 28, 12, 0, tzinfo=kyiv)
    assert next_wakeup(now, 2.5, parse_quiet_hours("2-9"), Rng(gap_hours=3)) == now + timedelta(
        hours=3
    )
    # 23:00 + 4h = 03:00 (dropped) + 3h = 06:00 (dropped) + 4.5h = 10:30
    late = datetime(2026, 12, 28, 23, 0, tzinfo=kyiv)
    assert next_wakeup(late, 2.5, parse_quiet_hours("2-9"), Rng(gaps=[4, 3, 4.5])) == datetime(
        2026, 12, 29, 10, 30, tzinfo=kyiv
    )


def test_mornings_are_not_piled_up_at_the_end_of_quiet_hours():
    rng = random.Random(2)
    start = datetime(2026, 12, 28, 23, 0, tzinfo=UTC)
    firsts = [next_wakeup(start, 2.5, parse_quiet_hours("2-9"), rng) for _ in range(2000)]
    morning = [t for t in firsts if t.day == 29 and t.hour >= 9]
    early = sum(t.hour == 9 for t in morning) / len(morning)
    assert all(not in_quiet_hours(t, parse_quiet_hours("2-9")) for t in firsts)
    assert early < 0.5  # with the old "move to 09:00" rule this was ~100%


def test_wakeup_gaps_average_the_mean():
    rng = random.Random(1)
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    gaps = [(next_wakeup(now, 2.5, None, rng) - now).total_seconds() / 3600 for _ in range(4000)]
    assert 2.3 < sum(gaps) / len(gaps) < 2.7


# --- heartbeat loop -------------------------------------------------------------


async def test_heartbeat_saves_its_schedule_and_fires(settings, store):
    now = [datetime(2026, 12, 28, 12, 0, tzinfo=UTC)]
    asked = []
    hb = Heartbeat(settings, store, asked.append, rng=Rng(gap_hours=2), clock=lambda: now[0])

    at = await hb.scheduled()
    assert at == now[0] + timedelta(hours=2)
    assert await store.kv_get(KV_KEY) == at.isoformat()
    # A restart (new Heartbeat, same store) keeps the saved time instead of rolling again.
    hb2 = Heartbeat(settings, store, asked.append, rng=Rng(gap_hours=5), clock=lambda: now[0])
    assert await hb2.scheduled() == at

    now[0] = at
    await hb2.tick()
    assert [t.reason for t in asked] == ["heartbeat"]
    assert datetime.fromisoformat(await store.kv_get(KV_KEY)) == at + timedelta(hours=5)

    now[0] = datetime(2026, 12, 29, 3, 0, tzinfo=UTC)  # quiet hours (2-9 UTC): no turn
    await hb2.tick()
    assert len(asked) == 1


# --- the brain: gate, engaged window, heartbeat turns ----------------------------


class Channel:
    def __init__(self, views):
        self.views = views
        self.sent = []

    def history(self, limit):
        async def gen():
            for v in reversed(self.views[-limit:]):
                yield v

        return gen()

    def get_partial_message(self, mid):
        return NS(id=mid)

    @asynccontextmanager
    async def typing(self):
        yield

    async def send(self, content, **kw):
        self.sent.append(content)


@pytest.fixture(autouse=True)
def fake_discord(monkeypatch):
    monkeypatch.setattr(brain_mod, "view_from_message", lambda v, self_id: v)

    async def no_sleep(_):
        pass

    real = brain_mod.send_reply
    monkeypatch.setattr(brain_mod, "send_reply", lambda *a, **k: real(*a, sleep=no_sleep, **k))


def brain(settings, store, llm, rng=None, minutes_after_t0=10):
    b = Brain(settings, store, llm, ToolRegistry(), rng=rng or Rng())
    b.now = lambda: T0 + timedelta(minutes=minutes_after_t0)
    return b


def chat(*, bot_spoke_at=None, n=5):
    views = [make_view(i) for i in range(n)]
    if bot_spoke_at is not None:
        views.insert(bot_spoke_at, make_view(bot_spoke_at, "dih", "hi", is_self=True))
        views.sort(key=lambda v: v.created_at)
    return views


async def test_chatter_outside_engaged_window_needs_the_roll(settings, store):
    llm = FakeLLM()
    b = brain(settings, store, llm, rng=Rng(value=0.9))  # 0.9 >= gate_chance: no roll
    res = await b.run_turn(Channel(chat()), 99, Trigger("chatter", 1004, "alice"))
    assert res.silent and llm.calls == []


async def test_gate_none_sends_nothing(settings, store):
    llm = FakeLLM(text("none"))
    b = brain(settings, store, llm, rng=Rng(value=0.01))  # roll passes
    ch = Channel(chat(bot_spoke_at=2))
    res = await b.run_turn(ch, 99, Trigger("chatter", 1004, "alice"))
    assert res.silent and ch.sent == [] and len(llm.calls) == 1
    assert llm.calls[0]["tool_choice"] == "none"
    prompt = llm.calls[0]["messages"][1]["content"]
    assert prompt.endswith(f"You wrote 1 of the last 6 messages.\n{GATE_TAIL}")


async def test_gate_reply_runs_a_turn_on_the_same_cached_prefix(settings, store):
    llm = FakeLLM(text("Reply."), text("lol same"))
    b = brain(settings, store, llm, rng=Rng(value=0.01))
    ch = Channel(chat())
    await b.run_turn(ch, 99, Trigger("chatter", 1004, "alice"))
    assert ch.sent == ["lol same"]
    gate, turn = (c["messages"] for c in llm.calls)
    assert gate[0] == turn[0]  # same system message
    head = gate[1]["content"].split("\n---\n")[0]
    assert turn[1]["content"].split("\n---\n")[0] == head  # same transcript, only the tail differs
    assert "decided to jump into the conversation" in turn[1]["content"]


async def test_engaged_skips_the_roll(settings, store):
    llm = FakeLLM(text("react"), text(""))
    # The bot spoke at minute 3; now is minute 10, inside the 10-minute window.
    b = brain(settings, store, llm, rng=Rng(value=0.99))
    await b.run_turn(Channel(chat(bot_spoke_at=3)), 99, Trigger("chatter", 1004, "alice"))
    assert len(llm.calls) == 2  # gate ran without a roll, then a react turn
    assert "use the react tool" in llm.calls[1]["messages"][1]["content"]
    # 30 minutes later the window is over and the roll is back.
    llm2 = FakeLLM()
    b2 = brain(settings, store, llm2, rng=Rng(value=0.99), minutes_after_t0=30)
    await b2.run_turn(Channel(chat(bot_spoke_at=3)), 99, Trigger("chatter", 1004, "alice"))
    assert llm2.calls == []


async def test_quiet_hours_stop_unprompted_turns_but_not_mentions(settings, store):
    settings.quiet_hours = "11-13"  # T0 is 12:00 UTC
    llm = FakeLLM(text("hey"))
    b = brain(settings, store, llm, rng=Rng(value=0.0))
    ch = Channel(chat())
    assert (await b.run_turn(ch, 99, Trigger("chatter", 1004, "alice"))).silent
    assert (await b.run_turn(ch, 99, Trigger("heartbeat"))).silent
    await b.run_turn(ch, 99, Trigger("addressed", 1004, "alice"))
    assert ch.sent == ["hey"]


async def test_heartbeat_waits_for_a_quiet_chat(settings, store):
    llm = FakeLLM(text("anyone alive"))
    ch = Channel(chat())  # last message at minute 4
    busy = brain(settings, store, llm, minutes_after_t0=10)
    assert (await busy.run_turn(ch, 99, Trigger("heartbeat"))).silent and llm.calls == []
    idle = brain(settings, store, llm, minutes_after_t0=60)
    await idle.run_turn(ch, 99, Trigger("heartbeat"))
    assert ch.sent == ["anyone alive"]
    assert "quiet since Sat 12:04" in llm.calls[0]["messages"][1]["content"]


# --- !shutup / !wake ------------------------------------------------------------


async def test_shutup_and_wake(settings, store):
    from dihresurrected.discord_io.client import Bot

    settings.admin_user_id = 7
    bot = Bot(settings)
    bot.store = store
    reactions = []

    def msg(content, author_id):
        async def add_reaction(e):
            reactions.append(e)

        return NS(content=content, author=NS(id=author_id), add_reaction=add_reaction)

    assert not await bot._admin_command(msg("!shutup", 8))  # not the admin: just chat
    assert not await bot.muted()
    assert await bot._admin_command(msg("  !SHUTUP ", 7))
    until = datetime.fromisoformat(await store.kv_get("muted_until"))
    assert timedelta(hours=1.9) < until - datetime.now(UTC) <= timedelta(hours=2)
    assert await bot.muted()
    assert await bot._admin_command(msg("!wake", 7))
    assert not await bot.muted()
    assert reactions == ["🤐", "👍"]
    await store.kv_set("muted_until", (datetime.now(UTC) - timedelta(minutes=1)).isoformat())
    assert not await bot.muted()  # expired


async def test_gate_asks_for_no_reasoning(settings, store):
    llm = FakeLLM(text("none"))
    b = brain(settings, store, llm, rng=Rng(value=0.01))
    await b.run_turn(Channel(chat()), 99, Trigger("chatter", 1004, "alice"))
    assert llm.calls[0]["reasoning"] == settings.gate_reasoning == "off"
