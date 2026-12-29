"""Regression tests for the code review findings (one section per finding)."""

import asyncio
import io
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS

import discord
import httpx
import pytest
from conftest import FakeLLM, calls, text
from PIL import Image

from dihresurrected.behavior.triggers import Trigger, TurnScheduler
from dihresurrected.discord_io import media
from dihresurrected.discord_io.archive import CATCHUP_KEY, DONE_KEY, backfill, catchup_start
from dihresurrected.discord_io.history import Media, MsgView, stored_text, view_from_message
from dihresurrected.discord_io.media import Budget, MediaReader, check_pixels
from dihresurrected.llm.agent import Agent
from dihresurrected.llm.client import OpenRouterClient
from dihresurrected.llm.vision import Vision
from dihresurrected.storage.db import snowflake_at
from dihresurrected.tools import memory as memory_mod
from dihresurrected.tools import web
from dihresurrected.tools.archive import search_messages, show_message
from dihresurrected.tools.memory import memory_edit, memory_index, memory_save
from dihresurrected.tools.registry import ToolContext, ToolRegistry, coerce
from dihresurrected.tools.web import is_public, open_link, pinned_request

CDN = "https://cdn.discordapp.com/attachments/1/2/"


# --- text written next to a tool call is not lost ------------------------------------


async def test_text_next_to_a_tool_call_is_sent():
    reg = ToolRegistry()

    @reg.tool
    async def react(ctx: ToolContext, ref: str, emoji: str) -> str:
        """React."""
        return "reacted"

    step1 = calls(("react", '{"ref": "#a1", "emoji": "💀"}'))
    step1.content = "lmao yeah"
    res = await Agent(FakeLLM(step1, text("")), reg).run([], ToolContext())
    assert res.text == "lmao yeah" and not res.silent


# --- tool arguments are type-checked ----------------------------------------------------


def test_coerce():
    assert coerce("false", {"type": "boolean"}) is False
    assert coerce("True", {"type": "boolean"}) is True
    assert coerce(1, {"type": "boolean"}) is True
    assert coerce("10", {"type": "integer"}) == 10
    assert coerce(3.0, {"type": "integer"}) == 3
    assert coerce(5, {"type": "string"}) == "5"
    assert coerce(["1", 2], {"type": "array", "items": {"type": "integer"}}) == [1, 2]
    for value, kind in (
        ("maybe", "boolean"),
        ("ten", "integer"),
        (True, "integer"),
        ({}, "string"),
    ):
        with pytest.raises(ValueError):
            coerce(value, {"type": kind})


async def test_null_arguments_use_the_default(ctx):
    from dihresurrected.tools import registry

    ctx.channel = NS(pins=lambda limit: _no_pins())
    assert await registry.call("pinned_messages", '{"limit": null}', ctx) == "nothing is pinned"


async def _no_pins():
    return
    yield


async def test_quoted_false_does_not_overwrite_a_note(ctx):
    from dihresurrected.tools import registry

    await memory_save(ctx, "bob", "about bob", "precious")
    out = await registry.call(
        "memory_save",
        '{"name": "bob", "description": "d", "content": "lost", "overwrite": "false"}',
        ctx,
    )
    assert "already exists" in out
    assert "error: bad value for pinned_messages.limit" in await registry.call(
        "pinned_messages", '{"limit": "lots"}', ctx
    )


async def test_overwrite_keeps_the_old_note_in_the_trash(ctx, settings):
    await memory_save(ctx, "bob", "about bob", "precious")
    await memory_save(ctx, "bob", "about bob", "new", overwrite=True)
    trashed = list((settings.memory_dir / ".trash").glob("bob-*.md"))
    assert len(trashed) == 1 and "precious" in trashed[0].read_text()


async def test_memory_edit_keeps_the_description_short(ctx):
    await memory_save(ctx, "bob", "about bob", "body")
    out = await memory_edit(ctx, "bob", "description: about bob", "description: " + "x" * 300)
    assert "description would be over" in out


def test_memory_index_says_when_notes_are_hidden(settings, monkeypatch):
    monkeypatch.setattr(memory_mod, "MAX_INDEX_ENTRIES", 2)
    for name in ("a", "b", "c"):
        (settings.memory_dir / f"{name}.md").write_text(f"---\ndescription: {name}\n---\n\nx")
    assert memory_index(settings.memory_dir).endswith(
        "(1 more notes not listed here; memory_search finds them)"
    )


# --- link previews loading are not edits -----------------------------------------------


def test_stored_text_leaves_out_link_previews():
    v = MsgView(
        id=1,
        author="alice",
        is_self=False,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        content="lol https://tenor.com/view/cat-dance-gif-1",
        attachments=("gif: a cat dances", "image: cat.png"),
        media=(
            Media("embed_image", "gif", CDN + "t.mp4", "video/mp4", hint="cat dance"),
            Media("attachment", "cat.png", CDN + "cat.png", "image/png"),
        ),
    )
    assert stored_text(v) == "lol https://tenor.com/view/cat-dance-gif-1 (image: cat.png)"


async def test_preview_arriving_records_no_edit(store):
    before = "lol https://x.test"
    await store.remember_message(5, "alice", before)
    # Discord's MESSAGE_UPDATE with the embed: stored_text is unchanged -> no edit line
    assert not await store.record_edit(5, "alice", None, before, datetime.now(UTC))


# --- media: limits, timeouts, budget ----------------------------------------------------


def png(size=(64, 64)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (10, 200, 30)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def cdn():
    files: dict[str, bytes] = {}
    hits: list[str] = []

    def handler(req):
        hits.append(str(req.url))
        name = str(req.url).rsplit("/", 1)[-1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return NS(
        files=files, hits=hits, http=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


def att(name, ct):
    return Media("attachment", name, CDN + name, ct)


def test_huge_images_are_refused_before_decoding():
    check_pixels(6000, 6000)
    with pytest.raises(ValueError):
        check_pixels(13000, 13000)


async def test_huge_image_becomes_a_note(store, cdn, settings, monkeypatch):
    monkeypatch.setattr(media, "MAX_PIXELS", 1000)  # 64x64 = 4096 pixels: "huge"
    cdn.files["big.png"] = png()
    llm = FakeLLM()
    r = MediaReader(store, cdn.http, Vision(llm), settings)
    b = Budget(8)
    assert await r.describe(att("big.png", "image/png"), b) == "image: big.png, couldn't open it"
    assert b.left == 8 and llm.calls == []  # a file that can't be opened costs no vision call


async def test_slow_decode_gives_up(store, cdn, settings, monkeypatch):
    import time

    monkeypatch.setattr(media, "DECODE_TIMEOUT", 0.05)
    monkeypatch.setattr(media, "image_frames", lambda data: time.sleep(0.3) or [b""])
    cdn.files["slow.png"] = png()
    r = MediaReader(store, cdn.http, Vision(FakeLLM()), settings)
    out = await r.describe(att("slow.png", "image/png"), Budget(8))
    assert out == "image: slow.png, took too long to open"


async def test_timed_out_decode_keeps_its_slot_until_it_really_ends(
    store, cdn, settings, monkeypatch
):
    import threading

    monkeypatch.setattr(media, "DECODE_TIMEOUT", 0.05)
    release = threading.Event()
    monkeypatch.setattr(media, "image_frames", lambda data: release.wait(5) and [b""])
    cdn.files["slow.png"] = png()
    r = MediaReader(store, cdn.http, Vision(FakeLLM()), settings)
    for _ in range(media.DECODE_CONCURRENCY):
        assert "took too long" in await r.describe(att("slow.png", "image/png"), Budget(8))
    assert r._decode_sem.locked()  # the stuck threads still hold every slot
    release.set()
    await asyncio.sleep(0.2)
    assert not r._decode_sem.locked()


async def test_waiters_get_the_caption_even_if_caching_fails(store, cdn, settings, monkeypatch):
    cdn.files["a.png"] = cdn.files["b.png"] = png()

    async def broken(key, caption):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(store, "caption_set", broken)
    r = MediaReader(store, cdn.http, Vision(FakeLLM(text("green"))), settings)
    b = Budget(8)
    out = await asyncio.wait_for(
        asyncio.gather(
            r.describe(att("a.png", "image/png"), b), r.describe(att("b.png", "image/png"), b)
        ),
        2,
    )
    assert out == ["image: green", "image: green"]


async def test_same_new_image_twice_in_a_turn_is_described_once(store, cdn, settings):
    cdn.files["a.png"] = cdn.files["b.png"] = png()
    llm = FakeLLM(text("a green square"))
    r = MediaReader(store, cdn.http, Vision(llm), settings)
    b = Budget(8)
    out = await asyncio.gather(
        r.describe(att("a.png", "image/png"), b), r.describe(att("b.png", "image/png"), b)
    )
    assert out == ["image: a green square", "image: a green square"]
    assert len(llm.calls) == 1 and b.left == 7


async def test_video_is_not_downloaded_without_budget(store, cdn, settings):
    r = MediaReader(store, cdn.http, Vision(FakeLLM()), settings)
    out = await r.describe(att("clip.mp4", "video/mp4"), Budget(0))
    assert out == "video: clip.mp4, not watched" and cdn.hits == []


# --- open_link: pinned to the checked address, IPv6 forms, total time limit ----------------


@pytest.mark.parametrize(
    "ip,ok",
    [
        ("::127.0.0.1", False),  # IPv4-compatible
        ("64:ff9b::a00:1", False),  # NAT64 of 10.0.0.1
        ("64:ff9b::5db8:d822", True),  # NAT64 of a public address
        ("2002:7f00:1::", False),  # 6to4 of 127.0.0.1
        ("fec0::1", False),  # site-local
        ("64:ff9b:1:a00:1::808:808", False),  # local-use NAT64 (/48), IPv4 in the middle bits
        ("2606:4700:4700::1111", True),
    ],
)
def test_is_public_ipv6_forms(ip, ok):
    assert is_public(ip) is ok


def test_pinned_request():
    url, headers, ext = pinned_request("https://example.com:8443/a?b=1", "93.184.216.34")
    assert url == "https://93.184.216.34:8443/a?b=1"
    assert headers == {"Host": "example.com:8443", "Connection": "close"}
    assert ext == {"sni_hostname": "example.com"}
    url, headers, ext = pinned_request("http://example.com/", "2606:4700::1")
    assert url == "http://[2606:4700::1]/" and headers["Host"] == "example.com" and ext == {}
    _, headers, ext = pinned_request("https://bücher.de/", "93.184.216.34")  # IDN
    assert headers["Host"] == "xn--bcher-kva.de" and ext == {"sni_hostname": "xn--bcher-kva.de"}
    _, headers, _ = pinned_request("http://[2606:4700::9]:81/", "2606:4700::9")
    assert headers["Host"] == "[2606:4700::9]:81"


async def test_open_link_tries_the_next_address(ctx, monkeypatch):
    async def resolve(host):
        return ["93.184.216.34", "93.184.216.35"]

    monkeypatch.setattr(web, "resolve", resolve)

    def handler(req):
        if req.url.host == "93.184.216.34":
            raise httpx.ConnectError("dead", request=req)
        return httpx.Response(200, text="from the second", headers={"content-type": "text/plain"})

    ctx.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await open_link(ctx, "http://example.com/") == "from the second"


async def test_open_link_connects_to_the_checked_address(ctx, monkeypatch):
    lookups = []

    async def resolve(host):
        lookups.append(host)
        return ["93.184.216.34"] if len(lookups) == 1 else ["127.0.0.1"]  # a rebinding DNS

    monkeypatch.setattr(web, "resolve", resolve)
    seen = []

    def handler(req):
        seen.append((req.url.host, req.headers["host"]))
        return httpx.Response(200, text="hello", headers={"content-type": "text/plain"})

    ctx.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await open_link(ctx, "http://example.com/") == "hello"
    assert lookups == ["example.com"] and seen == [("93.184.216.34", "example.com")]


async def test_open_link_gives_up_on_a_dripping_server(ctx, monkeypatch):
    async def resolve(host):
        return ["93.184.216.34"]

    monkeypatch.setattr(web, "resolve", resolve)
    monkeypatch.setattr(web, "FETCH_TIMEOUT", 0.1)

    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.02)
                yield b"x"

    def handler(req):
        return httpx.Response(200, stream=Drip(), headers={"content-type": "text/plain"})

    ctx.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert "took over" in await open_link(ctx, "http://example.com/")


# --- turns: time limit and !shutup cancelling --------------------------------------------


async def test_turn_time_limit_frees_the_scheduler():
    ran = []

    async def run(t):
        if t.message_id == 1:
            await asyncio.sleep(10)
        ran.append(t.message_id)

    s = TurnScheduler(run, debounce=0.01, turn_timeout=0.05)
    s.request(Trigger("addressed", 1))
    await asyncio.sleep(0.03)
    s.request(Trigger("addressed", 2))
    await asyncio.sleep(0.15)
    await s.drain()
    assert ran == [2]


async def test_cancel_stops_the_running_turn_and_the_scheduler_keeps_working():
    ran = []

    async def run(t):
        if t.message_id == 1:
            await asyncio.sleep(10)
        ran.append(t.message_id)

    s = TurnScheduler(run, debounce=0.01)
    s.request(Trigger("addressed", 1))
    await asyncio.sleep(0.03)
    s.cancel()
    await asyncio.sleep(0.01)
    s.request(Trigger("addressed", 2))
    await asyncio.sleep(0.05)
    await s.drain()
    assert ran == [2]


async def test_shutup_cancels_turns(settings, store):
    from dihresurrected.discord_io.client import Bot

    settings.admin_user_id = 7
    bot = Bot(settings)
    bot.store = store
    cancelled = []
    bot.scheduler = NS(cancel=lambda: cancelled.append(True))

    async def add_reaction(e):
        pass

    await bot._admin_command(NS(content="!shutup", author=NS(id=7), add_reaction=add_reaction))
    assert cancelled == [True]


# --- archive: interrupted catch-up, offline deletions/edits, dates, refs --------------------


class Channel:
    def __init__(self, ids, fail_after=None, fetch=None):
        self.msgs = [NS(id=i, author=NS(display_name="u"), text=f"m{i}") for i in ids]
        self.fail_after = fail_after

    def history(self, limit=None, after=None, before=None, oldest_first=False):
        picked = sorted(
            (
                m
                for m in self.msgs
                if (not after or m.id > after.id) and (not before or m.id < before.id)
            ),
            key=lambda m: m.id,
            reverse=not oldest_first,
        )
        fail = self.fail_after

        async def gen():
            for n, m in enumerate(picked):
                if fail is not None and n == fail:
                    raise discord.HTTPException(NS(status=500, reason="x"), "x")
                yield m

        return gen()


async def test_interrupted_catchup_is_finished_next_time(store, monkeypatch):
    import dihresurrected.discord_io.archive as archive_mod

    monkeypatch.setattr(archive_mod, "BATCH", 10)
    await store.archive_many([(i, "u", f"m{i}") for i in range(1, 101)])
    await store.kv_set(DONE_KEY, "1")
    # Offline for 200 messages; catch-up dies after 50 of them.
    start = await catchup_start(store)
    await backfill(Channel(range(1, 301), fail_after=50), store, lambda m: m.text, start)
    # Live messages arrive and move the newest stored id far ahead.
    await store.archive_many([(i, "u", f"m{i}") for i in range(301, 311)])
    start = await catchup_start(store)
    assert start == 150  # not 310: the unfinished catch-up is remembered
    await backfill(Channel(range(1, 311)), store, lambda m: m.text, start)
    async with store.db.execute("SELECT COUNT(*) FROM messages") as cur:
        assert (await cur.fetchone())[0] == 310
    assert await store.kv_get(CATCHUP_KEY) == ""


async def test_full_pass_runs_even_if_catching_up_fails(store):
    await store.archive_many([(5, "u", "m5")])

    class Half(Channel):
        def history(self, limit=None, after=None, before=None, oldest_first=False):
            if after is not None:  # catching up breaks every time
                raise discord.HTTPException(NS(status=500, reason="x"), "x")
            return super().history(limit, after, before, oldest_first)

    def text_of(m):
        if m.id == 3:
            raise ValueError("odd message")
        return m.text

    await backfill(Half(range(1, 8)), store, text_of, newest=5)
    async with store.db.execute("SELECT message_id FROM messages ORDER BY message_id") as cur:
        assert [r[0] for r in await cur.fetchall()] == [1, 2, 4, 5, 6, 7]  # 3 skipped, not fatal
    assert await store.kv_get(DONE_KEY) == "1"


async def test_heartbeat_survives_errors(settings, monkeypatch):
    from dihresurrected.behavior import heartbeat as hb_mod

    asked = []
    failures = [RuntimeError("db is locked"), RuntimeError("still locked")]

    real_sleep = asyncio.sleep

    class Store:  # like aiosqlite, every call gives the event loop a turn
        async def kv_get(self, key):
            await real_sleep(0)
            if failures:
                raise failures.pop(0)
            return ""

        async def kv_set(self, key, value):
            await real_sleep(0)
            if failures:
                raise failures.pop(0)  # the error handler's own write fails too

    monkeypatch.setattr(hb_mod.asyncio, "sleep", lambda s: real_sleep(0))
    ticks = iter(range(10**6))
    hb = hb_mod.Heartbeat(
        settings,
        Store(),
        asked.append,
        clock=lambda: (
            datetime(2026, 12, 28, 12, 0, tzinfo=UTC) + timedelta(seconds=next(ticks))
        ),  # time moves on with every look at the clock
    )
    hb.mean = 1e-9  # wake up immediately
    hb.start()
    for _ in range(50):
        await real_sleep(0.01)
        if asked:
            break
    await hb.stop()
    assert asked and asked[0].reason == "heartbeat"


async def test_show_message_checks_discord(ctx, store, monkeypatch):
    import dihresurrected.tools.archive as archive_tools

    await store.archive_many([(10, "amy", "old text"), (11, "bob", "gone")])
    monkeypatch.setattr(
        archive_tools,
        "view_from_message",
        lambda m, self_id: MsgView(
            id=m.id, author="amy", is_self=False, created_at=datetime.now(UTC), content=m.content
        ),
    )

    async def fetch_message(mid):
        if mid == 11:
            raise discord.NotFound(NS(status=404, reason="nf"), "Unknown Message")
        return NS(id=mid, author=NS(display_name="amy"), content="edited while offline")

    ctx.channel = NS(id=1, guild=NS(id=2), fetch_message=fetch_message)
    out = await show_message(ctx, f"#{await store.ref_for(10)}", context=0)
    assert "edited while offline" in out and await store.message_text(10) == "edited while offline"
    out = await show_message(ctx, f"#{await store.ref_for(11)}")
    assert "was deleted" in out and (await store.search_messages("gone"))[0] == 0


async def test_far_future_dates_are_a_clean_error(ctx):
    assert "years 2015 to 2080" in await search_messages(ctx, query="x", after="2099-01-01")
    assert "years 2015 to 2080" in await search_messages(ctx, query="x", before="2001-01-01")
    snowflake_at(datetime(2080, 12, 31, tzinfo=UTC))  # still fits


async def test_concurrent_ref_for_agrees(store):
    a, b = await asyncio.gather(store.ref_for(42), store.ref_for(42))
    assert a == b


# --- llm client edge cases -----------------------------------------------------------------


async def test_client_counts_calls_without_usage_and_survives_no_choices(settings):
    client = OpenRouterClient(settings)

    async def create(**kw):
        return NS(usage=None, choices=[])

    client._client = NS(chat=NS(completions=NS(create=create)))
    res = await client.chat([{"role": "user", "content": "hi"}])
    assert res.content is None and res.usage.calls == 1


# --- audit fixes ---------------------------------------------------------------------------


async def test_reconnect_fills_the_gap_even_while_a_copy_is_running(settings, store, monkeypatch):
    from dihresurrected.discord_io.client import Bot

    bot = Bot(settings)
    bot.store = store
    monkeypatch.setattr(bot, "_archive_text", lambda m: m.text)
    channel = Channel(range(1, 11))
    monkeypatch.setattr(bot, "get_channel", lambda _: channel)
    await bot.on_ready()  # first start: copies 1-10
    await bot._archive_task

    await bot.on_disconnect()
    channel = Channel(range(1, 21))
    await store.archive_many([(20, "u", "m20")])  # live message right after the reconnect
    await bot.on_disconnect()  # a second drop before on_ready must not move the start
    running = asyncio.create_task(asyncio.sleep(0.02))
    bot._archive_task = running
    await bot.on_ready()
    await bot._archive_task
    assert running.done()
    assert [i for i in range(1, 21) if await store.message_text(i) is None] == []


async def test_stuck_decodes_do_not_block_later_media(store, settings, monkeypatch):
    import threading

    monkeypatch.setattr(media, "DECODE_TIMEOUT", 0.05)
    r = MediaReader(store, None, Vision(FakeLLM()), settings)
    release = threading.Event()
    # Two get a slot and hang, two wait for one: all give up.
    waits = [r._decode(release.wait, 5) for _ in range(media.DECODE_CONCURRENCY + 2)]
    out = await asyncio.wait_for(asyncio.gather(*waits, return_exceptions=True), 1)
    assert all(isinstance(e, media.Failed) for e in out)
    monkeypatch.setattr(media, "DECODE_TIMEOUT", 60)
    with pytest.raises(media.Failed):  # at once, not after another 60 seconds
        await asyncio.wait_for(r._decode(lambda: 1), 1)
    release.set()
    await asyncio.sleep(0.1)
    assert await r._decode(lambda: 1) == 1  # the slots came back


async def test_newest_media_get_the_budget_and_few_files_are_open(store, settings, monkeypatch):
    r = MediaReader(store, None, Vision(FakeLLM(*[text("seen")] * 8)), settings)
    active = peak = 0
    real = r._describe

    async def counted(m, budget):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            return await real(m, budget)
        finally:
            active -= 1

    async def download(url, limit):
        await asyncio.sleep(0.001)
        return url.encode()

    monkeypatch.setattr(r, "_describe", counted)
    monkeypatch.setattr(r, "_download", download)
    monkeypatch.setattr(media, "image_frames", lambda data: [data])
    now = datetime.now(UTC)
    views = [MsgView(i, "u", False, now, media=(att(f"{i}.png", "image/png"),)) for i in range(30)]
    out = await r.describe_views(views)
    assert [v.id for v in out] == list(range(30))
    assert [v.id for v in out if v.attachments == ("image: seen",)] == list(range(22, 30))
    assert peak == media.CONCURRENCY


def forward():
    snap = NS(
        content="big news",
        attachments=[NS(filename="a.png", url=CDN + "a.png", content_type="image/png", size=1)],
        stickers=[],
        embeds=[],
    )
    return NS(
        id=5,
        type=discord.MessageType.default,
        author=NS(id=1, display_name="alice"),
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        clean_content="",
        reference=NS(message_id=4),
        message_snapshots=[snap],
        reactions=[],
        edited_at=None,
    )


def test_forwarded_message_shows_its_text_and_media():
    v = view_from_message(forward(), 0)
    assert stored_text(v) == "(forwarded) big news (image: a.png)"
    assert v.reply_to_id is None


async def test_only_real_edits_are_recorded(settings, store):
    from dihresurrected.discord_io.client import Bot

    bot = Bot(settings)
    bot.store = store
    msg = forward()
    payload = NS(channel_id=settings.channel_id, message=msg, cached_message=None)
    await bot.on_raw_message_edit(payload)  # pinned: Discord sends an update without edited_at
    assert await store.events_since(0) == []
    msg.edited_at = datetime.now(UTC)
    await bot.on_raw_message_edit(payload)
    assert len(await store.events_since(0)) == 1


async def test_search_skips_messages_without_text(store):
    await store.archive_many([(1, "bob", "hi"), (2, "bob", "")])
    assert await store.search_messages(author="bob") == (1, [(1, "bob", "hi")])
