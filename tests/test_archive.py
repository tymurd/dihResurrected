"""The searchable archive: full-text search, backfilling history, and the two tools."""

from datetime import UTC, datetime
from types import SimpleNamespace as NS

import aiosqlite
import discord
import pytest

from dihresurrected.discord_io.archive import CURSOR_KEY, DONE_KEY, backfill
from dihresurrected.storage.db import Store, snowflake_at
from dihresurrected.tools.archive import search_messages, show_message

DAY1 = datetime(2026, 3, 14, 12, 0, tzinfo=UTC)
DAY2 = datetime(2026, 3, 20, 12, 0, tzinfo=UTC)


def mid(day: datetime, n: int) -> int:
    return snowflake_at(day) + n


@pytest.fixture
async def archive(store):
    await store.archive_many(
        [
            (mid(DAY1, 1), "alice", "pineapple on pizza is a crime"),
            (mid(DAY1, 2), "Bob", "pineapple pizza is actually good"),
            (mid(DAY1, 3), "Тарас", "Привіт, як справи?"),
            (mid(DAY2, 1), "alice", "ok I was wrong, pineapple pizza slaps"),
            (mid(DAY2, 2), "bob", "lol ok"),
        ]
    )
    return store


# --- search ----------------------------------------------------------------------


async def test_search_words_phrases_and_case(archive):
    total, rows = await archive.search_messages("PIZZA pineapple")
    assert total == 3 and rows[0][2].startswith("ok I was wrong")  # newest first
    _, rows = await archive.search_messages('"pizza is"')
    assert {r[1] for r in rows} == {"alice", "Bob"}
    _, rows = await archive.search_messages("СПРАВИ")  # Cyrillic, other case
    assert rows[0][1] == "Тарас"
    _, rows = await archive.search_messages("ok")  # short words skip the index but still work
    assert {r[2] for r in rows} == {"ok I was wrong, pineapple pizza slaps", "lol ok"}


async def test_search_filters(archive):
    total, _ = await archive.search_messages("", author="BOB")
    assert total == 2  # "Bob" and "bob"
    _, rows = await archive.search_messages("тарас")
    assert rows == []  # the query searches text, not names
    _, rows = await archive.search_messages("", author="тар")
    assert rows[0][2] == "Привіт, як справи?"
    total, _ = await archive.search_messages("pizza", after_id=snowflake_at(DAY2))
    assert total == 1
    total, rows = await archive.search_messages("pizza", before_id=snowflake_at(DAY2), limit=1)
    assert total == 2 and len(rows) == 1


async def test_index_follows_edits_and_deletes(archive):
    m = mid(DAY2, 2)
    await archive.record_edit(m, "bob", None, "never mind, cereal is soup", DAY2)
    assert (await archive.search_messages("lol"))[0] == 0
    assert (await archive.search_messages("cereal soup"))[0] == 1
    await archive.record_delete(m, None, None, DAY2)
    assert (await archive.search_messages("cereal"))[0] == 0


async def test_messages_stored_before_search_existed_get_indexed(tmp_path):
    path = tmp_path / "old.db"
    async with aiosqlite.connect(path) as db:  # a database from before this feature
        await db.execute(
            "CREATE TABLE messages (message_id INTEGER PRIMARY KEY, author TEXT, content TEXT)"
        )
        await db.execute("INSERT INTO messages VALUES (1, 'amy', 'the old pizza take')")
        await db.commit()
    store = await Store.open(path)
    try:
        assert (await store.search_messages("pizza take"))[0] == 1
    finally:
        await store.close()


async def test_messages_around(archive):
    rows = await archive.messages_around(mid(DAY1, 3), before=1, after=1)
    assert [r[0] for r in rows] == [mid(DAY1, 2), mid(DAY1, 3), mid(DAY2, 1)]


# --- copying history --------------------------------------------------------------


class Channel:
    """Fake channel history with Discord's after/before/oldest_first behavior."""

    def __init__(self, ids, fail_after=None):
        self.msgs = [
            NS(id=i, author=NS(display_name=f"user{i % 3}"), text=f"message {i}") for i in ids
        ]
        self.fail_after = fail_after

    def history(self, limit=None, after=None, before=None, oldest_first=False):
        picked = [
            m
            for m in self.msgs
            if (after is None or m.id > after.id) and (before is None or m.id < before.id)
        ]
        picked.sort(key=lambda m: m.id, reverse=not oldest_first)
        fail_after = self.fail_after

        async def gen():
            for n, m in enumerate(picked):
                if fail_after is not None and n == fail_after:
                    raise discord.HTTPException(NS(status=500, reason="boom"), "boom")
                yield m

        return gen()


def text_of(m):
    return m.text


async def ids_in(store):
    async with store.db.execute("SELECT message_id FROM messages ORDER BY message_id") as cur:
        return [r[0] for r in await cur.fetchall()]


async def test_backfill_fills_gaps_and_resumes(store, monkeypatch):
    import dihresurrected.discord_io.archive as archive_mod

    monkeypatch.setattr(archive_mod, "BATCH", 10)
    everything = list(range(1, 1201))
    # The bot saw a few messages live, with gaps from times it was offline.
    await store.archive_many([(i, "x", f"live {i}") for i in (500, 501, 900)])

    # First run dies 450 messages into the full pass (newest first: 1200 down to 751).
    await backfill(Channel(everything, fail_after=450), store, text_of, newest=None)
    assert await store.kv_get(DONE_KEY) is None
    cursor = int(await store.kv_get(CURSOR_KEY))
    assert cursor == 751  # saved progress: the oldest message walked past

    # Second run: messages arrived while offline (1201-1210), and the pass resumes.
    channel = Channel([*everything, *range(1201, 1211)])
    _, newest = await store.archive_bounds()
    await backfill(channel, store, text_of, newest=newest)
    assert await ids_in(store) == list(range(1, 1211))
    assert await store.kv_get(DONE_KEY) == "1"
    assert await store.message_text(500) == "live 500"  # stored messages are kept as they were


async def test_backfill_after_complete_only_catches_up(store):
    await store.archive_many([(i, "x", f"m{i}") for i in range(1, 11)])
    await store.kv_set(DONE_KEY, "1")
    await backfill(Channel(range(1, 21)), store, text_of, newest=10)
    assert await ids_in(store) == list(range(1, 21))


# --- the tools ----------------------------------------------------------------------


async def test_search_messages_tool(ctx, archive):
    out = await search_messages(ctx, query="pineapple pizza", limit=2)
    ref = await archive.ref_for(mid(DAY2, 1))
    lines = out.splitlines()
    assert lines[0] == "3 found, showing the newest 2:"
    assert lines[1] == f"#{ref} | 2026-03-20 12:00 | alice: ok I was wrong, pineapple pizza slaps"
    assert "error" in await search_messages(ctx)
    assert "dates must look like" in await search_messages(ctx, query="x", after="14/03")
    assert "no messages found" in await search_messages(ctx, query="sushi")
    out = await search_messages(ctx, author="alice", before="2026-03-20")
    assert out.count("\n") == 0 and "crime" in out


async def test_show_message_tool(ctx, archive):
    ctx.channel = NS(id=1, guild=NS(id=42))
    ref = await archive.ref_for(mid(DAY1, 2))
    out = await show_message(ctx, f"#{ref}", context=1)
    lines = out.splitlines()
    assert lines[0].startswith("   #") and "crime" in lines[0]
    assert lines[1].startswith(f">> #{ref} | 2026-03-14 12:00 | Bob: pineapple pizza")
    assert lines[2].startswith("   #") and "Привіт" in lines[2]
    assert lines[3] == f"link: https://discord.com/channels/42/1/{mid(DAY1, 2)}"
    assert "unknown ref" in await show_message(ctx, "#zzz")
    await archive.record_delete(mid(DAY1, 2), None, None, DAY2)
    assert "not in the archive" in await show_message(ctx, f"#{ref}")
