from dataclasses import replace
from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest
from conftest import T0, FakeLLM, make_view, text
from test_brain import FakeChannel

from dihresurrected.behavior.triggers import Trigger
from dihresurrected.brain import Brain
from dihresurrected.discord_io.history import MsgEvent, StickyWindow, message_text, render_event
from dihresurrected.storage.db import snowflake_at
from dihresurrected.tools.registry import ToolRegistry

UTC = ZoneInfo("UTC")


def ev(kind, before, after=None, edit_no=1, minute=5):
    return MsgEvent(1, 1000, kind, "alice", before, after, edit_no, T0 + timedelta(minutes=minute))


def test_render_edit_and_delete():
    assert (
        render_event(ev("edit", "hi", "hello", 2), "a7", UTC)
        == '[12:05] * alice edited #a7 (edit 2): "hi" -> "hello"'
    )
    assert (
        render_event(ev("delete", "oops", edit_no=0), "a7", UTC)
        == '[12:05] * alice\'s message #a7 was deleted. It said: "oops"'
    )
    assert "(text unknown)" in render_event(ev("delete", None, edit_no=0), "a7", UTC)


def test_render_event_keeps_full_text_and_indents():
    line = render_event(ev("edit", "a\nb", "x" * 2000), "a7", UTC)
    assert '"a\n  b"' in line
    assert line.endswith('"' + "x" * 2000 + '"')


def test_message_text_includes_attachments():
    v = make_view(0, content="look", attachments=("image: cat.png",))
    assert message_text(v) == "look (image: cat.png)"


def test_window_event_lines_do_not_move_last_id():
    w = StickyWindow(min_size=3, max_size=5)
    w.extend([(1001, "a"), (None, "edit"), (1002, "b")])
    assert w.last_id == 1002
    w.extend([(None, "delete")])
    assert w.last_id == 1002 and w.lines[-1] == (None, "delete")
    assert "delete" in w.render({1002: " [r]"}, reaction_lines=5)


async def test_edit_chain_and_delete(store):
    await store.remember_message(1000, "alice", "v1")
    assert await store.record_edit(1000, "alice", None, "v2", T0)
    assert await store.record_edit(1000, "alice", "stale cache", "v3", T0)
    assert not await store.record_edit(1000, "alice", None, "v3", T0)  # embed load, no change
    await store.record_delete(1000, None, None, T0)

    events = await store.events_since(0)
    assert [(e.kind, e.before, e.after, e.edit_no) for e in events] == [
        ("edit", "v1", "v2", 1),
        ("edit", "v2", "v3", 2),
        ("delete", "v3", None, 0),
    ]
    assert events[2].author == "alice" and events[2].at == T0
    assert await store.events_since(events[-1].id) == []


async def test_unknown_message_uses_fallbacks(store):
    assert await store.record_edit(2000, "bob", "cached old", "new", T0)
    await store.record_delete(3000, None, None, T0)
    e1, e2 = await store.events_since(0)
    assert e1.before == "cached old"
    assert e2.author == "someone" and e2.before is None


def _id(i: int) -> int:
    """A real-looking snowflake for fake message i, matching its created_at."""
    return snowflake_at(make_view(i).created_at)


def _at(i: int):
    """A moment between message i and message i+1."""
    return T0 + timedelta(minutes=i, seconds=30)


@pytest.fixture
def snowflake_views(monkeypatch):
    import dihresurrected.brain as brain_mod

    monkeypatch.setattr(
        brain_mod, "view_from_message", lambda i, self_id: replace(make_view(i), id=_id(i))
    )


async def test_events_appear_in_transcript_in_time_order(settings, store, snowflake_views):
    ch = FakeChannel(3)
    llm = FakeLLM(text(""), text(""))
    b = Brain(settings, store, llm, ToolRegistry())

    await store.record_edit(_id(0), "alice", "before", "after", _at(1))
    await b.run_turn(ch, 99, Trigger("addressed", None, "alice"))
    first = llm.calls[0]["messages"][1]["content"].split("\n\n---\n")[0]
    lines = first.splitlines()[1:]
    assert "message 1" in lines[1] and "edit 1" in lines[2] and "message 2" in lines[3]

    ch.msgs.append(3)
    await store.record_delete(_id(1), None, "gone", _at(3))
    await b.run_turn(ch, 99, Trigger("addressed", None, "alice"))
    second = llm.calls[1]["messages"][1]["content"].split("\n\n---\n")[0]
    assert second.startswith(first)  # still append-only, so the cache prefix survives
    assert second.splitlines()[-1].endswith('was deleted. It said: "gone"')


async def test_old_events_skipped_on_startup(settings, store, snowflake_views):
    await store.record_delete(5, "bob", "ancient", T0 - timedelta(days=1))
    b = Brain(settings, store, FakeLLM(text("")), ToolRegistry())
    await b.run_turn(FakeChannel(3), 99, Trigger("addressed", None, "alice"))
    assert "ancient" not in b.window.render()
    assert b.last_event_id == 1  # consumed, never shown later either
