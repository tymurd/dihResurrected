"""Phase 4 wiring: media and pins reach the transcript; pins tool; vision client routing."""

from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace as NS

from conftest import FakeLLM, make_view, text

from dihresurrected.behavior.triggers import Trigger
from dihresurrected.brain import Brain
from dihresurrected.discord_io.history import Media
from dihresurrected.llm.client import OpenRouterClient
from dihresurrected.tools.discord_tools import pinned_messages
from dihresurrected.tools.registry import ToolRegistry


class FakeMedia:
    """Stands in for MediaReader: records what it was asked to describe."""

    def __init__(self):
        self.seen = []

    async def describe_views(self, views):
        self.seen.extend(v.id for v in views if v.media)
        return [replace(v, attachments=("image: a cat",)) if v.media else v for v in views]


class Channel:
    def __init__(self, views, pins=(), fetchable=None):
        self.views, self._pins, self.fetchable = views, list(pins), fetchable or {}
        self.sent = []

    def history(self, limit):
        async def gen():
            for v in reversed(self.views[-limit:]):
                yield v

        return gen()

    async def fetch_message(self, mid):
        import discord

        if mid not in self.fetchable:
            raise discord.NotFound(NS(status=404, reason="nf"), "unknown message")
        return self.fetchable[mid]

    def pins(self, limit):
        async def gen():
            for m in self._pins[:limit]:
                yield m

        return gen()


def patch_views(monkeypatch):
    import dihresurrected.brain as brain_mod

    monkeypatch.setattr(brain_mod, "view_from_message", lambda v, self_id: v)


async def test_media_described_once_when_line_enters(settings, store, monkeypatch):
    patch_views(monkeypatch)
    pic = make_view(1, content="look", media=(Media("attachment", "c.png", "u", "image/png"),))
    ch = Channel([make_view(0), pic])
    media = FakeMedia()
    llm = FakeLLM(text(""), text(""))
    b = Brain(settings, store, llm, ToolRegistry(), media=media)
    await b.run_turn(ch, 99, Trigger("addressed", None, "alice"))
    await b.run_turn(ch, 99, Trigger("addressed", None, "alice"))

    assert media.seen == [pic.id]  # second turn: line already frozen, no new vision work
    user = llm.calls[0]["messages"][1]["content"]
    assert "look (image: a cat)" in user


async def test_pin_line_quotes_the_pinned_message(settings, store, monkeypatch):
    patch_views(monkeypatch)
    await store.remember_message(5, "bob", "remembered text")
    target = make_view(2, content="in the window")
    old = make_view(-500, content="fetched from discord")  # long gone from history
    ch = Channel(
        [
            make_view(0, author="amy", kind="pin", pinned_id=5),  # 1. from the store
            make_view(1, author="amy", kind="pin", pinned_id=target.id),  # 2. from this fetch
            target,
            make_view(3, author="amy", kind="pin", pinned_id=old.id),  # 3. from Discord
            make_view(4, author="amy", kind="pin", pinned_id=7),  # unknown and deleted
        ],
        fetchable={old.id: old},
    )
    b = Brain(settings, store, FakeLLM(text("")), ToolRegistry())
    await b.run_turn(ch, 99, Trigger("addressed", None, "alice"))
    lines = b.window.render().splitlines()
    assert lines[0].endswith(f'pinned #{await store.ref_for(5)}: "remembered text"')
    assert lines[1].endswith(': "in the window"')
    assert lines[3].endswith(': "fetched from discord"')
    assert lines[4].endswith(f"pinned #{await store.ref_for(7)}")


async def test_pinned_messages_tool(ctx, store):
    def msg(mid, author, content):
        return NS(
            id=mid,
            type=__import__("discord").MessageType.default,
            reference=None,
            author=NS(id=1, display_name=author),
            created_at=datetime(2026, 12, 1, tzinfo=UTC),
            clean_content=content,
            system_content="",
            attachments=[],
            stickers=[],
            embeds=[],
            message_snapshots=[],
            reactions=[],
        )

    ctx.channel = Channel([], pins=[msg(10, "bob", "the law"), msg(11, "amy", "x" * 400)])
    out = await pinned_messages(ctx)
    ref = await store.ref_for(10)
    assert out.splitlines()[0] == f"#{ref} | 2026-12-01 | bob: the law"
    assert out.splitlines()[1].endswith("…")
    ctx.channel = Channel([])
    assert await pinned_messages(ctx) == "nothing is pinned"


async def test_vision_client_is_not_pinned_to_deepseek(settings):
    sent = {}

    async def create(**kw):
        sent.update(kw)
        msg = NS(content="ok", tool_calls=None)
        return NS(choices=[NS(message=msg)], usage=None)

    chat = OpenRouterClient(settings)
    vision = OpenRouterClient(settings, model="v", provider_order=[], max_tokens=300)
    for client in (chat, vision):
        client._client = NS(chat=NS(completions=NS(create=create)))

    await chat.chat([{"role": "user", "content": "hi"}])
    assert sent["extra_body"]["provider"]["order"] == ["DeepSeek"]
    await vision.chat([{"role": "user", "content": "hi"}])
    assert "provider" not in sent["extra_body"] and sent["max_tokens"] == 300
