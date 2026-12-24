from types import SimpleNamespace as NS

import discord

from dihresurrected.tools.discord_tools import react, stay_silent


class FakeMessage:
    def __init__(self, log, mid, error=None):
        self.log, self.mid, self.error = log, mid, error

    async def add_reaction(self, emoji):
        if self.error:
            raise self.error
        self.log.append((self.mid, emoji))


class FakeChannel:
    def __init__(self, emojis=(), error=None):
        self.reactions = []
        self.error = error
        self.guild = NS(emojis=list(emojis))

    def get_partial_message(self, mid):
        return FakeMessage(self.reactions, mid, self.error)


def http_error(code):
    resp = NS(status=400, reason="Bad Request")
    return discord.HTTPException(resp, {"code": code, "message": "nope"})


async def test_react_by_ref(ctx, store):
    ctx.channel = FakeChannel()
    ref = await store.ref_for(1234)
    assert await react(ctx, f"#{ref}", "💀") == "reacted 💀"
    assert ctx.channel.reactions == [(1234, "💀")]
    assert "unknown ref" in await react(ctx, "#zzz", "💀")


async def test_react_custom_emoji_and_limit(ctx, store):
    kekw = NS(name="kekw")
    ctx.channel = FakeChannel(emojis=[kekw])
    ref = await store.ref_for(1)
    await react(ctx, ref, ":kekw:")
    assert ctx.channel.reactions == [(1, kekw)]
    await react(ctx, ref, "a")
    await react(ctx, ref, "b")
    assert "at most 3" in await react(ctx, ref, "c")


async def test_react_errors_are_strings(ctx, store):
    ref = await store.ref_for(1)
    ctx.channel = FakeChannel(error=http_error(10014))
    assert "not an emoji" in await react(ctx, ref, "notanemoji")
    ctx.channel = FakeChannel(error=http_error(50013))
    assert "refused" in await react(ctx, ref, "💀")


async def test_stay_silent(ctx):
    assert "quiet" in await stay_silent(ctx, "boring")
    assert ctx.silent
