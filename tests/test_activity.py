"""Tool calls of earlier turns show up in the transcript, without their results."""

import json

import pytest
from conftest import FakeLLM, calls, text
from test_brain import FakeChannel, fake_views  # noqa: F401  (autouse fixture)

from dihresurrected.behavior.triggers import Trigger
from dihresurrected.brain import Brain
from dihresurrected.llm.agent import clean_reply, describe_call
from dihresurrected.tools.registry import ToolRegistry

TRIGGER = Trigger("addressed", 1002, "alice")


def lookup_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool
    async def lookup(ctx, query: str) -> str:
        """Look something up."""
        return "SECRET RESULT"

    return reg


def transcript(call: dict) -> str:
    return call["messages"][1]["content"].split("\n\n---\n")[0]


def test_describe_call():
    assert describe_call("f", '{"q": "кіт 💀", "n": 3}', "ok") == 'f(q="кіт 💀", n=3)'
    assert describe_call("f", "", "ok") == "f()"
    assert describe_call("f", "{broken", "error: bad") == "f({broken) (failed)"
    long = describe_call("f", json.dumps({"content": "a\nb" * 500}), "ok")
    assert "\n" not in long and len(long) < 100


def test_echoed_activity_line_is_not_sent():
    assert clean_reply('[14:05] * you used tools: react(ref="#a7")\nlmao') == "lmao"


async def test_calls_appear_next_turn_and_after_restart(settings, store):
    ch = FakeChannel(3)
    llm = FakeLLM(calls(("lookup", '{"query": "cats"}')), text("ok"), text(""), text(""))
    b = Brain(settings, store, llm, lookup_registry())
    await b.run_turn(ch, 99, TRIGGER)
    await b.run_turn(ch, 99, TRIGGER)
    first, second = transcript(llm.calls[0]), transcript(llm.calls[2])
    assert second.startswith(first)  # append-only, so the cached prefix survives
    assert second.splitlines()[-1].endswith('* you used tools: lookup(query="cats")')
    assert "SECRET RESULT" not in second

    await Brain(settings, store, llm, lookup_registry()).run_turn(ch, 99, TRIGGER)
    assert transcript(llm.calls[3]).count("you used tools") == 1


async def test_calls_are_kept_when_the_turn_dies(settings, store):
    llm = FakeLLM(calls(("lookup", '{"query": "cats"}')))  # the second model call raises
    b = Brain(settings, store, llm, lookup_registry())
    with pytest.raises(IndexError):
        await b.run_turn(FakeChannel(3), 99, TRIGGER)
    (event,) = await store.events_since(0)
    assert event.after == 'lookup(query="cats")'


async def test_stay_silent_and_plain_replies_leave_no_line(settings, store):
    from dihresurrected.tools import registry

    b = Brain(settings, store, FakeLLM(text("hi"), calls(("stay_silent", "{}"))), registry)
    await b.run_turn(FakeChannel(3), 99, TRIGGER)
    await b.run_turn(FakeChannel(3), 99, TRIGGER)
    assert await store.events_since(0) == []
