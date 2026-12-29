from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from conftest import FakeLLM, make_view, text

import dihresurrected.brain as brain_mod
from dihresurrected.behavior.triggers import Trigger
from dihresurrected.brain import Brain
from dihresurrected.tools.registry import ToolRegistry


class FakeChannel:
    def __init__(self, n):
        self.msgs = list(range(n))
        self.sent = []

    def history(self, limit):
        async def gen():
            for i in reversed(self.msgs[-limit:]):  # Discord returns newest first
                yield i

        return gen()

    def get_partial_message(self, mid):
        return NS(id=mid)

    @asynccontextmanager
    async def typing(self):
        yield

    async def send(self, content, **kw):
        self.sent.append((content, kw))


@pytest.fixture(autouse=True)
def fake_views(monkeypatch):
    monkeypatch.setattr(brain_mod, "view_from_message", lambda i, self_id: make_view(i))

    async def no_sleep(_):
        pass

    real = brain_mod.send_reply
    monkeypatch.setattr(brain_mod, "send_reply", lambda *a, **k: real(*a, sleep=no_sleep, **k))


async def test_turn_builds_prompt_and_sends_reply(settings, store):
    ch = FakeChannel(5)
    llm = FakeLLM(text("sup"))
    b = Brain(settings, store, llm, ToolRegistry())
    res = await b.run_turn(ch, self_id=99, trigger=Trigger("addressed", 1004, "alice"))

    assert res.text == "sup" and ch.sent[0][0] == "sup"
    assert "reference" not in ch.sent[0][1]  # trigger is the latest message -> no reply ref
    msgs = llm.calls[0]["messages"]
    assert "# Persona" in msgs[0]["content"]
    user = msgs[1]["content"]
    ref = await store.ref_for(1004)
    assert f"[#{ref} | 12:04 | alice] message 4" in user
    assert f"alice is talking to you (#{ref})" in user


async def test_reply_reference_when_chat_moved_on(settings, store):
    ch = FakeChannel(5)
    b = Brain(settings, store, FakeLLM(text("late reply")), ToolRegistry())
    await b.run_turn(ch, 99, Trigger("addressed", 1002, "alice"))
    ref = ch.sent[0][1]["reference"]
    assert ref.message_id == 1002 and ref.fail_if_not_exists is False


async def test_reply_reference_when_chat_moves_on_during_the_turn(settings, store):
    ch = FakeChannel(5)
    ch.last_message_id = 1005  # arrived after the history was read
    b = Brain(settings, store, FakeLLM(text("slow reply")), ToolRegistry())
    await b.run_turn(ch, 99, Trigger("addressed", 1004, "alice"))
    assert ch.sent[0][1]["reference"].message_id == 1004


async def test_prefix_stable_across_turns(settings, store):
    ch = FakeChannel(3)
    llm = FakeLLM(text(""), text(""))
    b = Brain(settings, store, llm, ToolRegistry())
    await b.run_turn(ch, 99, Trigger("addressed", 1002, "alice"))
    ch.msgs.append(3)
    await b.run_turn(ch, 99, Trigger("addressed", 1003, "alice"))
    first, second = (c["messages"][1]["content"] for c in llm.calls)
    old_transcript = first.split("\n\n---\n")[0]
    assert second.startswith(old_transcript)
    assert ch.sent == []  # empty replies are silence


async def test_tools_run_inside_a_turn_and_memory_shows_up(settings, store):
    from conftest import calls

    from dihresurrected.tools import registry

    ch = FakeChannel(3)
    args = '{"name": "alice", "description": "alice, says message a lot", "content": "hi"}'
    llm = FakeLLM(calls(("memory_save", args)), text("noted"), text(""))
    b = Brain(settings, store, llm, registry)
    res = await b.run_turn(ch, 99, Trigger("addressed", 1002, "alice"))

    assert res.text == "noted"
    assert llm.calls[1]["messages"][-1]["content"] == "saved note 'alice'"
    assert (settings.memory_dir / "alice.md").exists()
    assert "memory_save" in {t["function"]["name"] for t in llm.calls[0]["tools"]}

    await b.run_turn(ch, 99, Trigger("addressed", 1002, "alice"))
    system = llm.calls[2]["messages"][0]["content"]
    assert "# Things you remember" in system and "- alice: alice, says message a lot" in system
