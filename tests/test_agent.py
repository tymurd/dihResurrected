from conftest import FakeLLM, calls, text

from dihresurrected.llm.agent import Agent, clean_reply
from dihresurrected.tools.registry import ToolContext, ToolRegistry

MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def reg_with_tools():
    reg = ToolRegistry()

    @reg.tool
    async def echo(ctx: ToolContext, value: str) -> str:
        """Echo."""
        return f"echo:{value}"

    @reg.tool
    async def stay_silent(ctx: ToolContext, reason: str) -> str:
        """Silence."""
        ctx.silent = True
        return "ok"

    return reg


async def test_plain_reply_without_tools():
    llm = FakeLLM(text("  hello there "))
    res = await Agent(llm, ToolRegistry()).run(MSGS, ToolContext())
    assert (res.text, res.silent, res.steps) == ("hello there", False, 1)
    assert llm.calls[0]["tools"] is None


async def test_tool_call_then_reply():
    llm = FakeLLM(calls(("echo", '{"value": "x"}')), text("done"))
    res = await Agent(llm, reg_with_tools()).run(MSGS, ToolContext())
    assert res.text == "done" and res.steps == 2
    second = llm.calls[1]["messages"]
    assert (
        second[2]["role"] == "assistant"
        and second[2]["tool_calls"][0]["function"]["name"] == "echo"
    )
    assert second[3] == {"role": "tool", "tool_call_id": "c0", "content": "echo:x"}
    assert MSGS == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]  # not mutated


async def test_stay_silent_ends_turn():
    llm = FakeLLM(calls(("stay_silent", '{"reason": "boring"}')))
    res = await Agent(llm, reg_with_tools()).run(MSGS, ToolContext())
    assert res.silent and res.text == "" and len(llm.calls) == 1


async def test_empty_reply_is_silence():
    res = await Agent(FakeLLM(text("   ")), ToolRegistry()).run(MSGS, ToolContext())
    assert res.silent


async def test_step_budget_forces_final_answer():
    loop = [calls(("echo", '{"value": "again"}')) for _ in range(2)]
    llm = FakeLLM(*loop, text("fine"))
    res = await Agent(llm, reg_with_tools(), max_steps=2).run(MSGS, ToolContext())
    assert res.text == "fine" and llm.calls[-1]["tool_choice"] == "none"


def test_clean_reply_strips_echoed_transcript_prefix():
    assert clean_reply("[#a1f | 14:02 | dih (you)] lol ok") == "lol ok"
    assert clean_reply("[link](http://x) hi") == "[link](http://x) hi"
