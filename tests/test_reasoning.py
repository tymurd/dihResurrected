"""Reasoning models: hidden thinking counts against max_tokens and must not eat the reply."""

from types import SimpleNamespace as NS

import pytest
from conftest import FakeLLM, calls, text

from dihresurrected.llm.agent import CUT_OFF_NUDGE, Agent
from dihresurrected.llm.client import ChatResult, OpenRouterClient, reasoning_body
from dihresurrected.tools.registry import ToolRegistry


def cut_off() -> ChatResult:
    """What the API returns when thinking used every token: no text, finish_reason length."""
    return ChatResult(content="", finish_reason="length")


def test_reasoning_body_mapping():
    assert reasoning_body("off") == {"enabled": False}
    assert reasoning_body("LOW") == {"effort": "low"}
    assert reasoning_body("high") == {"effort": "high"}
    assert reasoning_body("") is None and reasoning_body(None) is None
    with pytest.raises(ValueError):
        reasoning_body("lots")


def test_cut_off_empty():
    assert cut_off().cut_off_empty
    assert not ChatResult(content="hi", finish_reason="length").cut_off_empty
    assert not ChatResult(content="", finish_reason="stop").cut_off_empty
    assert not calls(("ping", "{}")).cut_off_empty


async def test_client_sends_default_and_per_call_reasoning(settings):
    client = OpenRouterClient(settings, reasoning="low")
    sent = []

    async def create(**kw):
        sent.append(kw)
        msg = NS(content="hi", tool_calls=None)
        return NS(usage=None, choices=[NS(message=msg, finish_reason="stop")])

    client._client = NS(chat=NS(completions=NS(create=create)))
    res = await client.chat([{"role": "user", "content": "x"}])
    assert res.finish_reason == "stop"
    await client.chat([{"role": "user", "content": "x"}], reasoning="off")
    assert sent[0]["extra_body"]["reasoning"] == {"effort": "low"}
    assert sent[1]["extra_body"]["reasoning"] == {"enabled": False}
    assert sent[0]["max_tokens"] == 8192


def test_client_rejects_a_typo_at_startup(settings):
    with pytest.raises(ValueError):
        OpenRouterClient(settings, reasoning="hgih")


async def test_agent_retries_without_reasoning_when_cut_off(ctx):
    llm = FakeLLM(cut_off(), text("ok here's my answer"))
    res = await Agent(llm, ToolRegistry()).run([{"role": "user", "content": "hi"}], ctx)
    assert res.text == "ok here's my answer" and not res.silent
    retry = llm.calls[1]
    assert retry["reasoning"] == "off" and retry["tool_choice"] == "none"
    assert retry["messages"][-1]["content"] == CUT_OFF_NUDGE


async def test_agent_retries_after_a_tool_step_too(ctx):
    reg = ToolRegistry()

    @reg.tool
    async def site_read(ctx) -> str:
        """Read the site."""
        return "<html>...</html>"

    llm = FakeLLM(calls(("site_read", "{}")), cut_off(), text("site looks fine"))
    res = await Agent(llm, reg).run([{"role": "user", "content": "hi"}], ctx)
    assert res.text == "site looks fine"
    assert len(llm.calls) == 3


async def test_agent_still_silent_if_the_retry_is_empty(ctx):
    llm = FakeLLM(cut_off(), text(""))
    res = await Agent(llm, ToolRegistry()).run([{"role": "user", "content": "hi"}], ctx)
    assert res.silent and len(llm.calls) == 2  # one retry only, no loop


async def test_client_drops_a_refused_reasoning_setting(settings):
    import httpx
    from openai import BadRequestError

    client = OpenRouterClient(settings, reasoning="off")
    sent = []

    async def create(**kw):
        sent.append(dict(kw["extra_body"]))
        if "reasoning" in kw["extra_body"]:
            resp = httpx.Response(400, request=httpx.Request("POST", "http://x"))
            raise BadRequestError(
                "Reasoning is mandatory for this endpoint and cannot be disabled.",
                response=resp,
                body=None,
            )
        msg = NS(content="a cat", tool_calls=None)
        return NS(usage=None, choices=[NS(message=msg, finish_reason="stop")])

    client._client = NS(chat=NS(completions=NS(create=create)))
    res = await client.chat([{"role": "user", "content": "x"}])
    assert res.content == "a cat"
    assert "reasoning" in sent[0] and "reasoning" not in sent[1]
