"""OpenRouter chat client (OpenAI-compatible API)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import AsyncOpenAI, BadRequestError

from ..config import Settings

log = logging.getLogger(__name__)

UsageHook = Callable[[str, int | None, int | None, int | None, float | None], Awaitable[None]]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as the model produced it


@dataclass
class Usage:
    """Token counts and cost of one or more calls. Missing numbers count as 0."""

    calls: int = 0
    prompt: int = 0
    cached: int = 0
    completion: int = 0
    cost: float = 0.0

    def add(self, other: Usage | None) -> None:
        if other is None:
            return
        self.calls += other.calls
        self.prompt += other.prompt
        self.cached += other.cached
        self.completion += other.completion
        self.cost += other.cost

    def summary(self) -> str:
        if not self.calls:
            return "no llm calls"
        pct = round(100 * self.cached / self.prompt) if self.prompt else 0
        return (
            f"calls={self.calls} prompt={self.prompt} cached={self.cached} ({pct}%) "
            f"completion={self.completion} cost=${self.cost:.5f}"
        )


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None  # "length" means it hit max_tokens

    @property
    def cut_off_empty(self) -> bool:
        """Hit the token limit before writing anything: reasoning used it all up."""
        return (
            self.finish_reason == "length"
            and not self.tool_calls
            and not (self.content or "").strip()
        )

    def assistant_message(self) -> dict[str, Any]:
        """The message to append to the conversation so the next call sees this turn."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        return msg


class ChatModel(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning: str | None = None,
    ) -> ChatResult: ...


def reasoning_body(effort: str | None) -> dict[str, Any] | None:
    """OpenRouter's `reasoning` field: off -> disabled, low/medium/high -> effort, '' -> unset.

    Reasoning models think before answering, and those hidden tokens count against
    max_tokens: too much thinking and the answer comes back empty.
    """
    effort = (effort or "").strip().lower()
    if not effort or effort == "default":
        return None
    if effort == "off":
        return {"enabled": False}
    if effort in ("minimal", "low", "medium", "high"):
        return {"effort": effort}
    raise ValueError(f"unknown reasoning setting {effort!r}: use off, low, medium or high")


class OpenRouterClient:
    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        on_usage: UsageHook | None = None,
        provider_order: list[str] | None = None,
        max_tokens: int | None = None,
        reasoning: str | None = None,
    ):
        """provider_order: None uses settings.provider_order; [] lets OpenRouter pick.
        reasoning: the default effort for this client's calls (see reasoning_body)."""
        self._client = AsyncOpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            max_retries=3,
            timeout=120,
        )
        self.model = model or settings.chat_model
        self.provider_order = settings.provider_order if provider_order is None else provider_order
        self.max_tokens = max_tokens or settings.max_reply_tokens
        self.reasoning = reasoning
        reasoning_body(reasoning)  # fail at startup on a typo, not on the first message
        self._on_usage = on_usage

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        reasoning: str | None = None,
    ) -> ChatResult:
        """reasoning overrides this client's default effort for one call."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "extra_body": {"usage": {"include": True}},
        }
        if self.provider_order:
            # Pin the provider so DeepSeek's automatic prefix cache is actually reused.
            kwargs["extra_body"]["provider"] = {
                "order": self.provider_order,
                "allow_fallbacks": True,
            }
        body = reasoning_body(reasoning if reasoning is not None else self.reasoning)
        if body is not None:
            kwargs["extra_body"]["reasoning"] = body
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            # Some models refuse a reasoning setting ("Reasoning is mandatory ... cannot be
            # disabled"). Retry once with the model's own default instead of failing every call.
            if "reasoning" not in kwargs["extra_body"] or "reasoning" not in str(e).lower():
                raise
            log.warning(
                "llm %s rejected reasoning=%s, retrying with its default: %s",
                self.model,
                kwargs["extra_body"].pop("reasoning"),
                e,
            )
            resp = await self._client.chat.completions.create(**kwargs)
        usage = await self._record_usage(resp)

        if not resp.choices:  # some provider errors arrive as a 200 with no choices
            log.error("llm %s returned no choices: %s", self.model, getattr(resp, "error", ""))
            return ChatResult(content=None, usage=usage)
        choice = resp.choices[0]
        msg = choice.message
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "{}")
            for c in (msg.tool_calls or [])
            if c.type == "function"
        ]
        result = ChatResult(
            content=msg.content,
            tool_calls=calls,
            usage=usage,
            finish_reason=getattr(choice, "finish_reason", None),
        )
        if result.cut_off_empty:
            log.warning(
                "llm %s used all %d tokens before answering (reasoning?)",
                self.model,
                self.max_tokens,
            )
        return result

    async def _record_usage(self, resp: Any) -> Usage | None:
        usage = resp.usage
        if usage is None:
            log.info("llm %s: no usage reported", self.model)
            if self._on_usage:
                try:
                    await self._on_usage(self.model, None, None, None, None)
                except Exception:
                    log.exception("failed to record usage")
            return Usage(calls=1)  # still a call, even if the provider didn't count it
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details else None
        cost = (usage.model_extra or {}).get("cost")
        log.info(
            "llm %s prompt=%s cached=%s completion=%s cost=%s",
            self.model,
            usage.prompt_tokens,
            cached,
            usage.completion_tokens,
            cost,
        )
        if self._on_usage:
            try:
                await self._on_usage(
                    self.model, usage.prompt_tokens, cached, usage.completion_tokens, cost
                )
            except Exception:
                log.exception("failed to record usage")
        return Usage(
            1, usage.prompt_tokens or 0, cached or 0, usage.completion_tokens or 0, cost or 0
        )
