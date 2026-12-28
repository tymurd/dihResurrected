"""OpenRouter chat client (OpenAI-compatible API)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import AsyncOpenAI

from ..config import Settings

log = logging.getLogger(__name__)

UsageHook = Callable[[str, int | None, int | None, int | None, float | None], Awaitable[None]]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as the model produced it


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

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
    ) -> ChatResult: ...


class OpenRouterClient:
    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        on_usage: UsageHook | None = None,
        provider_order: list[str] | None = None,
        max_tokens: int | None = None,
    ):
        """provider_order: None uses settings.provider_order; [] lets OpenRouter pick."""
        self._client = AsyncOpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            max_retries=3,
            timeout=120,
        )
        self.model = model or settings.chat_model
        self.provider_order = settings.provider_order if provider_order is None else provider_order
        self.max_tokens = max_tokens or settings.max_reply_tokens
        self._on_usage = on_usage

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> ChatResult:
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
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        resp = await self._client.chat.completions.create(**kwargs)
        await self._record_usage(resp)

        msg = resp.choices[0].message
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "{}")
            for c in (msg.tool_calls or [])
            if c.type == "function"
        ]
        return ChatResult(content=msg.content, tool_calls=calls)

    async def _record_usage(self, resp: Any) -> None:
        usage = resp.usage
        if usage is None:
            return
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
