"""Tool-calling loop: model -> tools -> model ... -> final text."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..tools.registry import ToolContext, ToolRegistry
from .client import ChatModel, Usage

log = logging.getLogger(__name__)

# The model sometimes imitates the transcript format: "[#a1f | 14:02 | dih (you)] hey"
_ECHOED_PREFIX = re.compile(r"^\s*\[#?[0-9a-f]{2,}\s*\|[^\]]*\]\s*")

FINAL_NUDGE = "(Out of tool steps. Write your chat message now, or nothing to stay quiet.)"
CUT_OFF_NUDGE = "(You ran out of room thinking. Write your chat message now, short.)"


@dataclass
class AgentResult:
    text: str
    silent: bool
    steps: int
    usage: Usage = field(default_factory=Usage)


def clean_reply(text: str) -> str:
    text = text.strip()
    while _ECHOED_PREFIX.match(text):
        text = _ECHOED_PREFIX.sub("", text, count=1).strip()
    return text


class Agent:
    def __init__(self, llm: ChatModel, registry: ToolRegistry, max_steps: int = 6):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps

    async def run(self, messages: list[dict[str, Any]], ctx: ToolContext) -> AgentResult:
        convo = list(messages)
        tools = self.registry.schemas() or None
        usage = Usage()
        # Text the model wrote next to a tool call ("lmao" + react). If its final answer is
        # empty because it thinks it already spoke, this is what gets sent.
        spoken = ""

        for step in range(1, self.max_steps + 1):
            res = await self.llm.chat(convo, tools=tools)
            usage.add(res.usage)
            if res.cut_off_empty and not spoken:
                # The thinking ate the whole token budget: ask once more, no thinking, no tools.
                convo.append({"role": "user", "content": CUT_OFF_NUDGE})
                res = await self.llm.chat(convo, tools=tools, tool_choice="none", reasoning="off")
                usage.add(res.usage)
                return self._finish(res.content, ctx, step + 1, usage)
            if not res.tool_calls:
                return self._finish(res.content or spoken, ctx, step, usage)

            if (res.content or "").strip():
                spoken = res.content
            convo.append(res.assistant_message())
            for call in res.tool_calls:
                log.info("tool call %s %s", call.name, call.arguments[:200])
                output = await self.registry.call(call.name, call.arguments, ctx)
                convo.append({"role": "tool", "tool_call_id": call.id, "content": output})
            if ctx.silent:
                return AgentResult("", True, step, usage)

        # Step budget spent: ask for a final answer with tools disabled.
        convo.append({"role": "user", "content": FINAL_NUDGE})
        res = await self.llm.chat(convo, tools=tools, tool_choice="none")
        usage.add(res.usage)
        return self._finish(res.content or spoken, ctx, self.max_steps + 1, usage)

    @staticmethod
    def _finish(content: str | None, ctx: ToolContext, steps: int, usage: Usage) -> AgentResult:
        if ctx.silent:
            return AgentResult("", True, steps, usage)
        text = clean_reply(content or "")
        return AgentResult(text, not text, steps, usage)
