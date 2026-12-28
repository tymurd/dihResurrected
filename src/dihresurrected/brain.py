"""One turn: read the channel, build the prompt, run the agent, send the reply.

Kept separate from the Discord client so it can be driven by fakes in tests.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import discord

from .behavior.triggers import Trigger
from .config import Settings
from .discord_io.history import (
    MsgView,
    StickyWindow,
    format_reactions,
    message_text,
    render_event,
    render_line,
    view_from_message,
)
from .discord_io.sender import send_reply
from .llm.agent import Agent, AgentResult
from .llm.client import ChatModel
from .llm.prompt import PromptParts, build_messages
from .storage.db import Store, snowflake_at
from .tools.memory import memory_index
from .tools.registry import ToolContext, ToolRegistry

log = logging.getLogger(__name__)


class Brain:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        llm: ChatModel,
        registry: ToolRegistry,
        http: Any = None,
        media: Any = None,
    ):
        self.settings = settings
        self.store = store
        self.registry = registry
        self.http = http
        self.media = media  # MediaReader; None means media stay as plain labels
        self.agent = Agent(llm, registry, settings.max_agent_steps)
        self.window = StickyWindow(settings.history_min, settings.history_max)
        self.tz = ZoneInfo(settings.tz)
        self.last_event_id = 0  # newest edit/delete event already in the window

    # --- context --------------------------------------------------------------

    async def fetch_views(self, channel: Any, self_id: int) -> list[MsgView]:
        views = [
            view_from_message(m, self_id)
            async for m in channel.history(limit=self.settings.history_max)
        ]
        views.reverse()  # oldest first
        return views

    async def refs_for(self, views: list[MsgView]) -> dict[int, str]:
        refs: dict[int, str] = {}
        for v in views:
            for mid in v.referenced_ids():
                if mid not in refs:
                    refs[mid] = await self.store.ref_for(mid)
        return refs

    async def pinned_text(self, v: MsgView, by_id: dict[int, MsgView], channel: Any) -> str | None:
        """What a pinned message said: from this fetch, the store, or Discord, in that order."""
        if v.pinned_id in by_id:
            return message_text(by_id[v.pinned_id])
        text = await self.store.message_text(v.pinned_id)
        if text is not None or channel is None:
            return text
        try:
            m = await channel.fetch_message(v.pinned_id)
        except discord.HTTPException:  # deleted or no access: the pin line just won't quote it
            return None
        return message_text(view_from_message(m, 0))

    async def prepare(self, fresh: list[MsgView], views: list[MsgView], channel: Any):
        """Fill in what a line needs before it is frozen: media text and pinned text."""
        if self.media is not None:
            fresh = await self.media.describe_views(fresh)
        by_id = {v.id: v for v in views}
        out = []
        for v in fresh:
            if v.kind == "pin" and v.pinned_id:
                v = replace(v, pinned_text=await self.pinned_text(v, by_id, channel))
            out.append(v)
        return out

    async def update_transcript(self, views: list[MsgView], channel: Any = None) -> str:
        first_fill = not self.window.lines
        fresh = await self.prepare(self.window.new_items(views), views, channel)
        refs = await self.refs_for(fresh)

        events = await self.store.events_since(self.last_event_id)
        if events:
            self.last_event_id = events[-1].id
        if first_fill:
            # Starting up: skip events from before the oldest message we are about to show.
            start = fresh[0].id if fresh else None
            events = [e for e in events if start and snowflake_at(e.at) >= start]

        # Merge messages and events by time. Both keys are Discord-style snowflakes.
        items: list[tuple[int, int | None, str]] = [
            (v.id, v.id, render_line(v, refs, self.tz)) for v in fresh
        ]
        for e in events:
            ref = await self.store.ref_for(e.message_id)
            items.append((snowflake_at(e.at), None, render_event(e, ref, self.tz)))
        items.sort(key=lambda it: it[0])
        self.window.extend((mid, line) for _, mid, line in items)
        reactions = {
            v.id: format_reactions(v.reactions) for v in views[-self.settings.reaction_lines :]
        }
        return self.window.render(reactions, self.settings.reaction_lines)

    def read_prompt_files(self) -> tuple[str, str, str]:
        system = (self.settings.prompts_dir / "system.md").read_text()
        persona = self.settings.persona_path.read_text()
        return system, persona, memory_index(self.settings.memory_dir)

    async def tail(self, trigger: Trigger) -> str:
        now = datetime.now(self.tz).strftime("%a %Y-%m-%d %H:%M")
        lines = [f"Now: {now} ({self.settings.tz})."]
        if trigger.reason == "addressed" and trigger.message_id:
            ref = await self.store.ref_for(trigger.message_id)
            lines.append(f"{trigger.author} is talking to you (#{ref}).")
        lines.append(
            "Stay in character: your persona's voice, opinions and quirks come first. "
            "Write your next chat message, or nothing at all to stay quiet."
        )
        return "\n".join(lines)

    # --- turn -----------------------------------------------------------------

    async def run_turn(self, channel: Any, self_id: int, trigger: Trigger) -> AgentResult:
        views = await self.fetch_views(channel, self_id)
        transcript = await self.update_transcript(views, channel)
        system, persona, memories = self.read_prompt_files()
        parts = PromptParts(
            system=system,
            persona=persona,
            memory_index=memories,
            transcript=transcript,
            tail=await self.tail(trigger),
        )
        ctx = ToolContext(settings=self.settings, store=self.store, channel=channel, http=self.http)
        result = await self.agent.run(build_messages(parts), ctx)
        log.info(
            "turn %s -> steps=%d silent=%s %s",
            trigger.reason,
            result.steps,
            result.silent,
            "; ".join(ctx.notes),
        )

        if result.text:
            # Use a Discord reply only if the chat has moved on since the trigger message.
            reply_to = None
            latest = views[-1].id if views else None
            if trigger.message_id and trigger.message_id != latest:
                reply_to = channel.get_partial_message(trigger.message_id)
            await send_reply(channel, result.text, reply_to=reply_to)
        return result
