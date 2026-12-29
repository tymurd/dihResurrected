"""One turn: read the channel, build the prompt, run the agent, send the reply.

Kept separate from the Discord client so it can be driven by fakes in tests.

Unprompted turns are filtered first:
  chatter    skipped in quiet hours; outside the engaged window (engaged_minutes after the
             bot last spoke) it also needs a gate_chance roll. Then the gate (one cheap call
             on the same cached prompt) answers reply / react / none.
  heartbeat  skipped if someone spoke in the last heartbeat_idle_minutes.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import discord

from .behavior.heartbeat import in_quiet_hours, parse_quiet_hours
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
from .llm.client import ChatModel, Usage
from .llm.prompt import PromptParts, build_messages, prompt_changes
from .storage.db import Store, snowflake_at
from .tools.memory import memory_index
from .tools.registry import ToolContext, ToolRegistry

log = logging.getLogger(__name__)

GATE_TAIL = (
    "Nobody tagged you. Decide whether you, as your persona, would send something right now. "
    "First work out who the newest messages are for.\n"
    "- They are for you: someone answers what you just said, asks you something, or talks "
    "about you. Usually reply, don't leave them hanging. If the exchange has run its course "
    '("lol", "ok"), react or none.\n'
    "- They are for each other: usually none. You're one of several friends here and people "
    "mostly read along. Reply only if you have something specific to add that they'd miss, "
    "not just because you could comment. If you already wrote more than your share lately, "
    "let them talk.\n"
    "Answer with one word: reply (write a message), react (an emoji reaction is enough), or "
    "none."
)
SKIPPED = AgentResult("", True, 0)


class Brain:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        llm: ChatModel,
        registry: ToolRegistry,
        http: Any = None,
        media: Any = None,
        rng: random.Random | None = None,
    ):
        self.settings = settings
        self.store = store
        self.registry = registry
        self.http = http
        self.media = media  # MediaReader; None means media stay as plain labels
        self.agent = Agent(llm, registry, settings.max_agent_steps)
        self.window = StickyWindow(settings.history_min, settings.history_max)
        self.tz = ZoneInfo(settings.tz)
        self.last_event_id = 0  # newest event already in the window
        self.llm = llm
        self.rng = rng or random.Random()
        self.quiet = parse_quiet_hours(settings.quiet_hours)
        self.last_parts: PromptParts | None = None  # for logging what broke the cache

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
        newest_event = events[-1].id if events else self.last_event_id
        if first_fill:
            # Starting up: skip events from before the oldest message we are about to show.
            start = fresh[0].id if fresh else None
            events = [e for e in events if start and snowflake_at(e.at) >= start]

        # Merge messages and events by time. Both keys are Discord-style snowflakes.
        items: list[tuple[int, int | None, str]] = [
            (v.id, v.id, render_line(v, refs, self.tz)) for v in fresh
        ]
        for e in events:
            ref = await self.store.ref_for(e.message_id) if e.message_id else ""
            items.append((snowflake_at(e.at), None, render_event(e, ref, self.tz)))
        items.sort(key=lambda it: it[0])
        self.window.extend((mid, line) for _, mid, line in items)
        self.last_event_id = newest_event  # only now: a failure above must not lose events
        reactions = {
            v.id: format_reactions(v.reactions) for v in views[-self.settings.reaction_lines :]
        }
        return self.window.render(reactions, self.settings.reaction_lines)

    def read_prompt_files(self) -> tuple[str, str, str]:
        system = (self.settings.prompts_dir / "system.md").read_text()
        persona = self.settings.persona_path.read_text()
        return system, persona, memory_index(self.settings.memory_dir)

    async def read_prompt_files_async(self) -> tuple[str, str, str]:
        return await asyncio.to_thread(self.read_prompt_files)

    def now(self) -> datetime:
        return datetime.now(UTC)

    async def tail(self, trigger: Trigger, views: list[MsgView] | None = None) -> str:
        now = self.now().astimezone(self.tz).strftime("%a %Y-%m-%d %H:%M")
        lines = [f"Now: {now} ({self.settings.tz})."]
        if trigger.reason == "addressed" and trigger.message_id:
            ref = await self.store.ref_for(trigger.message_id)
            lines.append(f"{trigger.author} is talking to you (#{ref}).")
        elif trigger.reason == "reply":
            lines.append("Nobody tagged you, but you decided to jump into the conversation.")
        elif trigger.reason == "react":
            lines.append(
                "Nobody addressed you, but something deserves a reaction: use the react tool. "
                "Write a message only if you really have something to say."
            )
        elif trigger.reason == "heartbeat":
            last = views[-1].created_at if views else None
            since = f" since {last.astimezone(self.tz):%a %H:%M}" if last else ""
            lines.append(
                f"The chat has been quiet{since} and you have some free time. You could start "
                "a conversation, react to an older message, work on your website or your "
                "memory, or do nothing. Don't post just to fill the silence."
            )
        lines.append(
            "Stay in character: your persona's voice, opinions and quirks come first. "
            "Write your next chat message, or nothing at all to stay quiet."
        )
        return "\n".join(lines)

    # --- deciding whether to act ------------------------------------------------

    def engaged(self, views: list[MsgView]) -> bool:
        """Did the bot speak in the last engaged_minutes?"""
        cutoff = self.now() - timedelta(minutes=self.settings.engaged_minutes)
        return any(v.is_self and v.created_at >= cutoff for v in views)

    async def gate(self, parts: PromptParts, views: list[MsgView]) -> tuple[str, Usage | None]:
        """reply | react | none. Same prompt prefix as a turn, so it is mostly cached."""
        recent = views[-20:]
        share = f"You wrote {sum(v.is_self for v in recent)} of the last {len(recent)} messages."
        messages = build_messages(replace(parts, tail=f"{share}\n{GATE_TAIL}"))
        try:
            res = await self.llm.chat(
                messages,
                tools=self.registry.schemas() or None,
                tool_choice="none",
                reasoning=self.settings.gate_reasoning,
            )
        except Exception:  # a failed gate just means: don't jump in
            log.exception("gate call failed")
            return "none", None
        m = re.search(r"\b(reply|react|none)\b", (res.content or "").lower())
        return (m.group(1) if m else "none"), res.usage

    # --- turn -----------------------------------------------------------------

    async def run_turn(self, channel: Any, self_id: int, trigger: Trigger) -> AgentResult:
        unprompted = trigger.reason in ("chatter", "heartbeat")
        if unprompted and in_quiet_hours(self.now().astimezone(self.tz), self.quiet):
            return SKIPPED
        views = await self.fetch_views(channel, self_id)

        if trigger.reason == "chatter":
            engaged = self.engaged(views)
            if not engaged and self.rng.random() >= self.settings.gate_chance:
                log.info("chatter: not engaged, no roll")
                return SKIPPED
        if trigger.reason == "heartbeat" and views:
            idle = self.now() - views[-1].created_at
            if idle < timedelta(minutes=self.settings.heartbeat_idle_minutes):
                log.info("heartbeat: chat is active, skipping")
                return SKIPPED

        transcript = await self.update_transcript(views, channel)
        system, persona, memories = await self.read_prompt_files_async()
        parts = PromptParts(
            system=system, persona=persona, memory_index=memories, transcript=transcript, tail=""
        )
        changes = prompt_changes(self.last_parts, parts, self.settings.reaction_lines)
        self.last_parts = parts
        usage = Usage()
        reason = trigger.reason
        if trigger.reason == "chatter":
            decision, gate_usage = await self.gate(parts, views)
            usage.add(gate_usage)
            reason = f"chatter (engaged={engaged}) -> gate: {decision}"
            if decision == "none":
                log.info("turn %s | %s | prompt: %s", reason, usage.summary(), changes)
                return SKIPPED
            trigger = replace(trigger, reason=decision)
        parts = replace(parts, tail=await self.tail(trigger, views))
        ctx = ToolContext(settings=self.settings, store=self.store, channel=channel, http=self.http)
        try:
            result = await self.agent.run(build_messages(parts), ctx)
        finally:  # even if the model call died halfway, the tools before it did run
            if ctx.calls:
                await self.store.record_tools(ctx.calls, self.now())
        usage.add(result.usage)
        log.info(
            "turn %s | steps=%d silent=%s | %s | prompt: %s%s",
            reason,
            result.steps,
            result.silent,
            usage.summary(),
            changes,
            "".join(f" | {n}" for n in ctx.notes),
        )

        if result.text:
            # Use a Discord reply only if the chat has moved on since the trigger message
            # (last_message_id also counts what arrived during this turn).
            reply_to = None
            latest = max(views[-1].id if views else 0, getattr(channel, "last_message_id", 0) or 0)
            if trigger.message_id and trigger.message_id != latest:
                # fail_if_not_exists=False: if that message was deleted meanwhile, Discord
                # sends a normal message instead of rejecting the whole reply.
                reply_to = discord.MessageReference(
                    message_id=trigger.message_id,
                    channel_id=getattr(channel, "id", 0) or self.settings.channel_id,
                    fail_if_not_exists=False,
                )
            await send_reply(channel, result.text, reply_to=reply_to)
        return result
