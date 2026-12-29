import asyncio
import contextlib
import logging
from datetime import UTC, datetime, timedelta

import discord
import httpx

from ..behavior.heartbeat import Heartbeat
from ..behavior.triggers import Trigger, TurnScheduler, is_addressed
from ..brain import Brain
from ..config import Settings
from ..llm.client import OpenRouterClient
from ..llm.vision import Vision
from ..storage.db import Store
from ..tools import registry
from .archive import backfill, catchup_start
from .history import stored_text, view_from_message
from .media import MediaReader

log = logging.getLogger(__name__)

MUTE_KEY = "muted_until"


class Bot(discord.Client):
    def __init__(self, settings: Settings):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)
        self.settings = settings
        self.store: Store | None = None
        self.brain: Brain | None = None
        self.scheduler: TurnScheduler | None = None
        self.heartbeat: Heartbeat | None = None
        self._archive_newest: int | None = None
        self._archive_task: asyncio.Task | None = None
        self.web_http: httpx.AsyncClient | None = None

    async def setup_hook(self) -> None:
        self.store = await Store.open(self.settings.db_path)
        await self.store.prune_events()
        # Read before connecting: live messages arriving later must not hide the offline gap.
        self._archive_newest = await catchup_start(self.store)
        llm = OpenRouterClient(
            self.settings, on_usage=self.store.log_usage, reasoning=self.settings.chat_reasoning
        )
        self.web_http = httpx.AsyncClient(
            headers={"User-Agent": "Mozilla/5.0 (compatible; dihbot/0.1)"},
            timeout=20,
            trust_env=False,  # no proxy env vars: open_link pins addresses and checks TLS by name
        )
        vision_llm = OpenRouterClient(
            self.settings,
            model=self.settings.vision_model,
            on_usage=self.store.log_usage,
            provider_order=[],  # not DeepSeek: let OpenRouter route the vision model
            max_tokens=1000,  # room for the model's thinking plus the caption
            reasoning=self.settings.vision_reasoning,
        )
        media = MediaReader(self.store, self.web_http, Vision(vision_llm), self.settings)
        self.brain = Brain(
            self.settings, self.store, llm, registry, http=self.web_http, media=media
        )
        self.scheduler = TurnScheduler(
            self._run_turn,
            self.settings.debounce_seconds,
            self.settings.max_wait_seconds,
            self.settings.turn_timeout_seconds,
        )
        self.heartbeat = Heartbeat(self.settings, self.store, self.scheduler.request)
        self.heartbeat.start()

    async def on_ready(self) -> None:
        log.info("logged in as %s, watching channel %s", self.user, self.settings.channel_id)
        if self.settings.archive_history:
            channel = self.get_channel(self.settings.channel_id) or await self.fetch_channel(
                self.settings.channel_id
            )
            # on_ready repeats after an outage: each run catches up on what was missed.
            newest, self._archive_newest = self._archive_newest, None
            self._archive_task = asyncio.create_task(
                self._archive(self._archive_task, channel, newest)
            )

    async def _archive(self, previous: asyncio.Task | None, channel, newest: int | None) -> None:
        if previous:
            await previous  # one copy at a time; cancelling this one cancels it too
        await backfill(channel, self.store, self._archive_text, newest)

    async def on_disconnect(self) -> None:
        # Read now: live messages after the reconnect must not hide the gap. It fires on every
        # failed attempt, so keep the oldest value until on_ready uses it.
        if self._archive_newest is None:
            self._archive_newest = await catchup_start(self.store)

    def _archive_text(self, message: discord.Message) -> str:
        """Text worth archiving: real chat messages only, not joins, pins and the like."""
        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return ""
        return self._text(message)

    def names(self) -> list[str]:
        """Names that count as talking to the bot."""
        names = list(self.settings.bot_aliases)
        if self.user:
            names.append(self.user.name)
            channel = self.get_channel(self.settings.channel_id)
            guild = getattr(channel, "guild", None)
            me = guild.me if guild else None
            if me and me.display_name not in names:
                names.append(me.display_name)
        return names

    def _text(self, message: discord.Message) -> str:
        return stored_text(view_from_message(message, self.user.id if self.user else 0))

    async def on_message(self, message: discord.Message) -> None:
        if message.channel.id != self.settings.channel_id or self.user is None:
            return
        # Remember every message's text (ours too) so edits and deletions can show it later.
        await self.store.remember_message(
            message.id, message.author.display_name, self._text(message)
        )
        if message.author.id == self.user.id or message.author.bot:
            return
        if await self._admin_command(message):
            return
        author = message.author.display_name
        if is_addressed(message, self.user, self.names()):
            self.scheduler.request(Trigger("addressed", message.id, author))
        else:
            self.scheduler.request(Trigger("chatter", message.id, author))

    # --- !shutup / !wake --------------------------------------------------------

    async def _admin_command(self, message: discord.Message) -> bool:
        """Handle !shutup and !wake from the admin. True if the message was one of them."""
        command = (message.content or "").strip().lower()
        if command not in ("!shutup", "!wake"):
            return False
        if message.author.id != self.settings.admin_user_id:
            return False  # anyone else typing it is just chat
        if command == "!shutup":
            until = datetime.now(UTC) + timedelta(hours=self.settings.shutup_hours)
            await self.store.kv_set(MUTE_KEY, until.isoformat())
            if self.scheduler:
                self.scheduler.cancel()  # also stop a reply that's being written right now
            log.info("muted until %s", until.isoformat())
            emoji = "🤐"
        else:
            await self.store.kv_set(MUTE_KEY, "")
            log.info("unmuted")
            emoji = "👍"
        try:
            await message.add_reaction(emoji)
        except discord.HTTPException:
            log.warning("could not react to admin command")
        return True

    async def muted(self) -> bool:
        until = await self.store.kv_get(MUTE_KEY)
        return bool(until) and datetime.fromisoformat(until) > datetime.now(UTC)

    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        if payload.channel_id != self.settings.channel_id:
            return
        msg = payload.message
        if msg.edited_at is None:  # a pin or a link preview, not an edit by the author
            return
        # The cached copy is only a fallback: the database knows the text across restarts.
        before = self._text(payload.cached_message) if payload.cached_message else None
        if await self.store.record_edit(
            msg.id, msg.author.display_name, before, self._text(msg), msg.edited_at
        ):
            log.info("message %s edited", msg.id)

    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        if payload.channel_id != self.settings.channel_id:
            return
        await self._record_delete(payload.message_id, payload.cached_message)

    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent) -> None:
        if payload.channel_id != self.settings.channel_id:
            return
        cached = {m.id: m for m in payload.cached_messages}
        for mid in sorted(payload.message_ids):
            await self._record_delete(mid, cached.get(mid))

    async def _record_delete(self, message_id: int, cached: discord.Message | None) -> None:
        author = cached.author.display_name if cached else None
        content = self._text(cached) if cached else None
        await self.store.record_delete(message_id, author, content, datetime.now(UTC))
        log.info("message %s deleted", message_id)

    async def _run_turn(self, trigger: Trigger) -> None:
        if await self.muted():  # checked when the turn starts, so !shutup also stops queued ones
            log.info("muted, skipping %s turn", trigger.reason)
            return
        channel = self.get_channel(self.settings.channel_id) or await self.fetch_channel(
            self.settings.channel_id
        )
        await self.brain.run_turn(channel, self.user.id, trigger)

    async def close(self) -> None:
        # Let a running turn finish (bounded) before the connection and database go away.
        if self.heartbeat:
            await self.heartbeat.stop()
        if self._archive_task:
            self._archive_task.cancel()
            with contextlib.suppress(BaseException):  # it logs its own errors
                await self._archive_task  # finish before the database closes
        if self.scheduler:
            await self.scheduler.shutdown()
        await super().close()
        if self.web_http:
            await self.web_http.aclose()
        if self.store:
            await self.store.close()
