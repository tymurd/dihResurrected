import logging
from datetime import UTC, datetime

import discord
import httpx

from ..behavior.triggers import Trigger, TurnScheduler, is_addressed
from ..brain import Brain
from ..config import Settings
from ..llm.client import OpenRouterClient
from ..llm.vision import Vision
from ..storage.db import Store
from ..tools import registry
from .history import message_text, view_from_message
from .media import MediaReader

log = logging.getLogger(__name__)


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
        self.web_http: httpx.AsyncClient | None = None

    async def setup_hook(self) -> None:
        self.store = await Store.open(self.settings.db_path)
        await self.store.prune_messages()
        llm = OpenRouterClient(self.settings, on_usage=self.store.log_usage)
        self.web_http = httpx.AsyncClient(
            headers={"User-Agent": "Mozilla/5.0 (compatible; dihbot/0.1)"},
            timeout=20,
        )
        vision_llm = OpenRouterClient(
            self.settings,
            model=self.settings.vision_model,
            on_usage=self.store.log_usage,
            provider_order=[],  # not DeepSeek: let OpenRouter route the vision model
            max_tokens=300,
        )
        media = MediaReader(self.store, self.web_http, Vision(vision_llm), self.settings)
        self.brain = Brain(
            self.settings, self.store, llm, registry, http=self.web_http, media=media
        )
        self.scheduler = TurnScheduler(self._run_turn, self.settings.debounce_seconds)

    async def on_ready(self) -> None:
        log.info("logged in as %s, watching channel %s", self.user, self.settings.channel_id)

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
        return message_text(view_from_message(message, self.user.id if self.user else 0))

    async def on_message(self, message: discord.Message) -> None:
        if message.channel.id != self.settings.channel_id or self.user is None:
            return
        # Remember every message's text (ours too) so edits and deletions can show it later.
        await self.store.remember_message(
            message.id, message.author.display_name, self._text(message)
        )
        if message.author.id == self.user.id or message.author.bot:
            return
        if is_addressed(message, self.user, self.names()):
            self.scheduler.request(Trigger("addressed", message.id, message.author.display_name))

    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        if payload.channel_id != self.settings.channel_id:
            return
        msg = payload.message
        # The cached copy is only a fallback: the database knows the text across restarts.
        before = self._text(payload.cached_message) if payload.cached_message else None
        at = msg.edited_at or datetime.now(UTC)
        if await self.store.record_edit(
            msg.id, msg.author.display_name, before, self._text(msg), at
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
        channel = self.get_channel(self.settings.channel_id) or await self.fetch_channel(
            self.settings.channel_id
        )
        await self.brain.run_turn(channel, self.user.id, trigger)

    async def close(self) -> None:
        # Let a running turn finish (bounded) before the connection and database go away.
        if self.scheduler:
            await self.scheduler.shutdown()
        await super().close()
        if self.web_http:
            await self.web_http.aclose()
        if self.store:
            await self.store.close()
