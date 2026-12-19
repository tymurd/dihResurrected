import logging

import discord

from ..config import Settings

log = logging.getLogger(__name__)


class Bot(discord.Client):
    def __init__(self, settings: Settings):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)
        self.settings = settings

    async def on_ready(self) -> None:
        log.info("logged in as %s, watching channel %s", self.user, self.settings.channel_id)

    async def on_message(self, message: discord.Message) -> None:
        if message.channel.id != self.settings.channel_id or message.author == self.user:
            return
        # Phase 2: hand off to behavior.triggers
        log.info("[%s] %s: %s", message.type.name, message.author.display_name, message.content)
