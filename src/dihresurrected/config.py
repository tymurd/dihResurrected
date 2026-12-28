from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    discord_token: str
    channel_id: int
    admin_user_id: int | None = None
    bot_aliases: list[str] = []  # extra names that count as addressing the bot
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "deepseek/deepseek-v3.2"
    vision_model: str = "z-ai/glm-5.3-flash"
    provider_order: list[str] = ["DeepSeek"]

    searxng_url: str = "http://localhost:8888"  # compose overrides this in the container
    data_dir: Path = Path("data")
    prompts_dir: Path = Path("prompts")

    tz: str = "UTC"
    quiet_hours: str = "0:00-8:30"  # local [start, end) with no unprompted activity

    # autonomy (phase 5)
    engaged_minutes: float = 10  # after the bot speaks, every burst goes to the gate
    gate_chance: float = 0.15  # outside that, the chance a burst goes to the gate at all
    heartbeat_mean_hours: float = 2.5  # average gap between random wakeups
    heartbeat_idle_minutes: float = 20  # a wakeup is skipped if someone spoke this recently
    shutup_hours: float = 2  # how long !shutup silences the bot
    archive_history: bool = True  # copy the whole channel into state.db for search_messages

    history_min: int = 50  # sticky window trims back to this many messages
    history_max: int = 80  # ...once it grows past this
    max_agent_steps: int = 6
    debounce_seconds: float = 10.0  # a burst ends after this long without a new message
    max_wait_seconds: float = 20.0  # ...or this long after it started, whichever is first
    turn_timeout_seconds: float = 300  # a turn running longer than this is stopped
    reaction_lines: int = 5  # only the last N transcript lines show reactions
    max_reply_tokens: int = 8192  # includes hidden reasoning tokens on reasoning models
    # Reasoning effort (off, low, medium, high, or empty for the model's default).
    # Thinking counts against max tokens and costs money; the gate answers one word.
    chat_reasoning: str = ""
    gate_reasoning: str = "off"
    vision_reasoning: str = "low"  # glm-5.3-flash refuses "off"
    max_media_per_turn: int = 8  # vision-model calls per turn; extra media stay unlabeled
    file_inline_chars: int = 3000  # text/pdf attachments are cut to this in the transcript

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def site_dir(self) -> Path:
        return self.data_dir / "site"

    @property
    def persona_path(self) -> Path:
        return self.data_dir / "persona.md"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"
