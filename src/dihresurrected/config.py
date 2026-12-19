from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    discord_token: str
    channel_id: int
    admin_user_id: int | None = None
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "deepseek/deepseek-v3.2"
    vision_model: str = "google/gemini-2.5-flash"
    gate_model: str = "deepseek/deepseek-v3.2"
    provider_order: list[str] = ["DeepSeek"]

    searxng_url: str = "http://searxng:8080"
    data_dir: Path = Path("data")
    prompts_dir: Path = Path("prompts")

    tz: str = "UTC"
    quiet_hours: str = "2-9"  # local hours [start, end) with no unprompted activity

    history_min: int = 50  # sticky window trims back to this many messages
    history_max: int = 80  # ...once it grows past this
    max_agent_steps: int = 6
    debounce_seconds: float = 5.0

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
