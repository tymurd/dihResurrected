from dihresurrected.bootstrap import ensure_data_dir
from dihresurrected.config import Settings


def test_bootstrap_creates_data_dir(tmp_path):
    s = Settings(
        discord_token="x", channel_id=1, openrouter_api_key="x", data_dir=tmp_path / "data"
    )
    ensure_data_dir(s)
    assert s.persona_path.read_text().startswith("# Persona")
    assert (s.site_dir / "index.html").exists()
    assert s.memory_dir.is_dir()


def test_bot_does_not_shadow_discord_client_attributes(settings):
    """discord.Client keeps its own state on attributes like `http`; ours must not clobber them."""
    from discord.http import HTTPClient

    from dihresurrected.discord_io.client import Bot

    bot = Bot(settings)
    assert isinstance(bot.http, HTTPClient)
