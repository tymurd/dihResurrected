import logging


def main() -> None:
    from .bootstrap import ensure_data_dir
    from .config import Settings
    from .discord_io.client import Bot

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = Settings()
    ensure_data_dir(settings)
    Bot(settings).run(settings.discord_token, log_handler=None)
