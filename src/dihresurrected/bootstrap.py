"""First-run setup of the data volume.

Seeds are copied only when the file doesn't exist yet. The persona, memories and site in
data/ belong to the bot: a restart (or a rebuilt container, since data/ is a mounted folder)
never touches them.
"""

import logging
import shutil

from .config import Settings

log = logging.getLogger(__name__)


def ensure_data_dir(s: Settings) -> None:
    for d in (
        s.data_dir,
        s.memory_dir,
        s.site_dir,
        s.data_dir / "persona_history",
        s.data_dir / "site_history",
    ):
        d.mkdir(parents=True, exist_ok=True)
    if not s.persona_path.exists():
        shutil.copy(s.prompts_dir / "persona.default.md", s.persona_path)
    page = s.site_dir / "index.html"
    if not page.exists():
        shutil.copy(s.prompts_dir / "site.default.html", page)
        log.info("created the starter site")
