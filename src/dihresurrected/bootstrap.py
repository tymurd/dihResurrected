"""First-run setup of the data volume.

Seeds are copied only when the file doesn't exist yet. The persona, memories and site in
data/ belong to the bot: a restart (or a rebuilt container, since data/ is a mounted folder)
never touches them.
"""

import logging
import re
import shutil

from .config import Settings
from .tools.snapshots import snapshot

log = logging.getLogger(__name__)

_CSS_LINK = re.compile(
    r'[ \t]*<link[^>]*href=["\']?(?:\./)?style\.css["\']?[^>]*>\n?', re.IGNORECASE
)


def inline_old_stylesheet(s: Settings) -> None:
    """One-time migration: the site used to be index.html + style.css; now it is one file.

    Moves style.css into a <style> tag where the <link> was. Both old files are snapshotted.
    """
    css_path = s.site_dir / "style.css"
    page_path = s.site_dir / "index.html"
    if not css_path.exists():
        return
    history = s.data_dir / "site_history"
    if page_path.exists():
        page = page_path.read_text()
        style = f"<style>\n{css_path.read_text().rstrip()}\n</style>\n"
        if _CSS_LINK.search(page):
            page = _CSS_LINK.sub(lambda _: style, page, count=1)
        elif "</head>" in page:
            page = page.replace("</head>", style + "</head>", 1)
        else:
            page = style + page
        snapshot(page_path, history, "inline style.css (migration)")
        page_path.write_text(page)
    snapshot(css_path, history, "inlined into index.html (migration)")
    css_path.unlink()
    log.info("moved style.css into index.html")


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
    inline_old_stylesheet(s)
    page = s.site_dir / "index.html"
    if not page.exists():
        shutil.copy(s.prompts_dir / "site.default.html", page)
        log.info("created the starter site")
