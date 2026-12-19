"""First-run setup of the data volume."""

import shutil

from .config import Settings

SITE_SEED = {
    "index.html": '<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8">\n'
    '<link rel="stylesheet" href="style.css">\n<title>my corner</title>\n</head>\n'
    "<body>\n<h1>nothing here yet</h1>\n</body>\n</html>\n",
    "style.css": "body { font-family: monospace; background: #111; color: #eee; }\n",
}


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
    for name, content in SITE_SEED.items():
        p = s.site_dir / name
        if not p.exists():
            p.write_text(content)
