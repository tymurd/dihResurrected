# dihResurrected

Discord roleplay bot for one channel. It reads recent channel history, talks through
OpenRouter (DeepSeek V3.2), and has tools for md-file memory, SearXNG search, link
reading, self-editing persona, reactions, and editing a small nginx-served site.

## Commands
- `uv sync` / `uv run dihresurrected` (needs `.env`, see `.env.example`)
- `uv run pytest` / `uv run ruff check . && uv run ruff format .`
- `uv run dihresurrected-stats [--days N]` daily calls, tokens, cache % and cost from state.db
- `docker compose up --build` runs the full stack (bot + nginx + searxng)
- CI (`.github/workflows/ci.yml`): lint + tests on every push/PR; pushes to main also publish
  `tymurd1/dih-resurrected` (`latest`, `sha-<commit>`) for amd64 + arm64. Needs the `DOCKERHUB_TOKEN` secret.
- `.env` holds only values that are the same locally and in Docker (tokens, ids, models, TZ).
  Container-only values (`DATA_DIR=/app/data`, `SEARXNG_URL=http://searxng:8080`) live in
  `docker-compose.yml` under `environment:`. Never put them in `.env`. Exception: secrets for
  other containers (`SEARXNG_SECRET`) live in `.env` and are passed to that one service only.

## Layout
- `src/dihresurrected/brain.py` one turn: fetch history → prompt → agent → send (Discord-free, testable)
- `src/dihresurrected/discord_io/` Discord events, history rendering, media to text, sending
- `llm/` OpenRouter client, prompt assembly, vision captioning, agent tool loop
- `tools/` one module per tool group, registered via `@tool` in `tools/registry.py`
- `behavior/` when to act: triggers (debounce, priority), heartbeat. The gate itself is in `brain.py`
- `prompts/system.md` fixed rules (the model must NOT be able to edit it)
- `data/` runtime volume: persona.md, memory/, site/, state.db (gitignored)

## Rules
- **Cache-stable prompts.** DeepSeek prefix caching needs byte-identical prefixes. Keep
  the order in `llm/prompt.py`: tools → persona → system rules → memory index → transcript →
  dynamic tail. Never put timestamps, random values or unordered dicts early. The
  transcript window is append-only (sticky) and only trims at the threshold. Check
  the `turn ... | prompt: ...` log line after prompt changes: it shows the cache % and which
  section changed. Edits and deletions never rewrite old lines:
  they are appended as event lines (`message_events` table, `render_event`).
  Tool use is logged the same way, one line per turn: the calls with shortened arguments, never results.
- **The chat model is text-only.** Media gets to it only as captions from `llm/vision.py`.
- **Tools never raise.** Return an error string the model can act on.
- **File tools are sandboxed.** Memory paths stay inside `data/memory/`, site tools only
  touch `data/site/index.html` (CSS/JS inline, no other files). Validate and slugify names and reject traversal.
  Persona and site edits are snapshotted before writing.
- **`open_link` blocks private/loopback IPs** (SSRF). SearXNG is reached only through `web_search`.
- New tool: add the function in `tools/`, decorate it, add a test. The schema comes from the
  signature and docstring.
- All Discord and LLM I/O is async. Never block the event loop (run Pillow/pypdf in `asyncio.to_thread`).
- Tests use a fake LLM client and fake Discord messages. No network in tests.

## Status
Full design: `docs/PLAN.md`. Build in its phase order (skeleton → talk → tools → senses → life → polish).
Done: phase 1 (skeleton), phase 2 (mention replies, sticky transcript, agent loop, sender,
edit/delete tracking), phase 3 (memory, persona, react/stay_silent, web_search, open_link, site),
phase 4 (vision captions, GIF and video frames, text/PDF files, link previews, pins),
phase 5 (chatter gate on the cached prompt, engaged window, heartbeat, quiet hours, `!shutup`),
phase 6 (per-turn usage and cache log line naming what changed in the prompt, stats command,
persona and site seeds in `prompts/`, copied only when missing).
Also: searchable archive of the whole channel (`discord_io/archive.py` backfills it into the
`messages` table with an FTS5 trigram index; `search_messages` / `show_message` tools).
