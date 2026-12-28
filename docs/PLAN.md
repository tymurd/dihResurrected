# dihResurrected: Discord RP bot harness

## Context
The repo is a fresh `uv` project (Python 3.12, `src/dihresurrected/__init__.py`, nothing else yet). The goal is a Discord bot that lives in **one channel on one server** and talks like a person. It reads the last ~50 messages and sends them to **DeepSeek V3.2 through OpenRouter**. It uses tools to manage its own long-term memory (md files), web search (local SearXNG), opening links, rewriting its own persona, reacting to messages, and editing a small website served by nginx. Beyond replying when addressed, it should join active conversations and speak up at random times of day. Everything ships with docker compose.

Two constraints from the model choice affect the whole design:
1. **DeepSeek V3.2 is text-only.** To see images and GIFs we need a separate cheap vision model (e.g. `z-ai/glm-5.3-flash` on OpenRouter; Gemini 2.5 Flash was the first choice until OpenRouter retired it). It turns media into text descriptions, which are cached by attachment hash and then put into the transcript.
2. **DeepSeek caching is automatic prefix caching.** Nothing has to be marked, but the prompt *prefix* must be byte-identical between calls, and OpenRouter has to route to a provider that caches. So: pin the provider order, keep a strict prompt layout, and use an append-only "sticky" history window (see Prompt & caching).

## Stack
- `discord.py` 2.x (needs the message_content intent)
- `openai` SDK pointed at `https://openrouter.ai/api/v1` (tool calling, plus `extra_body` for provider routing and usage accounting)
- `httpx` (SearXNG, link fetching), `trafilatura` (article text extraction), `Pillow` (GIF frame sampling), `pypdf` (PDF attachments)
- `pydantic-settings` (env config), `aiosqlite` (state: vision cache, ref-id map, scheduler state, usage log)
- `pytest` + `pytest-asyncio`, `ruff`

## Project structure
```
src/dihresurrected/
  __init__.py            # main(): load config, start bot
  config.py              # Settings (env): tokens, channel id, models, limits, quiet hours
  discord_io/
    client.py            # Bot subclass; on_message, on_raw_reaction_add, pins events -> EventBus
    history.py           # fetch last N msgs, render to transcript lines with short ref ids (#a7)
    media.py             # attachments/embeds -> text: images, GIF frames, tenor/giphy, txt/code/pdf
    sender.py            # send w/ typing delay, split multi-message replies, reply-to, reactions
  llm/
    client.py            # OpenRouter wrapper: provider pinning, retries, usage + cache-hit logging
    prompt.py            # builds message list in cache-stable order
    vision.py            # vision model captioning, cached by sha256 of bytes
    agent.py             # tool loop: call -> run tools -> repeat (max N steps) -> final text
  tools/
    registry.py          # @tool decorator -> JSON schema + dispatcher; errors returned as text
    memory.py            # memory_save, memory_edit, memory_search (search+read), memory_delete
    search.py            # web_search -> SearXNG JSON
    web.py               # open_link -> fetch + extract (SSRF guard, size/time caps)
    persona.py           # persona_view, persona_edit (str-replace) / persona_rewrite, keeps history
    website.py           # site_read, site_write / site_edit for index.html only (inline CSS/JS), versioned
    discord_tools.py     # react(ref, emoji), stay_silent(), pin awareness is passive
  behavior/
    triggers.py          # decides WHEN to run the agent (mention/reply/name -> always; else engagement)
    engagement.py        # per-channel activity state, cheap "chime in?" gate, cooldowns
    heartbeat.py         # random wakeups in waking hours: start topic / react to old msg / do nothing
  storage/
    db.py                # sqlite schema + helpers
prompts/
  system.md              # FIXED core rules (format, tool usage, Discord etiquette). Not model-editable
  persona.default.md     # seed persona, copied to data/ on first run
data/                    # docker volume (gitignored)
  persona.md, persona_history/, memory/*.md, site/index.html, site_history/, state.db
tests/
docker/
  Dockerfile, nginx.conf, searxng/settings.yml
docker-compose.yml, .env.example, CLAUDE.md
```

## Core flow
1. **Event in.** `client.py` filters to the configured channel and pushes events (new message, edit, reaction, pin) to `triggers.py`.
2. **Trigger decision** (see Autonomy). Debounce about 3–8 s so bursts of messages are handled as one turn.
3. **Context build.** `history.py` fetches the window and renders each message on one line: `[#a7 | 14:02 | nick] text  (image: <caption>) (replying to #a3)`. Pins show up as a system message (`MessageType.pins_add`) rendered as `* nick pinned #a3`. Reactions on recent messages are shown inline. Ref ids are short hashes mapped to real ids in sqlite, so the model can say `react("#a7","💀")`.
4. **Agent loop.** `agent.py` sends the prompt and tools to the LLM and runs tool calls (max ~6 steps). The final assistant text is the message. Empty text or `stay_silent` means nothing is sent.
5. **Send.** `sender.py` shows typing for a time based on length, splits on blank lines into up to 3 messages, and can reply to a ref.

## Prompt & caching (DeepSeek prefix cache)
Order from most stable to least stable. Never put anything volatile early:
1. `system.md` (static)
2. tool schemas (static, sorted deterministically)
3. `persona.md` (changes rarely, only when the model edits it)
4. memory index: a list of memory files with a one-line description each (changes when memory is saved). Memory *content* is pulled in with `memory_search`, never injected wholesale.
5. **transcript, sticky window.** The window start stays fixed and new messages are appended. When it exceeds 80 messages, trim back to the latest 50. This means the prefix changes once every ~30 messages instead of on every message. Message edits and new reactions on old messages would also break the prefix, so render reactions only for the last ~5 messages and keep older lines frozen as first rendered.
6. dynamic tail (last user message): current time, why it woke up ("you were mentioned", "heartbeat", "conversation active"), and recent tool results.

OpenRouter: `provider: {order: ["DeepSeek"], allow_fallbacks: true}` and `usage: {include: true}`. Log `cached_tokens` per call so cache hits can be checked.

## Media understanding
- Images (attachments, embeds, stickers): vision model caption, cached by hash.
- GIFs (attached, or Tenor/Giphy links): resolve the media URL, sample 4 frames with Pillow, send all of them to the vision model in one call, cache "GIF: …".
- Text/code files: inline up to N KB. PDFs: extract text with pypdf, truncated.
- Links in messages are not auto-fetched (cost and cache churn). The model calls `open_link` when it wants to.

## Tools (model-callable)
| tool | notes |
|---|---|
| `memory_save(name, description, content)` | writes `data/memory/<slug>.md` with frontmatter `description` |
| `memory_edit(name, old, new)` | str-replace, must match exactly once |
| `memory_search(query, read=false)` | keyword/fuzzy over names, descriptions and bodies. `read=true` or an exact name returns the full content |
| `memory_delete(name)` | moves the file to `memory/.trash` |
| `web_search(query)` | SearXNG `format=json`, top 5 results (title/url/snippet) |
| `open_link(url)` | httpx + trafilatura, 8k-char cap; blocks private IPs |
| `persona_view()` / `persona_edit(old,new)` / `persona_rewrite(text, reason)` | every change is snapshotted to `persona_history/` with the reason; size cap ~6k chars |
| `site_read()` / `site_edit(old, new)` / `site_write(content)` | only `index.html`, CSS/JS inline; versioned; size cap |
| `react(ref, emoji)` | unicode or server custom emoji by name |
| `stay_silent(reason)` | explicitly ends the turn with no message |

Tool errors come back to the model as text so it can retry. Tools never raise into the loop.

## Autonomy (engagement + heartbeat)
- **Always respond:** @mention, reply to the bot, its name said in text, DM-like pings.
- **Active conversation:** state is "engaged" for ~10 min after the bot last spoke, or when message rate is high. For new messages in that state, after debounce, run the full agent; the model can `stay_silent`. Outside that state, roll a small probability (scaled by activity) to run a **cheap gate**: a short single-call prompt on the last ~10 msgs that returns `{"act": "reply"|"react"|"none"}`. Only "reply"/"react" escalates to the full agent.
- **Heartbeat:** schedule the next wakeup at a random time (exponential, mean ~2–3 h) within waking hours (configurable TZ, quiet hours). On wakeup the agent gets "you're bored / it's quiet" and may post, react to something older, update its website or memory, or do nothing.
- **Guards:** min gap between unprompted messages, max unprompted per hour, global daily token/cost budget, ignore other bots, stop-word/kill switch via an env-configured admin user id (`!shutup` pauses autonomy).

## Docker
- `Dockerfile`: `python:3.12-slim` with uv in a multi-stage build; `uv sync --frozen --no-dev`; non-root user; entrypoint `dihresurrected`.
- `docker-compose.yml`: `bot` (volume `./data:/app/data`), `nginx` (serves `./data/site` read-only, `Cache-Control: no-cache` so edits show up immediately), `searxng` (internal only, `settings.yml` with `formats: [html, json]` and limiter off for internal use).
- `.env.example`: `DISCORD_TOKEN, CHANNEL_ID, ADMIN_USER_ID, OPENROUTER_API_KEY, CHAT_MODEL=deepseek/deepseek-v3.2, VISION_MODEL, GATE_MODEL, TZ, QUIET_HOURS, SEARXNG_URL=http://searxng:8080`.

## CLAUDE.md (to be created at repo root)
```markdown
# dihResurrected

Discord roleplay bot for one channel. It reads recent channel history, talks through
OpenRouter (DeepSeek V3.2), and has tools for md-file memory, SearXNG search, link
reading, self-editing persona, reactions, and editing a small nginx-served site.

## Commands
- `uv sync` / `uv run dihresurrected` (needs `.env`, see `.env.example`)
- `uv run pytest` / `uv run ruff check . && uv run ruff format .`
- `docker compose up --build` runs the full stack (bot + nginx + searxng)

## Layout
- `src/dihresurrected/discord_io/` Discord events, history rendering, media to text, sending
- `llm/` OpenRouter client, prompt assembly, vision captioning, agent tool loop
- `tools/` one module per tool group, registered via `@tool` in `tools/registry.py`
- `behavior/` when to act: triggers, engagement gate, heartbeat
- `prompts/system.md` fixed rules (the model must NOT be able to edit it)
- `data/` runtime volume: persona.md, memory/, site/, state.db (gitignored)

## Rules
- **Cache-stable prompts.** DeepSeek prefix caching needs byte-identical prefixes. Keep
  the order in `llm/prompt.py`: system → tools → persona → memory index → transcript →
  dynamic tail. Never put timestamps, random values or unordered dicts early. The
  transcript window is append-only (sticky) and only trims at the threshold. Check
  `cached_tokens` in logs after prompt changes.
- **The chat model is text-only.** Media gets to it only as captions from `llm/vision.py`.
- **Tools never raise.** Return an error string the model can act on.
- **File tools are sandboxed.** Memory paths stay inside `data/memory/`, site tools only
  touch `index.html` (CSS/JS inline). Validate and slugify names and reject traversal.
  Persona and site edits are snapshotted before writing.
- **`open_link` blocks private/loopback IPs** (SSRF). SearXNG is reached only through `web_search`.
- New tool: add the function in `tools/`, decorate it, add a test. The schema comes from the
  signature and docstring.
- All Discord and LLM I/O is async. Never block the event loop (run Pillow/pypdf in `asyncio.to_thread`).
- Tests use a fake LLM client and fake Discord messages. No network in tests.
```

## Implementation phases
1. **Skeleton:** config, sqlite, discord client that logs channel messages, Dockerfile + compose, CLAUDE.md, `.env.example`.
2. **Talk:** history rendering with ref ids, prompt builder, OpenRouter client, agent loop without tools, sender. Mentions only.
3. **Tools:** registry, then memory, persona, react/stay_silent, search, open_link, website.
4. **Senses:** vision captioning, GIF frames, file/PDF reading, pin events, reactions in the transcript.
5. **Life:** engagement gate, heartbeat, rate limits, budget, admin kill switch.
6. **Polish:** cache-hit logging/tuning, persona seed, site seed page.

## Verification
- `uv run pytest`: unit tests for prompt-order stability (same input gives identical prefix bytes; appending one message only changes the tail), the sticky window trim, the tool registry schema output, memory/persona/site sandboxing (traversal rejected, snapshots written), SSRF guard, GIF frame sampling, and an agent loop with a scripted fake LLM (tool call → result → final text / silence).
- `docker compose up --build` with a test server and channel. Checklist: mention → reply; reply chain → reply; send image and GIF → bot describes them; pin a message → bot notices; ask it to remember something, restart the container, ask again; ask it to search something current; paste a link and ask about it; ask it to change its personality → `data/persona.md` and history change; ask it to restyle its site → `http://localhost:8080` updates; check that logs show non-zero `cached_tokens` on consecutive turns; leave it idle and confirm a heartbeat post within the configured window (use a short mean for testing).
