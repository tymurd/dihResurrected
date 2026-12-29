"""Long-term memory as markdown files in data/memory/.

Each note is `<slug>.md`:

    ---
    description: one line shown in the prompt's memory index
    ---

    free markdown body

Names are slugified, so a note can never be written outside data/memory/.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from .registry import ToolContext, tool

MAX_NOTE_CHARS = 8000
MAX_DESCRIPTION_CHARS = 200
MAX_INDEX_ENTRIES = 150
SEARCH_RESULTS = 5


def slugify(name: str) -> str:
    """'Bob's Birthday!' -> 'bob-s-birthday', in any alphabet. Empty string if nothing usable is left."""
    slug = re.sub(r"[\W_]+", "-", name.lower()).strip("-")
    return slug[:60].strip("-")


def note_path(memory_dir: Path, name: str) -> Path | None:
    slug = slugify(name)
    if not slug:
        return None
    path = (memory_dir / f"{slug}.md").resolve()
    # Belt and braces: the slug already can't contain '/' or '..'.
    if path.parent != memory_dir.resolve():
        return None
    return path


def parse_note(text: str) -> tuple[str, str]:
    """Split a note file into (description, body)."""
    m = re.match(r"^---\n(.*?)\n---\n\n?(.*)$", text, re.DOTALL)
    if not m:
        return "", text
    desc = ""
    for line in m.group(1).splitlines():
        if line.startswith("description:"):
            desc = line.removeprefix("description:").strip()
    return desc, m.group(2)


def format_note(description: str, body: str) -> str:
    return f"---\ndescription: {description}\n---\n\n{body.strip()}\n"


def _notes(memory_dir: Path) -> list[Path]:
    return sorted(memory_dir.glob("*.md"))


def memory_index(memory_dir: Path) -> str:
    """'- slug: description' lines for the prompt, sorted by name so the prefix is stable."""
    notes = _notes(memory_dir)
    lines = []
    for p in notes[:MAX_INDEX_ENTRIES]:
        desc, _ = parse_note(p.read_text())
        lines.append(f"- {p.stem}: {desc}" if desc else f"- {p.stem}")
    if len(notes) > MAX_INDEX_ENTRIES:
        hidden = len(notes) - MAX_INDEX_ENTRIES
        lines.append(f"({hidden} more notes not listed here; memory_search finds them)")
    return "\n".join(lines)


def _to_trash(memory_dir: Path, path: Path) -> None:
    """Move a note into memory/.trash with a timestamp, instead of losing it."""
    trash = memory_dir / ".trash"
    trash.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    path.rename(trash / f"{path.stem}-{stamp}.md")


@tool
async def memory_save(
    ctx: ToolContext, name: str, description: str, content: str, overwrite: bool = False
) -> str:
    """Save a new memory note (a person, an inside joke, an event, a fact about the chat).

    Args:
        name: short note name, e.g. "bob" or "pizza-incident"
        description: one line saying what the note is about; shown in your memory index
        content: the note itself, markdown
        overwrite: replace an existing note with the same name instead of failing
    """
    path = note_path(ctx.settings.memory_dir, name)
    if path is None:
        return "error: name must contain letters or digits"
    description = " ".join(description.split())
    if not description:
        return "error: description must not be empty"
    if len(description) > MAX_DESCRIPTION_CHARS:
        return f"error: description is over {MAX_DESCRIPTION_CHARS} characters, shorten it"
    if len(content) > MAX_NOTE_CHARS:
        return f"error: content is over {MAX_NOTE_CHARS} characters, split it into notes"
    if path.exists() and not overwrite:
        return (
            f"error: note '{path.stem}' already exists. Use memory_edit to change it, "
            "or memory_save with overwrite=true to replace it"
        )
    if path.exists():  # overwrite: keep the old version in the trash
        _to_trash(ctx.settings.memory_dir, path)
    path.write_text(format_note(description, content))
    ctx.notes.append(f"saved memory {path.stem}")
    return f"saved note '{path.stem}'"


@tool
async def memory_edit(ctx: ToolContext, name: str, old: str, new: str) -> str:
    """Change part of a memory note. `old` must appear exactly once in the note file.

    Args:
        name: the note's name, as shown in your memory index
        old: exact text to replace (the description line can be edited too)
        new: replacement text; empty to delete `old`
    """
    path = note_path(ctx.settings.memory_dir, name)
    if path is None or not path.exists():
        return f"error: no note named '{name}'. Use memory_search to find it"
    text = path.read_text()
    count = text.count(old) if old else 0
    if count != 1:
        where = "not found" if count == 0 else f"found {count} times, include more context"
        return f"error: `old` text {where} in note '{path.stem}'"
    updated = text.replace(old, new, 1)
    desc, body = parse_note(updated)
    if not desc:
        return "error: the edit would remove the description line"
    if len(desc) > MAX_DESCRIPTION_CHARS:
        return f"error: the description would be over {MAX_DESCRIPTION_CHARS} characters"
    if len(body) > MAX_NOTE_CHARS:
        return f"error: the note would be over {MAX_NOTE_CHARS} characters"
    path.write_text(updated)
    ctx.notes.append(f"edited memory {path.stem}")
    return f"edited note '{path.stem}'"


def _score(words: list[str], slug: str, desc: str, body: str) -> int:
    slug, desc, body = slug.lower(), desc.lower(), body.lower()
    score = 0
    for w in words:
        score += 3 * (w in slug) + 2 * (w in desc) + min(body.count(w), 3)
    return score


@tool
async def memory_search(ctx: ToolContext, query: str, read: bool = False) -> str:
    """Search your memory notes by keywords. An exact note name returns the whole note.

    Args:
        query: keywords, or a note name from your memory index
        read: return the full text of the best matches instead of short snippets
    """
    memory_dir = ctx.settings.memory_dir
    exact = note_path(memory_dir, query)
    if exact and exact.exists():
        return f"# {exact.stem}\n{exact.read_text()}"

    words = [w for w in re.findall(r"[^\W_]+", query.lower()) if len(w) > 1]
    if not words:
        return "error: query has no searchable words"
    hits = []
    for p in _notes(memory_dir):
        desc, body = parse_note(p.read_text())
        score = _score(words, p.stem, desc, body)
        if score:
            hits.append((score, p.stem, desc, body))
    if not hits:
        return f"no notes match '{query}'"
    hits.sort(key=lambda h: (-h[0], h[1]))

    out = []
    for _, slug, desc, body in hits[: 3 if read else SEARCH_RESULTS]:
        if read:
            out.append(f"# {slug}\ndescription: {desc}\n\n{body.strip()}")
        else:
            snippet = " ".join(body.split())[:200]
            out.append(f"- {slug}: {desc}\n  {snippet}")
    return "\n\n".join(out) if read else "\n".join(out)


@tool
async def memory_delete(ctx: ToolContext, name: str) -> str:
    """Delete a memory note that is wrong or no longer useful. It is moved to a trash folder.

    Args:
        name: the note's name, as shown in your memory index
    """
    memory_dir = ctx.settings.memory_dir
    path = note_path(memory_dir, name)
    if path is None or not path.exists():
        return f"error: no note named '{name}'"
    _to_trash(memory_dir, path)
    ctx.notes.append(f"deleted memory {path.stem}")
    return f"deleted note '{path.stem}'"
