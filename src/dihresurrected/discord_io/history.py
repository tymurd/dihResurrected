"""Turn Discord messages into transcript lines, and keep a cache-friendly window of them.

Lines are rendered once, when a message first enters the window, and are never re-rendered.
This keeps the transcript prefix byte-identical between turns so DeepSeek's prefix cache can
hit. Edits and deletions are not applied to old lines; they are appended as new event lines
(`* alice edited #a7 ...`). Reactions are the exception: they are appended at prompt build
time, only for the last few lines.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import discord


@dataclass(frozen=True)
class MsgView:
    """The parts of a Discord message the transcript needs. Plain data, easy to fake in tests."""

    id: int
    author: str
    is_self: bool
    created_at: datetime
    content: str = ""
    kind: str = "default"  # default | pin | join | other
    reply_to_id: int | None = None
    pinned_id: int | None = None
    attachments: tuple[str, ...] = ()
    reactions: tuple[tuple[str, int], ...] = ()

    def referenced_ids(self) -> list[int]:
        return [i for i in (self.id, self.reply_to_id, self.pinned_id) if i is not None]


def view_from_message(m: discord.Message, self_id: int) -> MsgView:
    if m.type == discord.MessageType.pins_add:
        kind = "pin"
    elif m.type == discord.MessageType.new_member:
        kind = "join"
    elif m.type in (discord.MessageType.default, discord.MessageType.reply):
        kind = "default"
    else:
        kind = "other"

    ref_id = m.reference.message_id if m.reference else None
    attachments = tuple(
        f"{'image' if (a.content_type or '').startswith('image/') else 'file'}: {a.filename}"
        for a in m.attachments
    ) + tuple(f"sticker: {s.name}" for s in m.stickers)
    reactions = tuple((str(r.emoji), r.count) for r in m.reactions)

    return MsgView(
        id=m.id,
        author=m.author.display_name,
        is_self=m.author.id == self_id,
        created_at=m.created_at,
        content=m.clean_content if kind != "other" else m.system_content,
        kind=kind,
        reply_to_id=ref_id if kind == "default" else None,
        pinned_id=ref_id if kind == "pin" else None,
        attachments=attachments,
        reactions=reactions,
    )


def message_text(v: MsgView) -> str:
    """The text of a message with its attachments, as stored for edit/delete history."""
    parts = [v.content] if v.content else []
    parts.extend(f"({a})" for a in v.attachments)
    return " ".join(parts)


@dataclass(frozen=True)
class MsgEvent:
    """A recorded edit or deletion of a channel message."""

    id: int
    message_id: int
    kind: str  # edit | delete
    author: str
    before: str | None  # None when the bot never saw the earlier text
    after: str | None  # new text for edits, None for deletes
    edit_no: int  # 1 for the first edit of a message, 2 for the second, ...; 0 for deletes
    at: datetime


def _quote(text: str | None) -> str:
    if text is None:
        return "(text unknown)"
    return '"' + text.replace("\n", "\n  ") + '"'


def render_event(e: MsgEvent, ref: str, tz: ZoneInfo) -> str:
    ts = e.at.astimezone(tz).strftime("%H:%M")
    if e.kind == "edit":
        return (
            f"[{ts}] * {e.author} edited #{ref} (edit {e.edit_no}): "
            f"{_quote(e.before)} -> {_quote(e.after)}"
        )
    return f"[{ts}] * {e.author}'s message #{ref} was deleted. It said: {_quote(e.before)}"


def render_line(v: MsgView, refs: dict[int, str], tz: ZoneInfo) -> str:
    """One transcript line. `refs` must contain every id from `v.referenced_ids()`."""
    ts = v.created_at.astimezone(tz).strftime("%H:%M")
    ref = refs[v.id]
    name = f"{v.author} (you)" if v.is_self else v.author

    if v.kind == "pin":
        target = f"#{refs[v.pinned_id]}" if v.pinned_id else "a message"
        return f"[#{ref} | {ts}] * {v.author} pinned {target}"
    if v.kind == "join":
        return f"[#{ref} | {ts}] * {v.author} joined the server"
    if v.kind == "other":
        return f"[#{ref} | {ts}] * {v.content or 'system message'}"

    parts: list[str] = []
    if v.reply_to_id:
        parts.append(f"(replying to #{refs[v.reply_to_id]})")
    body = message_text(v)
    if body:
        parts.append(body.replace("\n", "\n  "))
    return f"[#{ref} | {ts} | {name}] " + " ".join(parts)


def format_reactions(reactions: Iterable[tuple[str, int]]) -> str:
    items = [f"{e}×{n}" if n > 1 else e for e, n in reactions]
    return f"  [reactions: {' '.join(items)}]" if items else ""


@dataclass
class StickyWindow:
    """Append-only list of rendered lines that trims in big steps.

    Grows until it holds more than `max_size` lines, then drops back to the newest `min_size`.
    Between trims the start of the window never moves, so the prompt prefix stays cacheable.
    Each line is keyed by its message id, or None for event lines (edits, deletions).
    """

    min_size: int
    max_size: int
    lines: list[tuple[int | None, str]] = field(default_factory=list)
    last_id: int = 0  # newest message id ever added

    def new_items(self, views: Iterable[MsgView]) -> list[MsgView]:
        """Views not yet in the window, oldest first. On first fill, only the newest min_size."""
        fresh = sorted((v for v in views if v.id > self.last_id), key=lambda v: v.id)
        return fresh[-self.min_size :] if not self.lines else fresh

    def extend(self, lines: Iterable[tuple[int | None, str]]) -> None:
        for mid, line in lines:
            self.lines.append((mid, line))
            if mid is not None and mid > self.last_id:
                self.last_id = mid
        if len(self.lines) > self.max_size:
            self.lines = self.lines[-self.min_size :]

    def render(
        self, reactions: dict[int | None, str] | None = None, reaction_lines: int = 5
    ) -> str:
        reactions = reactions or {}
        cutoff = len(self.lines) - reaction_lines
        out = []
        for i, (mid, line) in enumerate(self.lines):
            out.append(line + reactions.get(mid, "") if i >= cutoff else line)
        return "\n".join(out)
