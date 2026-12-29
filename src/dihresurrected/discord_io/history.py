"""Turn Discord messages into transcript lines, and keep a cache-friendly window of them.

Lines are rendered once, when a message first enters the window, and are never re-rendered.
This keeps the transcript prefix byte-identical between turns so DeepSeek's prefix cache can
hit. Edits and deletions are not applied to old lines; they are appended as new event lines
(`* alice edited #a7 ...`). Reactions are the exception: they are appended at prompt build
time, only for the last few lines.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import discord


@dataclass(frozen=True)
class Media:
    """Something attached to a message that media.py may turn into text.

    kind: attachment (uploaded file), sticker, embed_image (an image or gif link preview),
    link (a link preview with only a title).
    """

    kind: str
    name: str
    url: str = ""
    content_type: str = ""
    size: int = 0
    hint: str = ""  # extra context for the vision model, e.g. "cat dance" from a tenor link

    def label(self) -> str:
        """Short placeholder used before (or instead of) a real description."""
        if self.kind == "sticker":
            return f"sticker: {self.name}"
        if self.kind == "embed_image":
            return f"gif: {self.hint or self.name}" if self.name == "gif" else "image: link"
        if self.kind == "link":
            return f"link: {self.name}"
        kind = media_kind(self.content_type, self.name)
        return f"{kind}: {self.name}"


TEXT_EXTENSIONS = {
    "txt", "md", "py", "js", "ts", "json", "yaml", "yml", "toml", "ini", "cfg", "csv", "log",
    "html", "css", "c", "h", "cpp", "rs", "go", "java", "kt", "sh", "sql", "xml", "lua", "rb",
}  # fmt: skip


def media_kind(content_type: str, filename: str) -> str:
    """image | pdf | text | video | audio | file, from the content type or the extension."""
    ct = (content_type or "").split(";")[0].lower()
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ct.startswith("image/") or ext in {"png", "jpg", "jpeg", "gif", "webp"}:
        return "image"
    if ct == "application/pdf" or ext == "pdf":
        return "pdf"
    if ct.startswith("text/") or ct in {"application/json", "application/xml"}:
        return "text"
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ct.startswith("video/"):
        return "video"
    if ct.startswith("audio/"):
        return "audio"
    return "file"


def gif_hint(url: str) -> str:
    """'https://tenor.com/view/cat-dance-gif-12345' -> 'cat dance'."""
    slug = urlsplit(url or "").path.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"(-gif)?-[0-9A-Za-z]*\d[0-9A-Za-z]*$", "", slug)
    return slug.replace("-", " ").strip()


def media_from_message(m: discord.Message) -> tuple[Media, ...]:
    items = [
        Media("attachment", a.filename, a.url, a.content_type or "", a.size) for a in m.attachments
    ]
    for s in m.stickers:
        ct = {"png": "image/png", "apng": "image/png", "gif": "image/gif"}.get(s.format.name, "")
        items.append(Media("sticker", s.name, s.url if ct else "", ct))
    for e in m.embeds:
        if e.type in ("image", "gifv"):
            name = "gif" if e.type == "gifv" or (e.url or "").endswith(".gif") else "image"
            hint = gif_hint(e.url) if name == "gif" else ""
            if e.type == "gifv" and e.video.proxy_url:
                # tenor/giphy: Discord gives a silent mp4, so we can watch the real motion
                items.append(Media("embed_image", name, e.video.proxy_url, "video/mp4", 0, hint))
            else:
                thumb = e.thumbnail.proxy_url or e.image.proxy_url or ""
                items.append(Media("embed_image", name, thumb, "", 0, hint))
        elif e.title:
            items.append(Media("link", " ".join(e.title.split())[:150]))
    return tuple(items)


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
    attachments: tuple[str, ...] = ()  # labels like "image: cat.png"; media.py fills in real text
    reactions: tuple[tuple[str, int], ...] = ()
    media: tuple[Media, ...] = ()  # what the attachment labels came from
    pinned_text: str | None = None  # for pins: what the pinned message said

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
    content = m.clean_content if kind != "other" else m.system_content
    source = m
    if m.message_snapshots:  # a forward: the message itself is empty, the snapshot has it all
        source = m.message_snapshots[0]
        content = f"(forwarded) {source.content}".strip()
        ref_id = None  # points at the original, often in another channel; not a reply
    media = media_from_message(source) if kind == "default" else ()
    reactions = tuple((str(r.emoji), r.count) for r in m.reactions)

    return MsgView(
        id=m.id,
        author=m.author.display_name,
        is_self=m.author.id == self_id,
        created_at=m.created_at,
        content=content,
        kind=kind,
        reply_to_id=ref_id if kind == "default" else None,
        pinned_id=ref_id if kind == "pin" else None,
        attachments=tuple(x.label() for x in media),
        reactions=reactions,
        media=media,
    )


def message_text(v: MsgView) -> str:
    """The text of a message with its attachment labels, as the transcript shows it."""
    parts = [v.content] if v.content else []
    parts.extend(f"({a})" for a in v.attachments)
    return " ".join(parts)


def stored_text(v: MsgView) -> str:
    """The text kept for edit/delete history and the archive.

    Link previews (embeds) are left out: Discord adds them a moment after the message
    arrives, as an edit event, and that must not look like the author edited anything.
    """
    parts = [v.content] if v.content else []
    parts.extend(f"({m.label()})" for m in v.media if m.kind in ("attachment", "sticker"))
    return " ".join(parts)


@dataclass(frozen=True)
class MsgEvent:
    """A recorded edit or deletion of a channel message, or the tools the bot used in a turn."""

    id: int
    message_id: int  # 0 for tools
    kind: str  # edit | delete | tools
    author: str
    before: str | None  # None when the bot never saw the earlier text
    after: str | None  # new text for edits, the calls for tools, None for deletes
    edit_no: int  # 1 for the first edit of a message, 2 for the second, ...; 0 otherwise
    at: datetime


def _quote(text: str | None) -> str:
    if text is None:
        return "(text unknown)"
    return '"' + text.replace("\n", "\n  ") + '"'


def render_event(e: MsgEvent, ref: str, tz: ZoneInfo) -> str:
    ts = e.at.astimezone(tz).strftime("%H:%M")
    if e.kind == "tools":
        return f"[{ts}] * you used tools: {e.after}"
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
        said = f": {_quote(v.pinned_text)}" if v.pinned_text else ""
        return f"[#{ref} | {ts}] * {v.author} pinned {target}{said}"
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
    Each line is keyed by its message id, or None for event lines (edits, deletions,
    tool use).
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
