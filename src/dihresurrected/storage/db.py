import hashlib
import logging
import re
from datetime import UTC, datetime, timedelta

import aiosqlite

from ..discord_io.history import MsgEvent

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS refs (
    ref TEXT PRIMARY KEY,
    message_id INTEGER NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS vision_cache (
    sha256 TEXT PRIMARY KEY,
    caption TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    model TEXT NOT NULL,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    completion_tokens INTEGER,
    cost REAL
);
CREATE TABLE IF NOT EXISTS messages (
    message_id INTEGER PRIMARY KEY,
    author TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS message_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    author TEXT NOT NULL,
    before TEXT,
    after TEXT,
    edit_no INTEGER NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS message_events_msg ON message_events (message_id);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Full-text index over message text, kept in sync with `messages` by triggers. The trigram
# tokenizer matches any 3+ character substring, case-insensitively, in any language.
SEARCH_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, content='messages', content_rowid='message_id', tokenize='trigram case_sensitive 0'
);
CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts (rowid, content) VALUES (new.message_id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content)
    VALUES ('delete', old.message_id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_update AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content)
    VALUES ('delete', old.message_id, old.content);
    INSERT INTO messages_fts (rowid, content) VALUES (new.message_id, new.content);
END;
"""

_TERMS = re.compile(r'"([^"]+)"|(\S+)')


def search_terms(query: str) -> list[str]:
    """'pizza "is good" ok' -> ['pizza', 'is good', 'ok']. Quotes keep a phrase together."""
    return [(a or b).strip() for a, b in _TERMS.findall(query or "") if (a or b).strip()]


DISCORD_EPOCH_MS = 1420070400000


def snowflake_at(dt: datetime) -> int:
    """Smallest Discord id that could have been created at `dt`."""
    return (int(dt.timestamp() * 1000) - DISCORD_EPOCH_MS) << 22


class Store:
    """Thin async wrapper around the state database."""

    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    @classmethod
    async def open(cls, path) -> "Store":
        db = await aiosqlite.connect(path)
        await db.executescript(SCHEMA)
        async with db.execute("SELECT 1 FROM sqlite_master WHERE name = 'messages_fts'") as cur:
            had_index = await cur.fetchone() is not None
        await db.executescript(SEARCH_SCHEMA)
        if not had_index:  # first start with search: index the messages stored so far
            await db.execute("INSERT INTO messages_fts (messages_fts) VALUES ('rebuild')")
        # SQLite's own lower() only knows ASCII; this one folds any language.
        await db.create_function(
            "casefold", 1, lambda t: t.casefold() if t else t, deterministic=True
        )
        await db.commit()
        return cls(db)

    async def close(self) -> None:
        await self.db.close()

    # --- short message refs -------------------------------------------------

    async def _ref_of(self, message_id: int) -> str | None:
        async with self.db.execute(
            "SELECT ref FROM refs WHERE message_id = ?", (message_id,)
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def ref_for(self, message_id: int) -> str:
        """Stable short ref (hex, no '#') for a Discord message id."""
        ref = await self._ref_of(message_id)
        if ref:
            return ref
        digest = hashlib.sha1(str(message_id).encode()).hexdigest()
        for n in range(3, len(digest) + 1):
            try:
                await self.db.execute(
                    "INSERT INTO refs (ref, message_id) VALUES (?, ?)", (digest[:n], message_id)
                )
                await self.db.commit()
                return digest[:n]
            except aiosqlite.IntegrityError:
                # Either the prefix belongs to another message (try a longer one), or a
                # concurrent call just gave this message its ref (use that).
                ref = await self._ref_of(message_id)
                if ref:
                    return ref
        raise RuntimeError(f"could not allocate ref for {message_id}")

    async def message_for(self, ref: str) -> int | None:
        async with self.db.execute(
            "SELECT message_id FROM refs WHERE ref = ?", (ref.strip().lstrip("#").lower(),)
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    # --- vision captions ---------------------------------------------------

    async def caption_get(self, key: str) -> str | None:
        async with self.db.execute(
            "SELECT caption FROM vision_cache WHERE sha256 = ?", (key,)
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def caption_set(self, key: str, caption: str) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO vision_cache (sha256, caption) VALUES (?, ?)", (key, caption)
        )
        await self.db.commit()

    async def message_text(self, message_id: int) -> str | None:
        """The stored text of a message, if the bot saw it arrive."""
        row = await self._stored(message_id)
        return row[1] if row else None

    # --- message text, edits and deletions --------------------------------

    async def remember_message(self, message_id: int, author: str, content: str) -> None:
        """Store the text of a new message so later edits and deletions can show it."""
        await self.db.execute(
            "INSERT OR IGNORE INTO messages (message_id, author, content) VALUES (?, ?, ?)",
            (message_id, author, content),
        )
        await self.db.commit()

    async def _stored(self, message_id: int) -> tuple[str, str] | None:
        async with self.db.execute(
            "SELECT author, content FROM messages WHERE message_id = ?", (message_id,)
        ) as cur:
            row = await cur.fetchone()
        return (row[0], row[1]) if row else None

    async def _add_event(self, message_id, kind, author, before, after, edit_no, at) -> None:
        await self.db.execute(
            "INSERT INTO message_events (message_id, kind, author, before, after, edit_no, at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (message_id, kind, author, before, after, edit_no, at.astimezone(UTC).isoformat()),
        )

    async def record_edit(
        self,
        message_id: int,
        author: str,
        before: str | None,
        after: str,
        at: datetime,
    ) -> bool:
        """Record an edit. `before` is a fallback for when the message was never stored.

        Returns False (and records nothing) when the text did not change: Discord also sends
        edit events for embeds loading and pins.
        """
        stored = await self._stored(message_id)
        if stored:
            before = stored[1]
        if before == after:
            return False
        async with self.db.execute(
            "SELECT COUNT(*) FROM message_events WHERE message_id = ? AND kind = 'edit'",
            (message_id,),
        ) as cur:
            (count,) = await cur.fetchone()
        await self._add_event(message_id, "edit", author, before, after, count + 1, at)
        await self.db.execute(
            "INSERT INTO messages (message_id, author, content) VALUES (?, ?, ?)"
            " ON CONFLICT(message_id) DO UPDATE SET content = excluded.content",
            (message_id, author, after),
        )
        await self.db.commit()
        return True

    async def record_delete(
        self,
        message_id: int,
        author: str | None,
        content: str | None,
        at: datetime,
    ) -> None:
        """Record a deletion. `author`/`content` are fallbacks for messages never stored."""
        stored = await self._stored(message_id)
        if stored:
            author, content = stored
        await self._add_event(message_id, "delete", author or "someone", content, None, 0, at)
        await self.db.execute("DELETE FROM messages WHERE message_id = ?", (message_id,))
        await self.db.commit()

    async def record_tools(self, calls: list[str], at: datetime) -> None:
        """Record which tools the bot used in one turn, for the transcript."""
        await self._add_event(0, "tools", "you", None, "; ".join(calls), 0, at)
        await self.db.commit()

    async def events_since(self, last_id: int) -> list[MsgEvent]:
        """Edits, deletions and tool use recorded after event `last_id`, oldest first."""
        async with self.db.execute(
            "SELECT id, message_id, kind, author, before, after, edit_no, at"
            " FROM message_events WHERE id > ? ORDER BY id",
            (last_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [MsgEvent(*r[:7], at=datetime.fromisoformat(r[7])) for r in rows]

    async def prune_events(self, days: int = 30) -> None:
        """Forget events older than `days`. Message text is kept: it is the
        searchable archive (search_messages)."""
        cutoff = datetime.now(UTC) - timedelta(days=days)
        await self.db.execute("DELETE FROM message_events WHERE at < ?", (cutoff.isoformat(),))
        await self.db.commit()

    # --- the archive: every message of the channel, searchable ---------------

    async def archive_bounds(self) -> tuple[int | None, int | None]:
        """Oldest and newest stored message ids."""
        async with self.db.execute("SELECT MIN(message_id), MAX(message_id) FROM messages") as cur:
            lo, hi = await cur.fetchone()
        return lo, hi

    async def archive_forget(self, message_id: int) -> None:
        """Drop a message from the archive (found deleted on Discord)."""
        await self.db.execute("DELETE FROM messages WHERE message_id = ?", (message_id,))
        await self.db.commit()

    async def archive_refresh(self, message_id: int, author: str, content: str) -> None:
        """Replace an archived message's text with what Discord has now."""
        await self.db.execute(
            "INSERT INTO messages (message_id, author, content) VALUES (?, ?, ?)"
            " ON CONFLICT(message_id) DO UPDATE SET content = excluded.content",
            (message_id, author, content),
        )
        await self.db.commit()

    async def archive_many(self, rows: list[tuple[int, str, str]]) -> None:
        """Store (message_id, author, content) rows; messages already stored are kept as is."""
        await self.db.executemany(
            "INSERT OR IGNORE INTO messages (message_id, author, content) VALUES (?, ?, ?)", rows
        )
        await self.db.commit()

    async def search_messages(
        self,
        query: str = "",
        author: str = "",
        after_id: int | None = None,
        before_id: int | None = None,
        limit: int = 10,
    ) -> tuple[int, list[tuple[int, str, str]]]:
        """(total matches, newest `limit` matches as (message_id, author, content)).

        Every term must appear. Terms of 3+ characters use the full-text index; shorter ones
        fall back to a plain substring check.
        """
        where, args = ["content != ''"], []  # joins and pins are stored without text
        terms = search_terms(query)
        long_terms = [t for t in terms if len(t) >= 3]
        if long_terms:
            match = " AND ".join('"' + t.replace('"', '""') + '"' for t in long_terms)
            where.append(
                "message_id IN (SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?)"
            )
            args.append(match)
        for t in terms:
            if len(t) < 3:
                where.append("instr(casefold(content), ?) > 0")
                args.append(t.casefold())
        if author.strip():
            where.append("instr(casefold(author), ?) > 0")
            args.append(author.strip().casefold())
        if after_id is not None:
            where.append("message_id >= ?")
            args.append(after_id)
        if before_id is not None:
            where.append("message_id < ?")
            args.append(before_id)
        clause = " WHERE " + " AND ".join(where)
        async with self.db.execute(f"SELECT COUNT(*) FROM messages{clause}", args) as cur:
            (total,) = await cur.fetchone()
        async with self.db.execute(
            f"SELECT message_id, author, content FROM messages{clause}"
            " ORDER BY message_id DESC LIMIT ?",
            [*args, limit],
        ) as cur:
            rows = await cur.fetchall()
        return total, [tuple(r) for r in rows]

    async def messages_around(
        self, message_id: int, before: int = 3, after: int = 3
    ) -> list[tuple[int, str, str]]:
        """The message and its neighbors in the archive, oldest first."""
        async with self.db.execute(
            "SELECT message_id, author, content FROM messages WHERE message_id < ?"
            " ORDER BY message_id DESC LIMIT ?",
            (message_id, before),
        ) as cur:
            older = list(reversed(await cur.fetchall()))
        async with self.db.execute(
            "SELECT message_id, author, content FROM messages WHERE message_id >= ?"
            " ORDER BY message_id LIMIT ?",
            (message_id, after + 1),
        ) as cur:
            newer = await cur.fetchall()
        return [tuple(r) for r in older + newer]

    # --- usage --------------------------------------------------------------

    async def log_usage(
        self,
        model: str,
        prompt_tokens: int | None,
        cached_tokens: int | None,
        completion_tokens: int | None,
        cost: float | None,
    ) -> None:
        await self.db.execute(
            "INSERT INTO usage (model, prompt_tokens, cached_tokens, completion_tokens, cost)"
            " VALUES (?, ?, ?, ?, ?)",
            (model, prompt_tokens, cached_tokens, completion_tokens, cost),
        )
        await self.db.commit()

    # --- kv -----------------------------------------------------------------

    async def kv_get(self, key: str, default: str | None = None) -> str | None:
        async with self.db.execute("SELECT value FROM kv WHERE key = ?", (key,)) as cur:
            row = await cur.fetchone()
        return row[0] if row else default

    async def kv_set(self, key: str, value: str) -> None:
        await self.db.execute(
            "INSERT INTO kv (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        await self.db.commit()
