"""Attachments, stickers and image links -> text for the transcript.

The chat model can't see, so every message entering the transcript has its media replaced
by text, once, right before its line is rendered (lines are frozen after that):

    image / sticker / image link -> vision-model description
    GIF (or animated webp)       -> 4 frames sampled with Pillow, described together
    video (and tenor/giphy gifs) -> 6 frames sampled with PyAV, described together
    text / code file             -> its contents, cut to file_inline_chars
    PDF                          -> its text (pypdf), cut to file_inline_chars
    audio / other                -> just the file name

Descriptions are cached in sqlite by the sha256 of the downloaded bytes, so the same meme
posted twice costs one vision call. Downloads only go to Discord's CDN hosts. Every failure
becomes a short note in the label; nothing here raises into the turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

import av
import httpx
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader

from ..llm.vision import Vision
from .history import Media, MsgView, media_kind

log = logging.getLogger(__name__)

DISCORD_HOSTS = ("discordapp.com", "discordapp.net", "discord.com")
MAX_IMAGE_BYTES = 15_000_000
MAX_TEXT_BYTES = 1_000_000
MAX_PDF_BYTES = 20_000_000
MAX_VIDEO_BYTES = 50_000_000
IMAGE_SIDE = 1024  # still images are shrunk to fit this box before captioning
FRAME_SIDE = 512  # GIF frames are smaller: four of them go in one call
GIF_FRAMES = 4
VIDEO_FRAMES = 6
CONCURRENCY = 4


def is_discord_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in DISCORD_HOSTS
    )


# --- pure helpers (sync; run in a thread) --------------------------------------


def _jpeg(frame: Image.Image, side: int) -> bytes:
    frame = frame.convert("RGBA")
    background = Image.new("RGB", frame.size, (255, 255, 255))
    background.paste(frame, mask=frame.getchannel("A"))  # transparent -> white, not black
    background.thumbnail((side, side))
    out = io.BytesIO()
    background.save(out, "JPEG", quality=85)
    return out.getvalue()


def image_frames(data: bytes) -> list[bytes]:
    """One JPEG for a still image, GIF_FRAMES evenly spaced JPEGs for an animation."""
    with Image.open(io.BytesIO(data)) as im:
        n = getattr(im, "n_frames", 1)
        if n <= 1:
            return [_jpeg(ImageOps.exif_transpose(im), IMAGE_SIDE)]
        count = min(GIF_FRAMES, n)
        picks = sorted({round(i * (n - 1) / max(count - 1, 1)) for i in range(count)})
        frames = []
        for i in picks:
            im.seek(i)
            frames.append(_jpeg(im, FRAME_SIDE))
        return frames


@dataclass(frozen=True)
class VideoFrames:
    frames: list[bytes]
    seconds: float
    has_sound: bool


def video_frames(data: bytes, count: int = VIDEO_FRAMES) -> VideoFrames:
    """`count` JPEGs spread evenly over a video, taken from the middle of each slice.

    PyAV seeks to the keyframe before each target time and decodes forward to it, so a long
    video costs about as much as a short one. Raises av.FFmpegError if it can't be read.
    """
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.video:
            raise ValueError("no video stream")
        stream = container.streams.video[0]
        has_sound = bool(container.streams.audio)
        if container.duration:
            seconds = container.duration / av.time_base
        elif stream.duration and stream.time_base:
            seconds = float(stream.duration * stream.time_base)
        else:
            seconds = 0.0
        frames: list[bytes] = []
        if seconds <= 0 or stream.time_base is None:  # unknown length: just the first frame
            for frame in container.decode(stream):
                frames.append(_jpeg(frame.to_image(), FRAME_SIDE))
                break
            return VideoFrames(frames, seconds, has_sound)
        for i in range(count):
            target = seconds * (i + 0.5) / count
            container.seek(int(target / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.time is None or frame.time >= target - 0.05:
                    frames.append(_jpeg(frame.to_image(), FRAME_SIDE))
                    break
        return VideoFrames(frames, seconds, has_sound)


def video_length(seconds: float) -> str:
    """5.2 -> '0:05', 83 -> '1:23'."""
    s = round(seconds)
    return f"{s // 60}:{s % 60:02d}"


def decode_text(data: bytes) -> str | None:
    """Text from a file's bytes, or None if it looks binary."""
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def pdf_text(data: bytes, limit: int) -> tuple[int, str]:
    """(page count, text of the first pages up to about `limit` chars)."""
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")
    parts: list[str] = []
    total = 0
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        parts.append(text)
        total += len(text)
        if total >= limit:
            break
    return len(reader.pages), "\n".join(p for p in parts if p)


def cut(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n[cut off, {len(text)} characters in total]"


# --- the reader ----------------------------------------------------------------


@dataclass
class Budget:
    """How many vision calls this turn may still make."""

    left: int


class MediaReader:
    def __init__(self, store: Any, http: httpx.AsyncClient, vision: Vision, settings: Any):
        self.store = store
        self.http = http
        self.vision = vision
        self.inline_chars = settings.file_inline_chars
        self.max_per_turn = settings.max_media_per_turn
        self._sem = asyncio.Semaphore(CONCURRENCY)

    async def describe_views(self, views: list[MsgView]) -> list[MsgView]:
        """Replace media placeholders with real text for every view that has media."""
        budget = Budget(self.max_per_turn)

        async def one(v: MsgView) -> MsgView:
            if not v.media:
                return v
            labels = await asyncio.gather(*(self.describe(m, budget) for m in v.media))
            return replace(v, attachments=tuple(labels))

        return list(await asyncio.gather(*(one(v) for v in views)))

    async def describe(self, m: Media, budget: Budget) -> str:
        try:
            if m.kind == "link" or not m.url:
                return m.label()
            kind = media_kind(m.content_type, m.name)
            if m.kind in ("sticker", "embed_image") and kind != "video":
                kind = "image"
            if kind == "image":
                return await self._image(m, budget)
            if kind == "video":
                return await self._video(m, budget)
            if kind == "text":
                return await self._text(m)
            if kind == "pdf":
                return await self._pdf(m)
            return m.label()
        except Exception:
            log.exception("could not read %s", m.name)
            return f"{m.label()}, couldn't open it"

    async def _download(self, url: str, limit: int) -> bytes | None:
        """Bytes from Discord's CDN, or None if the file is over `limit`.

        Raises for anything that isn't a Discord CDN URL; describe() turns that into a note.
        """
        if not is_discord_url(url):
            raise ValueError(f"refusing to download non-Discord url {url}")
        async with self._sem, self.http.stream("GET", url, timeout=30) as resp:
            resp.raise_for_status()
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > limit:
                    return None
            return bytes(body)

    async def _image(self, m: Media, budget: Budget) -> str:
        prefix = "sticker " + m.name if m.kind == "sticker" else ""
        data = await self._download(m.url, MAX_IMAGE_BYTES)
        if data is None:
            return f"{m.label()}, too big to look at"
        key = "img:" + hashlib.sha256(data).hexdigest()
        caption = await self.store.caption_get(key)
        if caption is None:
            if budget.left <= 0:
                return f"{m.label()}, not looked at"
            budget.left -= 1
            try:
                frames = await asyncio.to_thread(image_frames, data)
            except (UnidentifiedImageError, OSError):
                return f"{m.label()}, couldn't open it"
            caption = await self.vision.describe(frames, m.hint)
            if caption is None:
                return f"{m.label()}, couldn't look at it"
            caption = ("gif: " if len(frames) > 1 else "image: ") + caption
            await self.store.caption_set(key, caption)
        if prefix:
            return f"{prefix}: {caption.split(': ', 1)[-1]}"
        return caption

    async def _video(self, m: Media, budget: Budget) -> str:
        data = await self._download(m.url, MAX_VIDEO_BYTES)
        if data is None:
            return f"{m.label()}, too big to watch"
        key = "vid:" + hashlib.sha256(data).hexdigest()
        caption = await self.store.caption_get(key)
        if caption is None:
            if budget.left <= 0:
                return f"{m.label()}, not watched"
            budget.left -= 1
            try:
                v = await asyncio.to_thread(video_frames, data)
            except (av.FFmpegError, ValueError, OSError):
                return f"{m.label()}, couldn't open it"
            if not v.frames:
                return f"{m.label()}, couldn't open it"
            text = await self.vision.describe(v.frames, m.hint, seconds=v.seconds)
            if text is None:
                return f"{m.label()}, couldn't look at it"
            if m.kind == "embed_image":  # a tenor/giphy gif, served as a silent mp4
                caption = f"gif: {text}"
            else:
                sound = ", has sound you can't hear" if v.has_sound else ""
                caption = f"video {video_length(v.seconds)}{sound}: {text}"
            await self.store.caption_set(key, caption)
        return caption

    async def _text(self, m: Media) -> str:
        data = await self._download(m.url, MAX_TEXT_BYTES)
        if data is None:
            return f"file: {m.name}, too big to read"
        text = decode_text(data)
        if text is None:
            return f"file: {m.name}"
        return f"file {m.name}:\n{cut(text, self.inline_chars)}"

    async def _pdf(self, m: Media) -> str:
        data = await self._download(m.url, MAX_PDF_BYTES)
        if data is None:
            return f"pdf: {m.name}, too big to read"
        pages, text = await asyncio.to_thread(pdf_text, data, self.inline_chars)
        if not text.strip():
            return f"pdf {m.name}, {pages} pages, no text (probably scanned)"
        return f"pdf {m.name}, {pages} pages:\n{cut(text, self.inline_chars)}"
