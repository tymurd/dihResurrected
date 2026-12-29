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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

import av
import httpx
from PIL import Image, ImageOps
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
CONCURRENCY = 4  # files handled (and held in memory) at once
DECODE_CONCURRENCY = 2  # Pillow/PyAV/pypdf jobs at once (each can use a few hundred MB)
DECODE_TIMEOUT = 60  # seconds for one decode job
MAX_PIXELS = 40_000_000  # bigger images/videos are refused before decoding
MAX_ANIMATION_FRAMES = 1000  # frames of a GIF considered for sampling
MAX_DECODE_PER_FRAME = 300  # video frames decoded forward from a keyframe per sample
MAX_PDF_PAGES = 50

Image.MAX_IMAGE_PIXELS = MAX_PIXELS  # Pillow's own bomb check, as a second line of defense


def is_discord_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in DISCORD_HOSTS
    )


# --- pure helpers (sync; run in a thread) --------------------------------------


def check_pixels(width: int, height: int) -> None:
    """Refuse huge images before decoding: a 160 KB PNG can unpack to gigabytes."""
    if width * height > MAX_PIXELS:
        raise ValueError(f"too large to decode ({width}x{height})")


def _jpeg(frame: Image.Image, side: int) -> bytes:
    frame = frame.convert("RGBA")
    frame.thumbnail((side, side))  # shrink first, then make the copies below
    background = Image.new("RGB", frame.size, (255, 255, 255))
    background.paste(frame, mask=frame.getchannel("A"))  # transparent -> white, not black
    out = io.BytesIO()
    background.save(out, "JPEG", quality=85)
    return out.getvalue()


def image_frames(data: bytes) -> list[bytes]:
    """One JPEG for a still image, GIF_FRAMES evenly spaced JPEGs for an animation."""
    with Image.open(io.BytesIO(data)) as im:
        check_pixels(*im.size)
        n = min(getattr(im, "n_frames", 1), MAX_ANIMATION_FRAMES)
        if n <= 1:
            im.draft("RGB", (IMAGE_SIDE, IMAGE_SIDE))  # JPEGs decode straight at a smaller size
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


def _frame_jpeg(frame: Any) -> bytes:
    """A decoded video frame -> small JPEG. ffmpeg scales it down before Python sees it."""
    w, h = frame.width, frame.height
    scale = min(1.0, FRAME_SIDE / max(w, h, 1))
    small = frame.reformat(width=max(2, round(w * scale)), height=max(2, round(h * scale)))
    return _jpeg(small.to_image(), FRAME_SIDE)


def video_frames(data: bytes, count: int = VIDEO_FRAMES) -> VideoFrames:
    """`count` JPEGs spread evenly over a video, taken from the middle of each slice.

    PyAV seeks to the keyframe before each target time and decodes forward to it, at most
    MAX_DECODE_PER_FRAME frames (a video with few keyframes would otherwise decode the whole
    stream for every target). Raises av.FFmpegError or ValueError if it can't be read.
    """
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.video:
            raise ValueError("no video stream")
        stream = container.streams.video[0]
        check_pixels(stream.codec_context.width or 0, stream.codec_context.height or 0)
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
                frames.append(_frame_jpeg(frame))
                break
            return VideoFrames(frames, seconds, has_sound)
        for i in range(count):
            target = seconds * (i + 0.5) / count
            container.seek(int(target / stream.time_base), stream=stream)
            for n, frame in enumerate(container.decode(stream)):
                late_enough = frame.time is None or frame.time >= target - 0.05
                if late_enough or n >= MAX_DECODE_PER_FRAME:
                    frames.append(_frame_jpeg(frame))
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
    """(page count, text of the first pages up to about `limit` chars, MAX_PDF_PAGES at most)."""
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")
    parts: list[str] = []
    total = 0
    for n, page in enumerate(reader.pages):
        if n >= MAX_PDF_PAGES:
            break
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


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the reader ----------------------------------------------------------------


class Failed(Exception):
    """Media couldn't be described; the message is the note shown after its label."""


@dataclass
class Budget:
    """Per turn: how many vision calls may still be made, and descriptions in progress
    (so the same new image posted twice in one turn is described once)."""

    left: int
    inflight: dict[str, asyncio.Future] = field(default_factory=dict)


class MediaReader:
    def __init__(self, store: Any, http: httpx.AsyncClient, vision: Vision, settings: Any):
        self.store = store
        self.http = http
        self.vision = vision
        self.inline_chars = settings.file_inline_chars
        self.max_per_turn = settings.max_media_per_turn
        self._sem = asyncio.Semaphore(CONCURRENCY)
        self._decode_sem = asyncio.Semaphore(DECODE_CONCURRENCY)
        self._overdue = 0  # decode slots held by jobs that timed out and are still running
        self._pool = ThreadPoolExecutor(DECODE_CONCURRENCY, thread_name_prefix="media")

    async def describe_views(self, views: list[MsgView]) -> list[MsgView]:
        """Replace media placeholders with real text for every view that has media."""
        budget = Budget(self.max_per_turn)

        async def one(v: MsgView) -> MsgView:
            if not v.media:
                return v
            labels = await asyncio.gather(*(self.describe(m, budget) for m in v.media))
            return replace(v, attachments=tuple(labels))

        # Newest first: if the budget runs out, it's the old media that go without.
        return (await asyncio.gather(*(one(v) for v in reversed(views))))[::-1]

    async def describe(self, m: Media, budget: Budget) -> str:
        if m.kind == "link" or not m.url:
            return m.label()
        async with self._sem:
            return await self._describe(m, budget)

    async def _describe(self, m: Media, budget: Budget) -> str:
        try:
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
        except Failed as e:
            return f"{m.label()}, {e}"
        except Exception:
            log.exception("could not read %s", m.name)
            return f"{m.label()}, couldn't open it"

    async def _download(self, url: str, limit: int) -> bytes | None:
        """Bytes from Discord's CDN, or None if the file is over `limit`.

        Raises for anything that isn't a Discord CDN URL; describe() turns that into a note.
        """
        if not is_discord_url(url):
            raise ValueError(f"refusing to download non-Discord url {url}")
        async with self.http.stream("GET", url, timeout=30) as resp:
            resp.raise_for_status()
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > limit:
                    return None
            return bytes(body)

    async def _decode(self, fn: Any, *args: Any) -> Any:
        """Run Pillow/PyAV/pypdf work in its own small thread pool, with a time limit.

        A thread can't be stopped, so a decode that times out keeps running in the
        background. Its slot is only given back when it really finishes, so at most
        DECODE_CONCURRENCY decodes ever run (and hold memory) at once, and the default
        thread pool that the rest of the bot uses is never clogged by them. When such jobs
        hold every slot, new ones fail at once instead of using up the turn's time.
        """
        if self._overdue >= DECODE_CONCURRENCY:
            raise Failed("took too long to open")
        try:
            async with asyncio.timeout(DECODE_TIMEOUT):
                await self._decode_sem.acquire()
        except TimeoutError:
            raise Failed("took too long to open") from None
        try:
            job = asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)
        except BaseException:
            self._decode_sem.release()
            raise

        def finished(f: asyncio.Future) -> None:
            self._decode_sem.release()
            if not f.cancelled():
                f.exception()  # retrieved, so an abandoned job doesn't warn

        job.add_done_callback(finished)
        try:
            return await asyncio.wait_for(asyncio.shield(job), DECODE_TIMEOUT)
        except TimeoutError:
            self._overdue += 1

            def ended(_: asyncio.Future) -> None:
                self._overdue -= 1

            job.add_done_callback(ended)
            raise Failed("took too long to open") from None
        except Exception as e:  # noqa: BLE001 - decoders raise all sorts; all mean "can't open"
            log.info("could not decode media: %s: %s", type(e).__name__, e)
            raise Failed("couldn't open it") from None

    async def _describe_once(self, key: str, budget: Budget, work: Any) -> str:
        """A cached description, or work() to make one: once per key per turn, then cached.

        work() raises Failed when there is nothing to cache; anyone waiting on the same key
        gets the same Failed.
        """
        caption = await self.store.caption_get(key)
        if caption is not None:
            return caption
        if key in budget.inflight:  # stays there for the whole turn, resolved or not
            return await asyncio.shield(budget.inflight[key])
        future = asyncio.get_running_loop().create_future()
        budget.inflight[key] = future
        try:
            caption = await work()
        except BaseException as e:
            future.set_exception(e)
            future.exception()  # mark it retrieved even if nobody else was waiting
            raise
        future.set_result(caption)  # waiters get it now, whatever happens to the cache write
        try:
            await self.store.caption_set(key, caption)
        except Exception:
            log.exception("could not cache the description of %s", key)
        return caption

    def _spend(self, budget: Budget, note: str) -> None:
        """Take one vision call from the budget (no await between check and take)."""
        if budget.left <= 0:
            raise Failed(note)
        budget.left -= 1

    async def _image(self, m: Media, budget: Budget) -> str:
        data = await self._download(m.url, MAX_IMAGE_BYTES)
        if data is None:
            raise Failed("too big to look at")
        key = "img:" + await asyncio.to_thread(sha256_hex, data)

        async def work() -> str:
            if budget.left <= 0:
                raise Failed("not looked at")
            frames = await self._decode(image_frames, data)
            self._spend(budget, "not looked at")
            caption = await self.vision.describe(frames, m.hint)
            if caption is None:
                raise Failed("couldn't look at it")
            return ("gif: " if len(frames) > 1 else "image: ") + caption

        caption = await self._describe_once(key, budget, work)
        if m.kind == "sticker":
            return f"sticker {m.name}: {caption.split(': ', 1)[-1]}"
        return caption

    async def _video(self, m: Media, budget: Budget) -> str:
        if budget.left <= 0:  # don't download up to 50 MB just to find out
            raise Failed("not watched")
        data = await self._download(m.url, MAX_VIDEO_BYTES)
        if data is None:
            raise Failed("too big to watch")
        key = "vid:" + await asyncio.to_thread(sha256_hex, data)

        async def work() -> str:
            if budget.left <= 0:
                raise Failed("not watched")
            v = await self._decode(video_frames, data)
            if not v.frames:
                raise Failed("couldn't open it")
            self._spend(budget, "not watched")
            text = await self.vision.describe(v.frames, m.hint, seconds=v.seconds)
            if text is None:
                raise Failed("couldn't look at it")
            if m.kind == "embed_image":  # a tenor/giphy gif, served as a silent mp4
                return f"gif: {text}"
            sound = ", has sound you can't hear" if v.has_sound else ""
            return f"video {video_length(v.seconds)}{sound}: {text}"

        return await self._describe_once(key, budget, work)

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
        pages, text = await self._decode(pdf_text, data, self.inline_chars)
        if not text.strip():
            return f"pdf {m.name}, {pages} pages, no text (probably scanned)"
        return f"pdf {m.name}, {pages} pages:\n{cut(text, self.inline_chars)}"
