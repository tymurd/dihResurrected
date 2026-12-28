"""Images -> one line of text, using a separate vision model (the chat model is text-only)."""

from __future__ import annotations

import base64
import logging

from .client import ChatModel

log = logging.getLogger(__name__)

MAX_CAPTION_CHARS = 600

IMAGE_PROMPT = (
    "Describe this image for someone in a group chat who can't see it, in 1-3 sentences. "
    "Copy any visible text exactly (meme captions, screenshots, signs). If it's a meme or a "
    "reaction image, say what the joke or the reaction is. No preamble, just the description."
)

GIF_PROMPT = (
    "These {n} images are frames from one animated GIF, in order. In 1-2 sentences, say what "
    "happens and what reaction or feeling the GIF expresses. Copy any caption text exactly. "
    "No preamble, just the description."
)

VIDEO_PROMPT = (
    "These {n} images are frames from one {seconds:.0f}-second video, in order, evenly spaced. "
    "You can't hear it. In 1-3 sentences, say what happens and, if it's a meme or a joke, what "
    "the joke is. Copy any caption or subtitle text exactly. No preamble, just the description."
)


class Vision:
    def __init__(self, llm: ChatModel):
        self.llm = llm

    async def describe(
        self, frames: list[bytes], hint: str = "", seconds: float | None = None
    ) -> str | None:
        """frames: one JPEG for a still image, several for a GIF or (with seconds) a video.

        None if the model failed.
        """
        if seconds is not None:
            prompt = VIDEO_PROMPT.format(n=len(frames), seconds=max(seconds, 1))
        elif len(frames) > 1:
            prompt = GIF_PROMPT.format(n=len(frames))
        else:
            prompt = IMAGE_PROMPT
        if hint:
            prompt += f' It was posted as "{hint}".'
        content: list[dict] = [{"type": "text", "text": prompt}]
        for f in frames:
            data = base64.b64encode(f).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}
            )
        try:
            res = await self.llm.chat([{"role": "user", "content": content}])
        except Exception:
            log.exception("vision call failed")
            return None
        text = " ".join((res.content or "").split())
        return text[:MAX_CAPTION_CHARS] or None
