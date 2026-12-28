import io
import warnings
from types import SimpleNamespace as NS

import av
import httpx
import pytest
from conftest import FakeLLM, text
from PIL import Image

from dihresurrected.discord_io.history import Media, gif_hint, media_from_message, media_kind
from dihresurrected.discord_io.media import (
    MediaReader,
    image_frames,
    is_discord_url,
    pdf_text,
    video_frames,
    video_length,
)
from dihresurrected.llm.vision import Vision

CDN = "https://cdn.discordapp.com/attachments/1/2/"


# --- helpers that build test files -------------------------------------------


def png(color=(255, 0, 0, 255), size=(2000, 1000)) -> bytes:
    out = io.BytesIO()
    Image.new("RGBA", size, color).save(out, "PNG")
    return out.getvalue()


def gif(frames=10) -> bytes:
    imgs = [Image.new("RGB", (64, 64), (i * 20, 0, 0)) for i in range(frames)]
    out = io.BytesIO()
    imgs[0].save(out, "GIF", save_all=True, append_images=imgs[1:], duration=50)
    return out.getvalue()


def mp4(seconds=5, fps=10, sound=False) -> bytes:
    """A tiny real MP4: the red channel counts up frame by frame, so a frame shows its time."""
    out = io.BytesIO()
    with warnings.catch_warnings(), av.open(out, "w", format="mp4") as c:
        warnings.simplefilter("ignore", DeprecationWarning)
        v = c.add_stream("mpeg4", rate=fps)
        v.width, v.height, v.pix_fmt = 64, 48, "yuv420p"
        a = c.add_stream("aac", rate=8000) if sound else None
        n = seconds * fps
        for i in range(n):
            img = Image.new("RGB", (64, 48), (round(250 * i / (n - 1)), 0, 0))
            c.mux(v.encode(av.VideoFrame.from_image(img)))
        c.mux(v.encode())
        if a:
            for _ in range(8 * seconds):  # silence, in 1024-sample frames
                frame = av.AudioFrame(format="fltp", layout="mono", samples=1024)
                frame.planes[0].update(bytes(4 * 1024))
                frame.sample_rate = 8000
                c.mux(a.encode(frame))
            c.mux(a.encode())
    return out.getvalue()


def pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font = 3 + 2 * len(pages)
    for i, t in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({t}) Tj ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {4 + 2 * i} 0 R >>"
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = b"%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


# --- pure functions ------------------------------------------------------------


def test_media_kind():
    assert media_kind("image/png", "a") == "image"
    assert media_kind("", "meme.JPG") == "image"
    assert media_kind("application/pdf", "x") == "pdf"
    assert media_kind("text/plain; charset=utf-8", "x") == "text"
    assert media_kind("application/octet-stream", "main.py") == "text"
    assert media_kind("video/mp4", "clip.mp4") == "video"
    assert media_kind("application/zip", "a.zip") == "file"


def test_gif_hint():
    assert gif_hint("https://tenor.com/view/cat-dance-gif-12345") == "cat dance"
    assert gif_hint("https://giphy.com/gifs/funny-dog-3o7abKhOpu0NwenH3O") == "funny dog"
    assert gif_hint("") == ""


def test_is_discord_url():
    assert is_discord_url("https://cdn.discordapp.com/a.png")
    assert is_discord_url("https://images-ext-1.discordapp.net/external/x")
    assert not is_discord_url("http://cdn.discordapp.com/a.png")
    assert not is_discord_url("https://evil.com/cdn.discordapp.com/a.png")
    assert not is_discord_url("https://discordapp.com.evil.com/a.png")
    assert not is_discord_url("https://127.0.0.1/a.png")


def test_media_from_message():
    m = NS(
        attachments=[NS(filename="cat.png", url=CDN + "cat.png", content_type="image/png", size=5)],
        stickers=[
            NS(
                name="kekw",
                url="https://media.discordapp.net/stickers/1.png",
                format=NS(name="png"),
            ),
            NS(name="dance", url="u", format=NS(name="lottie")),
        ],
        embeds=[
            NS(
                type="gifv",
                url="https://tenor.com/view/cat-dance-gif-12345",
                thumbnail=NS(proxy_url="https://images-ext-1.discordapp.net/t.png"),
                image=NS(proxy_url=None),
                video=NS(proxy_url="https://images-ext-1.discordapp.net/t.mp4"),
                title=None,
            ),
            NS(  # a gifv without a video url falls back to the still thumbnail
                type="gifv",
                url="https://giphy.com/gifs/funny-dog-3o7abKhOpu0NwenH3O",
                thumbnail=NS(proxy_url="https://images-ext-1.discordapp.net/d.png"),
                image=NS(proxy_url=None),
                video=NS(proxy_url=None),
                title=None,
            ),
            NS(type="article", url="https://x", title="  Big   News ", thumbnail=None, image=None),
            NS(type="rich", url=None, title=None, thumbnail=None, image=None),
        ],
    )
    items = media_from_message(m)
    assert [i.label() for i in items] == [
        "image: cat.png",
        "sticker: kekw",
        "sticker: dance",
        "gif: cat dance",
        "gif: funny dog",
        "link: Big News",
    ]
    assert items[2].url == ""  # lottie stickers can't be rendered, so nothing to download
    assert items[3].hint == "cat dance"
    assert items[3].url.endswith("t.mp4") and items[3].content_type == "video/mp4"
    assert items[4].url.endswith("d.png") and items[4].content_type == ""


def test_image_frames_still_and_animated():
    (still,) = image_frames(png())
    im = Image.open(io.BytesIO(still))
    assert im.format == "JPEG" and max(im.size) == 1024
    frames = image_frames(gif(10))
    assert len(frames) == 4
    assert len(image_frames(gif(2))) == 2


def test_transparent_png_becomes_white_not_black():
    (jpg,) = image_frames(png(color=(0, 0, 0, 0), size=(10, 10)))
    assert Image.open(io.BytesIO(jpg)).getpixel((5, 5))[0] > 240


def test_video_frames_are_spread_over_the_video():
    v = video_frames(mp4(seconds=5))
    assert len(v.frames) == 6 and round(v.seconds) == 5 and not v.has_sound
    reds = [Image.open(io.BytesIO(f)).convert("RGB").getpixel((32, 24))[0] for f in v.frames]
    assert reds == sorted(reds) and reds[0] < 40 and reds[-1] > 210  # start to end, in order
    assert video_frames(mp4(seconds=2, sound=True)).has_sound
    assert video_length(5.2) == "0:05" and video_length(83) == "1:23"


def test_pdf_text():
    pages, txt = pdf_text(pdf(["Hello page one", "Second page"]), limit=1000)
    assert pages == 2 and "Hello page one" in txt and "Second page" in txt
    pages, txt = pdf_text(pdf(["A" * 50, "never read"]), limit=10)
    assert "never read" not in txt


# --- the reader -----------------------------------------------------------------


@pytest.fixture
def cdn():
    files: dict[str, bytes] = {}
    hits: list[str] = []

    def handler(req):
        hits.append(str(req.url))
        name = str(req.url).rsplit("/", 1)[-1]
        if name not in files:
            return httpx.Response(404)
        return httpx.Response(200, content=files[name])

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return NS(files=files, hits=hits, http=http)


def reader(store, cdn, settings, *captions):
    llm = FakeLLM(*[text(c) for c in captions])
    return MediaReader(store, cdn.http, Vision(llm), settings), llm


def att(name, ct=""):
    return Media("attachment", name, CDN + name, ct)


async def test_image_caption_is_cached(store, cdn, settings):
    cdn.files["cat.png"] = cdn.files["same.png"] = png()
    r, llm = reader(store, cdn, settings, "  a red\nsquare ")
    budget = NS(left=8)
    assert await r.describe(att("cat.png", "image/png"), budget) == "image: a red square"
    assert await r.describe(att("same.png", "image/png"), budget) == "image: a red square"
    assert len(llm.calls) == 1 and budget.left == 7  # same bytes: one vision call
    content = llm.calls[0]["messages"][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


async def test_gif_sends_frames_and_hint(store, cdn, settings):
    cdn.files["t.gif"] = gif(12)
    r, llm = reader(store, cdn, settings, "a cat dances")
    m = Media("embed_image", "gif", CDN + "t.gif", hint="cat dance")
    assert await r.describe(m, NS(left=8)) == "gif: a cat dances"
    content = llm.calls[0]["messages"][0]["content"]
    assert (
        len(content) == 5 and "frames" in content[0]["text"] and "cat dance" in content[0]["text"]
    )


async def test_video_caption(store, cdn, settings):
    cdn.files["clip.mp4"] = mp4(seconds=5, sound=True)
    cdn.files["t.mp4"] = mp4(seconds=2)
    cdn.files["broken.mp4"] = b"not a video"
    r, llm = reader(store, cdn, settings, "a man slips on ice", "a cat dances")
    b = NS(left=8)
    assert await r.describe(att("clip.mp4", "video/mp4"), b) == (
        "video 0:05, has sound you can't hear: a man slips on ice"
    )
    prompt = llm.calls[0]["messages"][0]["content"]
    assert len(prompt) == 7 and "5-second video" in prompt[0]["text"]
    # tenor/giphy gifs arrive as silent mp4s and are still called gifs
    m = Media("embed_image", "gif", CDN + "t.mp4", "video/mp4", hint="cat dance")
    assert await r.describe(m, b) == "gif: a cat dances"
    assert "cat dance" in llm.calls[1]["messages"][0]["content"][0]["text"]
    assert await r.describe(att("clip.mp4", "video/mp4"), b) == (
        "video 0:05, has sound you can't hear: a man slips on ice"
    )
    assert len(llm.calls) == 2  # cached
    assert "couldn't open it" in await r.describe(att("broken.mp4", "video/mp4"), b)
    cdn.files["new.mp4"] = mp4(seconds=3)
    assert (
        await r.describe(att("new.mp4", "video/mp4"), NS(left=0)) == "video: new.mp4, not watched"
    )


async def test_sticker_label(store, cdn, settings):
    cdn.files["1.png"] = png()
    r, _ = reader(store, cdn, settings, "a laughing face")
    m = Media("sticker", "kekw", CDN + "1.png", "image/png")
    assert await r.describe(m, NS(left=8)) == "sticker kekw: a laughing face"


async def test_budget_and_failures(store, cdn, settings):
    cdn.files["a.png"] = png((1, 2, 3, 255))
    cdn.files["junk.png"] = b"not an image"
    r, llm = reader(store, cdn, settings, "", "a dark square")  # first answer empty = failed
    assert "not looked at" in await r.describe(att("a.png", "image/png"), NS(left=0))
    assert "couldn't open it" in await r.describe(att("junk.png", "image/png"), NS(left=8))
    assert "couldn't look at it" in await r.describe(att("a.png", "image/png"), NS(left=8))
    # The failure was not cached: the next turn asks again and gets a caption.
    assert await r.describe(att("a.png", "image/png"), NS(left=8)) == "image: a dark square"
    assert "couldn't open it" in await r.describe(att("missing.png", "image/png"), NS(left=8))
    assert len(llm.calls) == 2


async def test_refuses_non_discord_urls(store, cdn, settings):
    r, llm = reader(store, cdn, settings)
    m = Media("embed_image", "image", "https://evil.example/x.png")
    assert await r.describe(m, NS(left=8)) == "image: link, couldn't open it"
    assert cdn.hits == [] and llm.calls == []


async def test_text_and_pdf_files(store, cdn, settings):
    settings.file_inline_chars = 40
    cdn.files["notes.txt"] = b"line one\nline two"
    cdn.files["big.py"] = b"x = 1\n" * 100
    cdn.files["bin.txt"] = b"\x00\x01\x02"
    cdn.files["doc.pdf"] = pdf(["Hello from a PDF"])
    cdn.files["scan.pdf"] = pdf([""])
    r, llm = reader(store, cdn, settings)
    b = NS(left=8)
    assert (
        await r.describe(att("notes.txt", "text/plain"), b) == "file notes.txt:\nline one\nline two"
    )
    big = await r.describe(att("big.py"), b)
    assert big.endswith("[cut off, 599 characters in total]")
    assert await r.describe(att("bin.txt", "text/plain"), b) == "file: bin.txt"
    assert await r.describe(att("doc.pdf", "application/pdf"), b) == (
        "pdf doc.pdf, 1 pages:\nHello from a PDF"
    )
    assert "no text" in await r.describe(att("scan.pdf", "application/pdf"), b)
    assert await r.describe(att("song.mp3", "audio/mpeg"), b) == "audio: song.mp3"
    assert llm.calls == []
