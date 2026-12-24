"""open_link: fetch a public web page and return its readable text.

SSRF guard: the bot runs next to nginx and SearXNG, so a link to an internal address could
make it read things it shouldn't. Every hop (including redirects) is checked: the hostname
is resolved and every address must be public. Known gap: DNS could change between our check
and httpx's own lookup (DNS rebinding); acceptable for a chat bot.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura

from .registry import ToolContext, tool

MAX_BYTES = 2_000_000
MAX_CHARS = 8000
MAX_REDIRECTS = 5
TEXT_TYPES = ("text/plain", "application/json", "text/markdown", "text/csv")


async def resolve(host: str) -> list[str]:
    """All IP addresses for a hostname. Patched in tests."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


async def check_url(url: str) -> str | None:
    """None if the URL is safe to fetch, otherwise the reason it isn't."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return "only http and https links can be opened"
    if not parts.hostname:
        return "the link has no host"
    try:
        ips = await resolve(parts.hostname)
    except (OSError, UnicodeError):
        return f"could not resolve {parts.hostname}"
    if not ips or not all(is_public(ip) for ip in ips):
        return "that address is private or local and can't be opened"
    return None


def extract_text(html: str, url: str) -> str:
    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True)
    if not text:
        text = trafilatura.html2txt(html) or ""
    return text


async def _fetch(http: httpx.AsyncClient, url: str) -> tuple[str, str, bytes, bool]:
    """(final url, content type, body, truncated). Follows redirects with a check per hop."""
    for _ in range(MAX_REDIRECTS + 1):
        problem = await check_url(url)
        if problem:
            raise ValueError(problem)
        async with http.stream("GET", url, follow_redirects=False, timeout=20) as resp:
            if resp.is_redirect and "location" in resp.headers:
                url = urljoin(url, resp.headers["location"])
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            body = bytearray()
            truncated = False
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    truncated = True
                    break
            return url, ctype, bytes(body[:MAX_BYTES]), truncated
    raise ValueError("too many redirects")


@tool
async def open_link(ctx: ToolContext, url: str) -> str:
    """Open a web link and read its main text (articles, posts, docs).

    Args:
        url: the full http(s) link
    """
    url = url.strip().strip("<>")
    try:
        final, ctype, body, truncated = await _fetch(ctx.http, url)
    except ValueError as e:
        return f"error: {e}"
    except httpx.HTTPStatusError as e:
        return f"error: the page returned HTTP {e.response.status_code}"
    except httpx.HTTPError as e:
        return f"error: could not load the page ({type(e).__name__})"

    if ctype in ("text/html", "application/xhtml+xml", ""):
        html = body.decode("utf-8", errors="replace")
        text = await asyncio.to_thread(extract_text, html, final)
    elif ctype.startswith("text/") or ctype in TEXT_TYPES:
        text = body.decode("utf-8", errors="replace")
    else:
        return f"error: can't read {ctype or 'this kind of'} content from a link yet"

    text = text.strip()
    if not text:
        return "the page has no readable text"
    cut = truncated or len(text) > MAX_CHARS
    text = text[:MAX_CHARS]
    head = f"{final}\n\n" if final != url else ""
    return head + text + ("\n\n(cut off, the page is longer)" if cut else "")
