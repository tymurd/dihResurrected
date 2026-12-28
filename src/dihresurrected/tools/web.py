"""open_link: fetch a public web page and return its readable text.

SSRF guard: the bot runs next to nginx and SearXNG, so a link to an internal address could
make it read things it shouldn't. Every hop (including redirects) is checked: the hostname
is resolved, every address must be public, and the request then goes to that checked
address (the Host header and TLS SNI keep the real name, so certificates are still verified).
Resolving only once closes DNS rebinding, where a second lookup would answer differently.
The whole fetch has a time limit, since a server can drip one byte at a time.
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
FETCH_TIMEOUT = 30  # seconds for the whole fetch, all redirects included
MAX_ADDRESSES = 4  # resolved addresses tried per hop before giving up
NAT64 = ipaddress.ip_network("64:ff9b::/96")  # the IPv4 address is in the low 32 bits
BLOCKED_V6 = (
    ipaddress.ip_network("fec0::/10"),  # site-local
    ipaddress.ip_network("64:ff9b:1::/48"),  # local-use NAT64: IPv4 bits sit elsewhere
)
TEXT_TYPES = ("text/plain", "application/json", "text/markdown", "text/csv")


async def resolve(host: str) -> list[str]:
    """All IP addresses for a hostname. Patched in tests."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(addr, ipaddress.IPv6Address):
        if any(addr in net for net in BLOCKED_V6):
            return False
        # IPv6 forms that carry an IPv4 address inside: judge the IPv4 address.
        if addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        elif addr.sixtofour:
            addr = addr.sixtofour
        elif addr in NAT64 or int(addr) >> 32 == 0:  # NAT64, or IPv4-compatible ::a.b.c.d
            addr = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return addr.is_global and not addr.is_multicast


async def check_url(url: str) -> list[str]:
    """The checked IPs to connect to, in DNS order. Raises ValueError if the URL is refused."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("only http and https links can be opened")
    if not parts.hostname:
        raise ValueError("the link has no host")
    try:
        ips = await resolve(parts.hostname)
    except (OSError, UnicodeError):
        raise ValueError(f"could not resolve {parts.hostname}") from None
    if not ips or not all(is_public(ip) for ip in ips):
        raise ValueError("that address is private or local and can't be opened")
    return [ip.split("%")[0] for ip in ips]


def pinned_request(url: str, ip: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """(url with the host replaced by `ip`, headers, extensions) for one request.

    The Host header and SNI use the ASCII (IDNA) form of the name, as httpx would.
    `Connection: close` stops httpx reusing the connection: its pool matches connections
    by address, and two sites behind one CDN address must not share a TLS session.
    """
    parts = urlsplit(url)
    name = httpx.URL(url).raw_host.decode("ascii")  # bücher.de -> xn--bcher-kva.de
    host = f"[{ip}]" if ":" in ip else ip
    port = f":{parts.port}" if parts.port else ""
    host_header = (f"[{name}]" if ":" in name else name) + port
    extensions = {"sni_hostname": name} if parts.scheme == "https" else {}
    headers = {"Host": host_header, "Connection": "close"}
    return parts._replace(netloc=host + port).geturl(), headers, extensions


def extract_text(html: str, url: str) -> str:
    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True)
    if not text:
        text = trafilatura.html2txt(html) or ""
    return text


async def _fetch(http: httpx.AsyncClient, url: str) -> tuple[str, str, bytes, bool]:
    """(final url, content type, body, truncated). Follows redirects with a check per hop."""
    for _ in range(MAX_REDIRECTS + 1):
        ips = (await check_url(url))[:MAX_ADDRESSES]
        for n, ip in enumerate(ips):
            target, headers, extensions = pinned_request(url, ip)
            try:
                result = await _get(http, target, headers, extensions)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if n == len(ips) - 1:  # every address refused: report the last error
                    raise
        if isinstance(result, str):  # a redirect: check the next hop from scratch
            url = urljoin(url, result)
            continue
        ctype, body, truncated = result
        return url, ctype, body, truncated
    raise ValueError("too many redirects")


async def _get(
    http: httpx.AsyncClient, target: str, headers: dict, extensions: dict
) -> str | tuple[str, bytes, bool]:
    """One GET: the redirect location, or (content type, body, truncated)."""
    async with http.stream(
        "GET",
        target,
        headers=headers,
        extensions=extensions,
        follow_redirects=False,
        timeout=20,
    ) as resp:
        if resp.is_redirect and "location" in resp.headers:
            return resp.headers["location"]
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        body = bytearray()
        truncated = False
        async for chunk in resp.aiter_bytes():
            body += chunk
            if len(body) > MAX_BYTES:
                truncated = True
                break
        return ctype, bytes(body[:MAX_BYTES]), truncated


@tool
async def open_link(ctx: ToolContext, url: str) -> str:
    """Open a web link and read its main text (articles, posts, docs).

    Args:
        url: the full http(s) link
    """
    url = url.strip().strip("<>")
    try:
        async with asyncio.timeout(FETCH_TIMEOUT):
            final, ctype, body, truncated = await _fetch(ctx.http, url)
    except TimeoutError:
        return f"error: the page took over {FETCH_TIMEOUT}s to load, gave up"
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
