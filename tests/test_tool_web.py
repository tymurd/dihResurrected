import httpx
import pytest

from dihresurrected.tools import web
from dihresurrected.tools.search import web_search
from dihresurrected.tools.web import is_public, open_link

PUBLIC = "93.184.216.34"


@pytest.fixture
def dns(monkeypatch):
    table = {
        "example.com": [PUBLIC],
        "evil.test": ["127.0.0.1"],
        "mixed.test": [PUBLIC, "10.0.0.5"],
    }

    async def fake_resolve(host):
        if host in table:
            return table[host]
        try:
            import ipaddress

            ipaddress.ip_address(host)
            return [host]
        except ValueError:
            raise OSError("nxdomain") from None

    monkeypatch.setattr(web, "resolve", fake_resolve)
    return table


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "ip,ok",
    [
        (PUBLIC, True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("192.168.0.1", False),
        ("169.254.169.254", False),
        ("::1", False),
        ("::ffff:127.0.0.1", False),
        ("fd00::1", False),
        ("0.0.0.0", False),
    ],
)
def test_is_public(ip, ok):
    assert is_public(ip) is ok


async def test_blocks_private_and_bad_schemes(ctx, dns):
    ctx.http = client(lambda r: pytest.fail("must not fetch"))
    for url in (
        "http://evil.test/",
        "http://127.0.0.1:8080/",
        "http://[::1]/",
        "http://mixed.test/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "http://nope.test/",
    ):
        assert (await open_link(ctx, url)).startswith("error"), url


async def test_redirect_to_private_is_blocked(ctx, dns):
    def handler(req):
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})

    ctx.http = client(handler)
    assert "private" in await open_link(ctx, "http://example.com/")


async def test_reads_html_article(ctx, dns):
    html = (
        "<html><head><title>T</title></head><body><nav>menu</nav><article>"
        + "<p>The pineapple war of 2026 was long and pointless. </p>" * 20
        + "</article></body></html>"
    )

    def handler(req):
        if req.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return httpx.Response(200, text=html, headers={"content-type": "text/html; charset=utf-8"})

    ctx.http = client(handler)
    out = await open_link(ctx, "http://example.com/old")
    assert out.startswith("http://example.com/new\n")
    assert "pineapple war" in out


async def test_plain_text_cut_and_binary_refused(ctx, dns):
    def handler(req):
        if req.url.path == "/big.txt":
            return httpx.Response(200, text="x" * 9000, headers={"content-type": "text/plain"})
        return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})

    ctx.http = client(handler)
    out = await open_link(ctx, "http://example.com/big.txt")
    assert out.endswith("(cut off, the page is longer)") and out.count("x") == 8000
    assert "can't read image/png" in await open_link(ctx, "http://example.com/a.png")


async def test_http_error_is_string(ctx, dns):
    ctx.http = client(lambda r: httpx.Response(404))
    assert "HTTP 404" in await open_link(ctx, "http://example.com/")


async def test_web_search(ctx):
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        results = [
            {"title": f"r{i}", "url": f"https://x/{i}", "content": "snip  pet"} for i in range(10)
        ]
        return httpx.Response(200, json={"results": results})

    ctx.http = client(handler)
    out = await web_search(ctx, "cats", count=2)
    assert "format=json" in seen["url"] and "q=cats" in seen["url"]
    assert out == "1. r0\n   https://x/0\n   snip pet\n2. r1\n   https://x/1\n   snip pet"


async def test_web_search_errors(ctx):
    ctx.http = client(lambda r: httpx.Response(500))
    assert "HTTP 500" in await web_search(ctx, "x")

    def down(req):
        raise httpx.ConnectError("refused")

    ctx.http = client(down)
    assert "unreachable" in await web_search(ctx, "x")
    ctx.http = client(lambda r: httpx.Response(200, json={"results": []}))
    assert "no results" in await web_search(ctx, "x")
