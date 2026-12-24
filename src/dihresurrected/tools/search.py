"""Web search through the local SearXNG instance (JSON API)."""

from __future__ import annotations

import httpx

from .registry import ToolContext, tool

MAX_RESULTS = 8
SNIPPET_CHARS = 300


@tool
async def web_search(ctx: ToolContext, query: str, count: int = 5) -> str:
    """Search the web. Use it when you need current facts, not for things you already know.

    Args:
        query: what to search for
        count: how many results, 1 to 8
    """
    if not query.strip():
        return "error: empty query"
    count = max(1, min(count, MAX_RESULTS))
    url = ctx.settings.searxng_url.rstrip("/") + "/search"
    try:
        resp = await ctx.http.get(url, params={"q": query, "format": "json"}, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as e:
        return f"error: search failed with HTTP {e.response.status_code}"
    except httpx.HTTPError as e:
        return f"error: search is unreachable right now ({type(e).__name__})"
    except ValueError:
        return "error: search returned something that isn't JSON"

    results = data.get("results") or []
    if not results:
        return f"no results for {query!r}"
    out = []
    for i, r in enumerate(results[:count], 1):
        snippet = " ".join((r.get("content") or "").split())[:SNIPPET_CHARS]
        out.append(f"{i}. {r.get('title', '(no title)')}\n   {r.get('url', '')}\n   {snippet}")
    return "\n".join(out)
