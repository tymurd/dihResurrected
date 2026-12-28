from datetime import UTC, datetime, timedelta

import pytest

from dihresurrected.config import Settings
from dihresurrected.discord_io.history import MsgView
from dihresurrected.llm.client import ChatResult, ToolCall
from dihresurrected.storage.db import Store

T0 = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def make_view(i: int, author: str = "alice", content: str = "", **kw) -> MsgView:
    return MsgView(
        id=1000 + i,
        author=author,
        is_self=kw.pop("is_self", False),
        created_at=T0 + timedelta(minutes=i),
        content=content or f"message {i}",
        **kw,
    )


class FakeLLM:
    """Returns scripted ChatResults in order and records every call."""

    def __init__(self, *results: ChatResult):
        self.results = list(results)
        self.calls: list[dict] = []

    async def chat(self, messages, tools=None, tool_choice=None, reasoning=None):
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": tools,
                "tool_choice": tool_choice,
                "reasoning": reasoning,
            }
        )
        return self.results.pop(0)


def text(content: str) -> ChatResult:
    return ChatResult(content=content)


def calls(*specs: tuple[str, str]) -> ChatResult:
    return ChatResult(
        content=None,
        tool_calls=[ToolCall(id=f"c{i}", name=n, arguments=a) for i, (n, a) in enumerate(specs)],
    )


@pytest.fixture
def settings(tmp_path):
    from pathlib import Path

    s = Settings(
        discord_token="x",
        channel_id=1,
        openrouter_api_key="x",
        data_dir=tmp_path / "data",
        prompts_dir=Path(__file__).resolve().parents[1] / "prompts",
        debounce_seconds=0.01,
        tz="UTC",
    )
    from dihresurrected.bootstrap import ensure_data_dir

    ensure_data_dir(s)
    return s


@pytest.fixture
async def store(settings):
    st = await Store.open(settings.db_path)
    yield st
    await st.close()


@pytest.fixture
def ctx(settings, store):
    from dihresurrected.tools.registry import ToolContext

    return ToolContext(settings=settings, store=store)
