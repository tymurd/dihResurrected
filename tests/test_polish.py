"""Phase 6: data survives restarts, cache diagnostics, usage stats."""

import sqlite3

from conftest import FakeLLM, calls, text

from dihresurrected.bootstrap import ensure_data_dir
from dihresurrected.llm.agent import Agent
from dihresurrected.llm.client import ChatResult, Usage
from dihresurrected.llm.prompt import PromptParts, prompt_changes
from dihresurrected.stats import report
from dihresurrected.tools.registry import ToolRegistry

# --- restarts never touch the bot's own files ---------------------------------------


def test_restart_keeps_the_site_persona_and_memory(settings):
    page = settings.site_dir / "index.html"
    assert "hi, i'm" in page.read_text()  # the starter page on a fresh data dir
    assert "## Voice" in settings.persona_path.read_text()

    page.write_text("<h1>my own site</h1>")
    settings.persona_path.write_text("# Persona\nI changed myself.")
    (settings.memory_dir / "bob.md").write_text("---\ndescription: bob\n---\nbob likes pizza")

    ensure_data_dir(settings)  # what every startup runs
    ensure_data_dir(settings)

    assert page.read_text() == "<h1>my own site</h1>"
    assert settings.persona_path.read_text() == "# Persona\nI changed myself."
    assert (settings.memory_dir / "bob.md").read_text().endswith("bob likes pizza")
    assert list((settings.data_dir / "site_history").iterdir()) == []  # nothing was rewritten


# --- which part of the prompt changed -----------------------------------------------


def parts(**kw):
    base = {"system": "rules", "persona": "me", "memory_index": "- bob", "transcript": "a\nb\nc"}
    return PromptParts(**{**base, "tail": "", **kw})


def test_prompt_changes():
    old = parts()
    assert prompt_changes(None, old).startswith("first turn")
    assert prompt_changes(old, parts(transcript="a\nb\nc\nd")).startswith("stable")
    assert prompt_changes(old, parts(tail="different tail")).startswith("stable")
    # reactions may change the last lines without counting as a break
    assert prompt_changes(old, parts(transcript="a\nb\nc 👍\nd"), live_lines=1).startswith("stable")
    assert prompt_changes(old, parts(transcript="a\nb\nc 👍\nd")).startswith("transcript trimmed")
    assert prompt_changes(old, parts(transcript="b\nc\nd")).startswith("transcript trimmed")
    assert prompt_changes(old, parts(persona="new me")).startswith("persona changed")
    assert prompt_changes(old, parts(memory_index="- bob\n- amy")).startswith(
        "memory_index changed"
    )


# --- usage ---------------------------------------------------------------------------


def test_usage_summary():
    u = Usage()
    assert u.summary() == "no llm calls"
    u.add(Usage(1, 1000, 800, 50, 0.0001))
    u.add(Usage(1, 1200, 1100, 20, 0.00005))
    u.add(None)
    assert u.summary() == ("calls=2 prompt=2200 cached=1900 (86%) completion=70 cost=$0.00015")


async def test_agent_adds_up_usage_over_tool_steps(ctx):
    reg = ToolRegistry()

    @reg.tool
    async def ping(ctx) -> str:
        """Ping."""
        return "pong"

    step1 = calls(("ping", "{}"))
    step1.usage = Usage(1, 1000, 0, 10, 0.001)
    step2 = ChatResult(content="done", usage=Usage(1, 1100, 1000, 5, 0.0002))
    res = await Agent(FakeLLM(step1, step2), reg).run([{"role": "user", "content": "hi"}], ctx)
    assert res.text == "done"
    assert (res.usage.calls, res.usage.prompt, res.usage.cached) == (2, 2100, 1000)


async def test_fake_results_without_usage_still_work(ctx):
    res = await Agent(FakeLLM(text("hi")), ToolRegistry()).run([], ctx)
    assert res.usage.calls == 0


def test_stats_report(tmp_path):
    db = tmp_path / "state.db"
    assert "no database" in report(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE usage (ts TEXT DEFAULT CURRENT_TIMESTAMP, model TEXT, "
            "prompt_tokens INT, cached_tokens INT, completion_tokens INT, cost REAL)"
        )
        assert "no LLM calls" in report(db)
        conn.execute(
            "INSERT INTO usage (model, prompt_tokens, cached_tokens, completion_tokens, cost) "
            "VALUES ('m', 1000, 750, 10, 0.5), ('m', 1000, 250, 10, 0.25), "
            "('v', NULL, NULL, NULL, NULL)"
        )
        conn.execute(
            "INSERT INTO usage (ts, model, prompt_tokens, cached_tokens, completion_tokens, cost)"
            " VALUES ('2020-01-01 00:00:00', 'm', 5, 5, 5, 99)"  # too old: not counted
        )
    out = report(db)
    total = out.splitlines()[-1]
    assert "50%" in total and "$  0.7500" in total and " 3 " in total
