from dihresurrected.tools.persona import persona_edit, persona_rewrite, persona_view
from dihresurrected.tools.website import site_edit, site_read, site_write


async def test_persona_edit_snapshots(ctx, settings):
    before = await persona_view(ctx)
    assert "error" in await persona_edit(ctx, "not in there", "x", "because")
    assert "error" in await persona_edit(ctx, "# Persona", "# Me", "  ")
    assert "updated" in await persona_edit(ctx, "# Persona", "# Me", "felt like it")
    assert (await persona_view(ctx)).startswith("# Me")

    hist = settings.data_dir / "persona_history"
    snaps = list(hist.glob("*-persona.md"))
    assert len(snaps) == 1 and snaps[0].read_text() == before
    assert "felt like it" in (hist / "log.md").read_text()


async def test_persona_rewrite_limits(ctx):
    assert "error" in await persona_rewrite(ctx, "x" * 7000, "too long")
    assert "error" in await persona_rewrite(ctx, "  ", "empty")
    assert "rewritten" in await persona_rewrite(ctx, "# New me\nchill", "growth")
    assert await persona_view(ctx) == "# New me\nchill\n"


async def test_site_tools_take_no_file_argument(ctx):
    from dihresurrected.tools import registry

    for name in ("site_read", "site_write", "site_edit"):
        props = registry._tools[name].schema["function"]["parameters"]["properties"]
        assert "file" not in props and "path" not in props
    assert "site_read" in registry.names() and "style" not in " ".join(registry.names())


async def test_site_edit_and_write_snapshot(ctx, settings):
    assert "<p>nothing written here yet.</p>" in await site_read(ctx)
    assert "edited" in await site_edit(ctx, "nothing written here yet.", "hi")
    assert "<p>hi</p>" in await site_read(ctx)
    assert "not found" in await site_edit(ctx, "nothing written here yet.", "x")
    page = "<html><style>b{}</style><script>1</script></html>"
    assert "wrote" in await site_write(ctx, page)
    assert (settings.site_dir / "index.html").read_text() == page
    hist = settings.data_dir / "site_history"
    assert len(list(hist.glob("*-index.html"))) == 2
    assert "error" in await site_write(ctx, "a" * 150_001)
    assert "error" in await site_write(ctx, "   ")
