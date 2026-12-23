import json

from dihresurrected.tools.registry import ToolContext, ToolRegistry


def make():
    reg = ToolRegistry()

    @reg.tool
    async def zeta(
        ctx: ToolContext, name: str, count: int = 1, tags: list[str] | None = None
    ) -> str:
        """Do the zeta thing.

        Args:
            name: who to zeta
            count: how many times,
                at most 3
        """
        return f"{name}x{count}{tags or ''}"

    @reg.tool
    async def alpha(ctx: ToolContext) -> str:
        """Boom."""
        raise RuntimeError("kaput")

    @reg.tool
    async def buggy(ctx: ToolContext, value: str) -> str:
        """Has a bug inside."""
        return value + 1  # TypeError from the tool's own code

    return reg


def test_schema_from_signature_and_docstring():
    reg = make()
    assert reg.names() == ["alpha", "buggy", "zeta"]
    fn = reg.schemas()[2]["function"]
    assert fn["name"] == "zeta" and fn["description"] == "Do the zeta thing."
    props = fn["parameters"]["properties"]
    assert props["name"] == {"type": "string", "description": "who to zeta"}
    assert props["count"] == {"type": "integer", "description": "how many times, at most 3"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert fn["parameters"]["required"] == ["name"]


def test_schemas_are_stable():
    assert json.dumps(make().schemas()) == json.dumps(make().schemas())


async def test_call_ok_and_errors_never_raise():
    reg, ctx = make(), ToolContext()
    assert await reg.call("zeta", '{"name": "bob", "count": 2}', ctx) == "bobx2"
    assert (await reg.call("nope", "{}", ctx)).startswith("error: unknown tool")
    assert (await reg.call("zeta", "{not json", ctx)).startswith("error: invalid arguments")
    assert (await reg.call("zeta", '{"bogus": 1, "name": "x"}', ctx)).startswith(
        "error: unknown argument"
    )
    assert (await reg.call("zeta", "{}", ctx)).startswith("error: bad arguments")
    assert "kaput" in await reg.call("alpha", "{}", ctx)


async def test_typeerror_inside_tool_is_not_blamed_on_arguments():
    reg, ctx = make(), ToolContext()
    out = await reg.call("buggy", '{"value": "x"}', ctx)
    assert out.startswith("error: buggy failed: TypeError")
    missing = await reg.call("buggy", "{}", ctx)
    assert missing.startswith("error: bad arguments for buggy") and "value" in missing
