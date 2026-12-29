"""Tool registry: plain async functions become OpenAI-style tool schemas.

    @tool
    async def memory_save(ctx: ToolContext, name: str, content: str) -> str:
        '''Save a note.

        Args:
            name: short note name
            content: markdown body
        '''

The first parameter is always the ToolContext and is hidden from the model. The schema
comes from the signature (str/int/float/bool/list[str], defaults make a param optional)
and the docstring (summary + "Args:" lines). Tools must return a string; anything they
raise is caught and returned to the model as an error string.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import types
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

ToolFn = Callable[..., Awaitable[str]]

_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class ToolContext:
    """Per-turn dependencies handed to every tool call."""

    settings: Any = None
    store: Any = None
    channel: Any = None
    http: Any = None  # shared httpx.AsyncClient for web tools
    silent: bool = False  # set by stay_silent to end the turn without a message
    notes: list[str] = field(default_factory=list)  # free-form log of what tools did
    calls: list[str] = field(default_factory=list)  # short form of each call, for the transcript


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _json_type(args[0])
    if origin is list:
        (item,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _json_type(item)}
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    raise TypeError(f"unsupported tool parameter type: {annotation!r}")


_TRUE = {"true", "yes", "1"}
_FALSE = {"false", "no", "0"}


def coerce(value: Any, prop: dict[str, Any]) -> Any:
    """Fit a model-supplied JSON value to the parameter's JSON type. Raises ValueError.

    Models often quote things: "false", "10". Python would take the string "false" as true,
    so every value is checked and converted here before the tool runs.
    """
    kind = prop.get("type")
    if value is None:
        return None
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            return value.strip().lower() in _TRUE
        raise ValueError("expected true or false")
    if kind == "integer":
        if isinstance(value, bool):
            raise ValueError("expected a whole number")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                pass
        raise ValueError("expected a whole number")
    if kind == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError("expected a number") from None
    if kind == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        raise ValueError("expected text")
    if kind == "array":
        if not isinstance(value, list):
            raise ValueError("expected a list")
        return [coerce(v, prop.get("items", {})) for v in value]
    return value


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    doc = inspect.cleandoc(doc or "")
    summary, _, rest = doc.partition("\nArgs:")
    params: dict[str, str] = {}
    current = None
    for line in rest.splitlines():
        m = re.match(r"^\s+(\w+):\s*(.*)$", line)
        if m and (current is None or len(line) - len(line.lstrip()) <= 4):
            current = m.group(1)
            params[current] = m.group(2).strip()
        elif current and line.strip():
            params[current] += " " + line.strip()
    return " ".join(summary.split()), params


@dataclass
class Tool:
    name: str
    fn: ToolFn
    schema: dict[str, Any]
    param_names: list[str]
    signature: inspect.Signature


def build_tool(fn: ToolFn, name: str | None = None) -> Tool:
    if not inspect.iscoroutinefunction(fn):
        raise TypeError(f"tool {fn.__name__} must be async")
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    params = list(sig.parameters.values())[1:]  # drop ctx
    description, param_docs = _parse_docstring(fn.__doc__ or "")

    properties: dict[str, Any] = {}
    required: list[str] = []
    for p in params:
        prop = _json_type(hints[p.name])
        if p.name in param_docs:
            prop["description"] = param_docs[p.name]
        properties[p.name] = prop
        if p.default is inspect.Parameter.empty:
            required.append(p.name)

    tool_name = name or fn.__name__
    schema = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
    return Tool(tool_name, fn, schema, [p.name for p in params], sig)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, fn: ToolFn) -> ToolFn:
        t = build_tool(fn)
        if t.name in self._tools:
            raise ValueError(f"duplicate tool {t.name}")
        self._tools[t.name] = t
        return fn

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """Sorted by name so the serialized tools block is identical on every call."""
        return [self._tools[n].schema for n in self.names()]

    async def call(self, name: str, arguments: str, ctx: ToolContext) -> str:
        t = self._tools.get(name)
        if t is None:
            return f"error: unknown tool {name!r}. Available: {', '.join(self.names())}"
        try:
            args = json.loads(arguments or "{}")
        except ValueError as e:
            return f"error: invalid arguments for {name}: {e}"
        if not isinstance(args, dict):
            return f"error: invalid arguments for {name}: expected a JSON object"
        unknown = set(args) - set(t.param_names)
        if unknown:
            return f"error: unknown argument(s) for {name}: {', '.join(sorted(unknown))}"
        # Check arguments against the signature *before* calling, so a TypeError raised
        # inside the tool is reported as a tool failure, not as the model's mistake.
        try:
            t.signature.bind(ctx, **args)
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}"
        # Models often send null for "not set": use the default instead.
        params = t.signature.parameters
        for key in [k for k, v in args.items() if v is None]:
            if params[key].default is not inspect.Parameter.empty:
                del args[key]
        props = t.schema["function"]["parameters"]["properties"]
        for key, value in args.items():
            try:
                args[key] = coerce(value, props.get(key, {}))
            except ValueError as e:
                return f"error: bad value for {name}.{key}: {e}, got {value!r}"
        try:
            result = await t.fn(ctx, **args)
        except Exception as e:
            log.exception("tool %s failed", name)
            return f"error: {name} failed: {type(e).__name__}: {e}"
        return result if isinstance(result, str) else str(result)


# Default registry the bot uses; tool modules register into it with @tool.
registry = ToolRegistry()
tool = registry.tool
