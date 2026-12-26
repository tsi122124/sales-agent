"""The run's world: its tools are discovered at run time, never assumed.

Sim Hours documents no fixed tool list for the operator world: "Read the exact list,
descriptions and input schemas from the world door's tools/list" (factory-contract-v1 §4).
The same page says "Every state-changing service tool takes an idempotency_key", so that
field is how a write is told apart from a read. The name then says what kind of write it is,
which decides which policy rules apply.
"""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import mcp_types as types

from sales_agent.mcp_util import open_session, tool_output

WRITE_MARKER = "idempotency_key"
# A world call may take this long. Asking a person is the slowest: one took 20 s with two more waiting.
WORLD_READ_TIMEOUT_S = 45.0

# Checked in order: the first pattern that matches the tool name names the kind. Order matters:
# teamchat_post is internal before "post" makes it a message, crm_request_discount is an approval
# (finance decides it) before "crm" makes it a record, and crm_create_quote is a quote, which
# carries a price to a buyer, so the price and discount rules apply to it.
WRITE_KINDS: list[tuple[str, re.Pattern[str]]] = [
    ("internal", re.compile(r"teamchat_post|team_chat_post|internal_note")),
    ("approval", re.compile(r"approv|discount")),
    ("quote", re.compile(r"quote")),
    ("order", re.compile(r"order|pilot|submit")),
    ("calendar", re.compile(r"calendar|book|meeting|schedule|invite")),
    ("message", re.compile(r"send|reply|mail|email|message|post|outreach|respond")),
]
# Asking a person is not a write to a system, but it reaches a person, so it is its own kind
# and the opt-out rule applies to it. It is "ask" whether or not the tool takes a key.
ASK_PATTERN = re.compile(r"^ask|ask_")


@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str
    schema: dict[str, Any]
    kind: str  # read, ask, internal, message, quote, calendar, approval, order, record or other_write

    @property
    def is_write(self) -> bool:
        return self.kind not in ("read", "ask")

    @property
    def keyed(self) -> bool:
        props = self.schema.get("properties", {}) if isinstance(self.schema, dict) else {}
        return WRITE_MARKER in props

    def brief(self, limit: int = 300) -> dict[str, Any]:
        """What an agent sees of the tool: its name, kind, purpose and argument names."""
        props = self.schema.get("properties", {}) if isinstance(self.schema, dict) else {}
        args = {
            name: str(spec.get("type", "")) if isinstance(spec, dict) else ""
            for name, spec in props.items()
            if name != WRITE_MARKER
        }
        return {"name": self.name, "kind": self.kind, "description": self.description[:limit], "args": args}


JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def arg_spec(spec: Any) -> str:
    """One argument as an agent sees it: its type, allowed values, pattern and units."""
    if not isinstance(spec, dict):
        return ""
    options = spec.get("anyOf") or [spec]
    types = [str(o.get("type")) for o in options if isinstance(o, dict) and o.get("type")]
    text = " or ".join(t for t in types if t != "null") or "any"
    if "null" in types:
        text += " (optional)"
    for option in options:
        if isinstance(option, dict):
            if option.get("enum"):
                text += f" one of {option['enum']}"
            if option.get("pattern"):
                text += f" matching {option['pattern']}"
    if spec.get("description"):
        text += f": {str(spec['description'])[:120]}"
    return text


def check_args(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """What is wrong with the arguments against the tool's input schema, before the world sees them.
    The world only says "check arguments", so the exact reason is given back to the model here."""
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    problems = [
        f"{name} is required" for name in schema.get("required") or [] if name != WRITE_MARKER and name not in args
    ]
    for name, value in args.items():
        spec = props.get(name)
        if not isinstance(spec, dict):
            if props and name != WRITE_MARKER:
                problems.append(f"{name} is not an argument of this tool")
            continue
        options = [o for o in (spec.get("anyOf") or [spec]) if isinstance(o, dict)]
        allowed = [o for o in options if "type" in o]
        if allowed and not any(_is_type(value, str(o["type"])) for o in allowed):
            wanted = " or ".join(str(o["type"]) for o in allowed)
            problems.append(f"{name} must be {wanted}, not {type(value).__name__}")
        enums = [o["enum"] for o in options if o.get("enum")]
        if enums and value is not None and not any(value in e for e in enums):
            problems.append(f"{name} must be one of {enums[0]}")
    return problems


def _is_type(value: Any, wanted: str) -> bool:
    if wanted in ("integer", "number") and isinstance(value, bool):
        return False
    if wanted == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, JSON_TYPES.get(wanted, (object,)))


def classify(name: str, schema: dict[str, Any]) -> str:
    lowered = name.lower()
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    if ASK_PATTERN.search(lowered):
        return "ask"
    if WRITE_MARKER not in props:
        return "read"
    for kind, pattern in WRITE_KINDS:
        if pattern.search(lowered):
            return kind
    if re.search(r"crm|note|status|stage|tag|record|mark|update|log|set_", lowered):
        return "record"
    return "other_write"


def is_real_world(world: dict[str, Any] | None) -> bool:
    """Check contract sends a synthetic world. Only an https mcp_url is a real one to call."""
    if not world:
        return False
    return str(world.get("mcp_url", "")).startswith("https://") and bool(world.get("operator_token"))


class WorldSession(Protocol):
    async def list_tools(self) -> list[ToolInfo]: ...

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...


class McpWorldSession:
    def __init__(self, session: Any) -> None:
        self._session = session

    async def list_tools(self) -> list[ToolInfo]:
        tools: list[ToolInfo] = []
        cursor: str | None = None
        while True:
            params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
            result = await self._session.list_tools(params=params)
            for tool in result.tools:
                schema = tool.input_schema or {}
                tools.append(ToolInfo(tool.name, tool.description or "", schema, classify(tool.name, schema)))
            cursor = result.next_cursor
            if not cursor:
                return tools

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return tool_output(await self._session.call_tool(name, args))


@asynccontextmanager
async def connect(world: dict[str, Any]) -> AsyncIterator[WorldSession]:
    async with open_session(world["mcp_url"], world["operator_token"], read_timeout_s=WORLD_READ_TIMEOUT_S) as session:
        yield McpWorldSession(session)
