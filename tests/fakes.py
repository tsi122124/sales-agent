"""Test doubles: a world with discovered tools and a scripted model."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sales_agent.contract import Run
from sales_agent.llm import ModelRefused, Reply
from sales_agent.mcp_util import ToolCallError
from sales_agent.world import ToolInfo, classify

KEY = {"idempotency_key": {"type": "string"}}
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "view": {"properties": {}},
    "ask_person": {"properties": {"persona_id": {"type": "string"}, "question": {"type": "string"}}},
    "mail_send": {
        "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}, **KEY}
    },
    "teamchat_request_approval": {"properties": {"channel": {"type": "string"}, "text": {"type": "string"}, **KEY}},
    "submit_order": {"properties": {"customer": {"type": "string"}, "product": {"type": "string"}, **KEY}},
    "calendar_book": {"properties": {"attendee": {"type": "string"}, "time": {"type": "string"}, **KEY}},
}


class FakeWorld:
    def __init__(self, fail_network_once: set[str] | None = None, refuse: set[str] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_network_once = set(fail_network_once or ())
        self.refuse = set(refuse or ())

    async def list_tools(self) -> list[ToolInfo]:
        return [ToolInfo(name, f"{name} tool", schema, classify(name, schema)) for name, schema in TOOL_SCHEMAS.items()]

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        if name in self.fail_network_once:
            self.fail_network_once.discard(name)
            raise ConnectionError("connection dropped after the world took the call")
        if name in self.refuse:
            raise ToolCallError(f"{name}: invalid arguments")
        if name == "teamchat_request_approval":
            return {"approval_id": "ap-1", "status": "pending"}
        return {"ok": True}

    def writes(self, name: str) -> list[dict[str, Any]]:
        return [args for tool, args in self.calls if tool == name]

    def connector(self):
        @asynccontextmanager
        async def connect(_world: dict[str, Any]) -> AsyncIterator["FakeWorld"]:
            yield self

        return connect


class ScriptedModel:
    """Returns the next scripted action for each agent; finish when the script runs out."""

    def __init__(self, script: dict[str, list[dict[str, Any]]]) -> None:
        self.script = {agent: list(actions) for agent, actions in script.items()}
        self.calls: list[tuple[str, str]] = []

    async def complete_json(
        self,
        run: Run,
        agent: str,
        system: str,
        user: str,
        max_tokens: int | None = None,
        event_id: str = "",
        deadline: float | None = None,
    ) -> Reply:
        if run.halted():
            raise ModelRefused("the owner stopped the agent")
        self.calls.append((agent, user))
        actions = self.script.get(agent, [])
        action = actions.pop(0) if actions else {"tool": "finish", "summary": f"{agent} done"}
        return Reply(action, "scripted", 10, 10, 0.0)


REAL_WORLD = {"mcp_url": "https://world.example/mcp", "operator_token": "tok", "expires_at": "2027-01-30T00:00:00Z"}
