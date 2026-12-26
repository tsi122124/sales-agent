"""Relay worker: connects out to Sim Hours and serves the operator contract through its inbox.

Loop: endpoint_inbox_next (long-poll) -> endpoint_inbox_ack -> handle -> endpoint_reply.
Each item is handled in its own task, so one slow event never blocks a status or stop call.
The pattern is reused from my Week 2 harness (harness/relay.py).

Run: python -m sales_agent.relay
"""

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

from mcp.client.session import ClientSession

from sales_agent import contract
from sales_agent.agent import Team, build_handler, handle_event
from sales_agent.config import LOG_DIR, load_env
from sales_agent.contract import ContractError, EventHandler, Runs, SessionPreparer
from sales_agent.llm import ModelGateway
from sales_agent.mcp_util import open_session, tool_output
from sales_agent.registry import load_registry

POLL_WAIT_S = 20
DEFAULT_DEADLINE_S = 60.0
REPLY_MARGIN_S = 2.0  # answer this much before the deadline, to leave time for the reply itself
RECONNECT_DELAY_S = 5.0
REPLY_GRACE_S = 5.0  # keep trying a reply a little past its deadline: late beats never
SECRET_FIELDS = {"token", "secret", "authorization", "relay_key", "key", "operator_token"}
SECRET_SUFFIXES = ("_token", "_secret", "_key")

log = logging.getLogger("relay")


def redact(value: Any) -> Any:
    """Copy a payload with every secret field masked, so logs never hold tokens or keys."""
    if isinstance(value, dict):
        return {
            k: "***" if k.lower() in SECRET_FIELDS or k.lower().endswith(SECRET_SUFFIXES) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def seconds_left(deadline: Any) -> float:
    """Turn an item's deadline (unix seconds or ISO time) into seconds from now."""
    now = datetime.now(UTC)
    try:
        if isinstance(deadline, (int, float)):
            target = datetime.fromtimestamp(deadline, UTC)
        else:
            target = datetime.fromisoformat(str(deadline).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return DEFAULT_DEADLINE_S
    return max((target - now).total_seconds(), 0.0)


async def call_tool(
    runs: Runs,
    run_id: str | None,
    tool: str,
    args: dict[str, Any],
    deadline_s: float,
    handler: EventHandler = handle_event,
    preparer: SessionPreparer | None = None,
) -> dict[str, Any]:
    """Route one contract call to its handler. Shared by the relay and the tests."""
    if tool == "describe":
        return contract.describe(args)
    run = runs.get(run_id or args.get("run_id"))
    if tool == "start_session":
        answer = contract.start_session(run, args)
        if preparer is not None:
            await preparer(run, deadline_s)  # bounded by deadline_s: its own errors never fail the answer
        return answer
    if tool == "deliver":
        return await contract.deliver(run, args, deadline_s, handler)
    if tool == "status":
        return contract.status(run, args)
    if tool == "stop":
        return contract.stop(run, args)
    raise ContractError("unknown_tool", f"this agent has no tool {tool}")


class RelayWorker:
    def __init__(
        self,
        url: str,
        key: str,
        handler: EventHandler = handle_event,
        runs: Runs | None = None,
        preparer: SessionPreparer | None = None,
    ) -> None:
        self.url = url
        self.key = key
        self.handler = handler
        self.preparer = preparer
        self.runs = runs or Runs()
        self.in_flight: set[str] = set()
        self.session: ClientSession | None = None
        self.handlers: set[asyncio.Task[None]] = set()
        LOG_DIR.mkdir(exist_ok=True)
        self.event_log = LOG_DIR / "relay.jsonl"

    def record(self, event: str, **fields: Any) -> None:
        entry = {"at": datetime.now(UTC).isoformat(), "event": event, **redact(fields)}
        with self.event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    async def answer(self, item: dict[str, Any]) -> dict[str, Any]:
        """Work out the reply for one inbox item: {"output": ...} or {"error": ...}."""
        kind = item.get("kind")
        deadline_s = max(seconds_left(item.get("deadline")) - REPLY_MARGIN_S, 1.0)
        try:
            if kind in ("call", "health"):
                output = await call_tool(
                    self.runs,
                    item.get("run_id"),
                    item.get("tool", ""),
                    item.get("args") or {},
                    deadline_s,
                    self.handler,
                    self.preparer,
                )
                return {"output": output}
            if kind == "webhook":
                return {"output": {}}  # the operator contract takes no webhooks; acknowledged and logged
            if kind == "probe":
                return {"output": {"status": 404, "body": {"error": "this agent serves no HTTP probes"}}}
            raise ContractError("unknown_kind", f"unknown inbox item kind {kind}")
        except ContractError as error:
            return {"error": {"code": error.code, "message": error.message}}

    async def handle(self, item: dict[str, Any]) -> None:
        """Answer one item. It runs outside any one connection, so a relay drop mid-way does
        not cancel it: the reply goes out on whichever connection is live."""
        message_id = item["message_id"]
        try:
            reply = await self.answer(item)
        except Exception as error:  # last line of defence: every item must get an answer
            log.exception("handler crashed on %s", message_id)
            reply = {"error": {"code": "internal_error", "message": type(error).__name__}}
        try:
            await self.send_reply(message_id, reply, seconds_left(item.get("deadline")) + REPLY_GRACE_S)
        finally:
            self.in_flight.discard(message_id)

    async def send_reply(self, message_id: str, reply: dict[str, Any], within_s: float) -> None:
        give_up_at = asyncio.get_running_loop().time() + max(within_s, REPLY_GRACE_S)
        while True:
            session = self.session
            if session is not None:
                try:
                    status = tool_output(await session.call_tool("endpoint_reply", {"message_id": message_id, **reply}))
                    self.record("replied", message_id=message_id, reply=reply, relay_status=status)
                    return
                except Exception as error:
                    # Logged, not raised: one failed reply must not stop the others.
                    log.warning("reply to %s failed, will retry: %r", message_id, error)
                    self.record("reply_retry", message_id=message_id, error=repr(error))
            if asyncio.get_running_loop().time() >= give_up_at:
                self.record("reply_failed", message_id=message_id)
                return
            await asyncio.sleep(1.0)

    async def serve(self, session: ClientSession) -> None:
        self.session = session
        while True:
            item = tool_output(await session.call_tool("endpoint_inbox_next", {"wait_s": POLL_WAIT_S})).get("item")
            if not item:
                continue
            message_id = item["message_id"]
            self.record("received", item=item)
            if message_id in self.in_flight:
                continue  # already being handled; the relay sent it again
            self.in_flight.add(message_id)
            await session.call_tool("endpoint_inbox_ack", {"message_id": message_id})
            task = asyncio.create_task(self.handle(item))
            self.handlers.add(task)  # keep a reference until it finishes, or it can be garbage-collected
            task.add_done_callback(self.handlers.discard)

    async def run_forever(self) -> None:
        while True:
            try:
                async with open_session(self.url, self.key, read_timeout_s=POLL_WAIT_S + 20) as session:
                    log.info("connected to the relay")
                    await self.serve(session)
            except Exception:
                log.exception("relay connection lost, reconnecting in %.0f s", RECONNECT_DELAY_S)
                self.record("disconnected")
            finally:
                self.session = None
            await asyncio.sleep(RECONNECT_DELAY_S)


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "agent.log", encoding="utf-8")],
    )
    env = load_env()
    missing = [name for name in ("SIMHOURS_RELAY_URL", "SIMHOURS_RELAY_KEY") if not env.get(name)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env first (see .env.example).")
    registry = load_registry()
    for error in registry.errors:
        log.warning("registry: %s", error)
    team = Team(registry, ModelGateway(env))
    worker = RelayWorker(
        env["SIMHOURS_RELAY_URL"], env["SIMHOURS_RELAY_KEY"], build_handler(team), preparer=team.prepare_session
    )
    asyncio.run(worker.run_forever())


if __name__ == "__main__":
    main()
