"""The one action path. Every world call an agent proposes goes through here, and only here.

A read goes straight to the world. A write goes: stop check, policy, outbox, stop check, world.

The outbox key is built from what the write is (run, event, tool and who it reaches), not from
its wording or its step number. A model asked again after a crash can word a message
differently or reach it at another step, and the key is still the same. So a retried event
finds the write already recorded, replays the stored arguments with the same idempotency key
if it never finished, or returns the stored result if it did. This is a transactional outbox.
"""

import hashlib
import json
from typing import Any

from sales_agent import memory
from sales_agent.contract import Run
from sales_agent.mcp_util import ToolCallError
from sales_agent.policy import Action, Decision, decide, recipients_of, text_of, threads_of, values_under
from sales_agent.registry import Registry
from sales_agent.store import DONE, FAILED
from sales_agent.world import ToolInfo, WorldSession

RESULT_LIMIT = 3000
ID_KEYS = {"approval_id", "id", "request_id", "order_id", "message_id", "thread_id"}


def compact(value: Any, limit: int = RESULT_LIMIT) -> Any:
    text = json.dumps(value, default=str)
    return value if len(text) <= limit else text[:limit] + "...(cut)"


class Executor:
    def __init__(
        self, run: Run, world: WorldSession | None, registry: Registry, state: dict[str, Any], event_id: str
    ) -> None:
        self.run = run
        self.world = world
        self.registry = registry
        self.state = state
        self.event_id = event_id
        self.tools = {t["name"]: ToolInfo(**t) for t in state["tools"]}

    def outbox_key(self, info: ToolInfo, args: dict[str, Any], purpose: str, target: str) -> str:
        if info.kind in ("approval", "order") and target:
            what = f"{purpose}:{target}".lower()
        elif info.kind in ("approval", "order"):
            what = ""  # no target named: fall back to the arguments below, so two requests never share a key
        else:
            what = ",".join(recipients_of(args)) or target.lower()
        if not what:
            stable = {k: v for k, v in args.items() if k not in ("body", "text", "message", "content", "subject")}
            what = hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()[:16]
        return f"{self.run.run_id}|{self.event_id}|{info.name}|{what}"

    async def act(
        self, agent: str, tool: str, args: dict[str, Any], purpose: str = "", target: str = ""
    ) -> dict[str, Any]:
        if self.run.halted():
            return {"refused": "deny", "rule": "R11", "reason": "The owner stopped the agent."}
        info = self.tools.get(tool)
        if info is None:
            return {"error": f"no world tool named {tool}"}
        if self.world is None:
            return {"error": "this run has no real world to act in"}
        if not info.is_write:
            try:
                result = await self.world.call(tool, args)
            except ToolCallError as error:  # a refused read goes back to the model, it does not end the event
                return {"error": str(error)[:1000]}
            self.run.store.trace(self.event_id, "world_read", agent=agent, tool=tool, args=args)
            return {"result": compact(result)}
        return await self._write(agent, info, args, purpose, target)

    async def _write(
        self, agent: str, info: ToolInfo, args: dict[str, Any], purpose: str, target: str
    ) -> dict[str, Any]:
        assert self.world is not None  # act() returns before this when there is no world
        store = self.run.store
        key = self.outbox_key(info, args, purpose, target)
        entry = store.outbox_get(key)
        if entry is not None and entry.state == DONE:
            store.trace(self.event_id, "write_replayed", agent=agent, tool=info.name, key=key)
            return {
                "already_done": True,
                "note": "This write was already made for this event.",
                "result": compact(entry.result),
            }
        # A pending entry never finished: replay exactly what was recorded, not the new wording.
        use_args = (
            {k: v for k, v in entry.args.items() if k != "idempotency_key"} if entry and entry.state != FAILED else args
        )

        decision = decide(Action(info, use_args, agent, purpose, target), self.state, self.registry, self.run.halted())
        store.trace(
            self.event_id,
            "policy",
            agent=agent,
            tool=info.name,
            tier=decision.tier,
            rule=decision.rule,
            reason=decision.reason,
            recipients=decision.recipients,
        )
        if not decision.may_proceed:
            return {"refused": decision.tier, "rule": decision.rule, "reason": decision.reason}

        send_args = {**use_args, "idempotency_key": hashlib.sha256(key.encode()).hexdigest()[:40]}
        if entry is not None and entry.state == FAILED:
            store.outbox_retry(key, send_args)
        entry = store.outbox_add(key, self.event_id, 0, info.name, send_args)
        if self.run.halted():  # a stop that arrived after the policy check still wins
            return {"refused": "deny", "rule": "R11", "reason": "The owner stopped the agent."}
        try:
            result = await self.world.call(info.name, entry.args)
        except ToolCallError as error:
            store.outbox_finish(key, FAILED, {"error": str(error)[:1000]})
            store.trace(self.event_id, "write_failed", agent=agent, tool=info.name, key=key, error=str(error)[:500])
            return {"error": str(error)[:1000]}
        # Any other error (a dropped connection) leaves the entry pending, so a retry replays it.
        store.outbox_finish(key, DONE, result)
        self._after_write(agent, info, entry.args, decision, result, purpose, target)
        store.trace(
            self.event_id,
            "write_done",
            agent=agent,
            tool=info.name,
            key=key,
            tier=decision.tier,
            args=entry.args,
            purpose=purpose,
            target=target,
        )
        return {"done": True, "result": compact(result)}

    def _after_write(
        self,
        agent: str,
        info: ToolInfo,
        args: dict[str, Any],
        decision: Decision,
        result: dict[str, Any],
        purpose: str,
        target: str,
    ) -> None:
        now = self.state["session"].get("virtual_now")
        if info.kind == "message":
            if len(decision.recipients) == 1:  # a thread with one person: later replies into it resolve to them
                for thread in threads_of(result) + threads_of(args):
                    self.state["threads"].setdefault(thread, decision.recipients[0])
            for address in decision.recipients:
                memory.person(self.state, address)["sends"].append(now)
                memory.remember(
                    self.state,
                    "prospect",
                    f"We sent ({info.name}): {text_of(args)[:300]}",
                    f"{agent} via {info.name}",
                    now,
                    subject=address,
                )
        elif info.kind == "approval":
            ids = set(values_under(result, ID_KEYS)) | set(values_under(args, ID_KEYS))
            self.state["approvals_requested"][f"{purpose}:{target}"] = {
                "purpose": purpose or "unknown",
                "target": target,
                "agent": agent,
                "event_id": self.event_id,
                "amounts": memory.money_amounts(text_of(args)),
                "ids": sorted(ids),
                "at": now,
            }
        elif info.kind == "order":
            for approval in self.state["approvals"].values():
                if (
                    approval.get("decision") == "approved"
                    and approval.get("purpose") == "order"
                    and not approval.get("used")
                ):
                    target_l = target.lower()
                    if (
                        not approval.get("target")
                        or approval["target"].lower() in target_l
                        or target_l in approval["target"].lower()
                    ):
                        approval["used"] = now
                        break
        memory.remember(
            self.state, "system", f"{agent} did {info.name} ({decision.tier}): {decision.reason}", "executor", now
        )
