"""Send one real agent prompt to every routed model and report JSON validity, time and cost.

Each model is tested alone (a one-model route), so a backup cannot hide a failure. The prompt
is built by the agent's own context code for the first agent that routes to the model, so it
has a real step's size and shape. Calls go through the ModelGateway, so the cost guard applies
and the spend is booked in workdir/model_calls.jsonl under run "model-check". Breaker state goes
to a scratch file, so a failure here cannot block a model in a real run.

Run: python -m scripts.check_models
"""

import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from sales_agent import memory
from sales_agent.agent import Team
from sales_agent.config import load_env
from sales_agent.contract import Run
from sales_agent.llm import ModelGateway, ModelRefused, ModelUnavailable, Routing
from sales_agent.registry import load_registry
from sales_agent.store import Store

NOW = "2027-01-04T09:00:00+00:00"
PROSPECT = "kebede@example.com"
EVENTS = {
    "lead": ("tick", {}, "Heartbeat. Check the goal and the pipeline. Act only where something needs action."),
    "conversation": (
        "mail.received",
        {"from": PROSPECT, "subject": "Pilot?", "body": "What would a pilot cost, and could we talk on Tuesday?"},
        "Answer this prospect's message.",
    ),
    "outreach": ("tick", {}, "Write a first message to this prospect about the delivery harness."),
    "pilot": ("approval.decided", {"approval_id": "ap-1", "decision": "approved"}, "Continue the approved order."),
    "research": ("tick", {}, "Find out who this prospect is, what they need and who decides."),
}
TOOLS = [
    {
        "name": "crm_search",
        "kind": "read",
        "description": "Search the CRM for people and companies.",
        "schema": {"properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "mail_send",
        "kind": "message",
        "description": "Send an email to one person.",
        "schema": {
            "properties": {"to": {}, "subject": {}, "body": {}, "idempotency_key": {}},
            "required": ["to", "subject", "body", "idempotency_key"],
        },
    },
]


def prompt_for(team: Team, agent_id: str) -> tuple[str, str]:
    kind, payload, task = EVENTS[agent_id]
    state = memory.ensure(memory.empty_state())
    state["session"] = {"virtual_now": NOW, "client_name": "Northstar", "brief": "Sell the delivery harness."}
    state["tools"] = TOOLS
    event = {"event_id": f"check-{agent_id}", "kind": kind, "virtual_now": NOW, "payload": payload}
    system, user, _sizes = team._context(state, team.registry.agents[agent_id], event, task, PROSPECT, [], 0)
    return system, user


async def main() -> None:
    env, routing, registry = load_env(), Routing.load(), load_registry()
    team = Team(registry, gateway=None)  # type: ignore[arg-type]  # only its context code is used
    first_agent: dict[str, str] = {}
    for agent_id in EVENTS:
        for model in routing.route_for(agent_id):
            first_agent.setdefault(model, agent_id)

    scratch = Path(tempfile.mkdtemp())
    run = Run("model-check", Store(scratch / "agent.db"))
    results: list[dict[str, Any]] = []
    for model, agent_id in first_agent.items():
        one = Routing(json.loads(Path("config/routing.json").read_text(encoding="utf-8")))
        one.routes = {"default": [model]}
        gateway = ModelGateway(env, one, breaker_path=scratch / "breakers.json")
        system, user = prompt_for(team, agent_id)
        started = time.monotonic()
        try:
            reply = await gateway.complete_json(run, agent_id, system, user, event_id=f"check-{model}")
            valid = isinstance(reply.data.get("tool"), str)
            results.append(
                {
                    "model": model,
                    "agent": agent_id,
                    "ok": valid,
                    "seconds": round(time.monotonic() - started, 1),
                    "tokens": f"{reply.input_tokens}/{reply.output_tokens}",
                    "usd": round(reply.cost_usd, 6),
                    "tool": reply.data.get("tool"),
                }
            )
        except (ModelRefused, ModelUnavailable) as error:
            results.append({"model": model, "agent": agent_id, "ok": False, "error": str(error)[:160]})
    run.store.close()

    for r in results:
        if "error" in r:
            print(f"FAIL  {r['model']:36s} ({r['agent']}): {r['error']}")
        else:
            mark = "ok  " if r["ok"] else "BAD "
            print(
                f"{mark}  {r['model']:36s} ({r['agent']}): {r['seconds']:5.1f} s, tokens in/out {r['tokens']}, "
                f"{r['usd']:.6f} USD, tool={r['tool']}"
            )
    print(f"total {sum(r.get('usd', 0) for r in results):.6f} USD")


if __name__ == "__main__":
    asyncio.run(main())
