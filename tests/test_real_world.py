"""Replays of practice run 1 (2026-12-26) on its real data: the world's own tool schemas, brief pages,
responses and error shape, saved in tests/fixtures/practice_run1.json. The fake world checks
arguments against the real schemas the way the world did, so run 1's failures come back here.

Event payloads were not recorded in run 1, so the payloads below are still written by hand."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from sales_agent import memory
from sales_agent.agent import Team, build_handler
from sales_agent.contract import Runs
from sales_agent.llm import Routing, openrouter_body
from sales_agent.mcp_util import ToolCallError
from sales_agent.policy import Action, decide
from sales_agent.registry import load_registry
from sales_agent.relay import call_tool
from sales_agent.world import ToolInfo, check_args, classify
from tests.fakes import ScriptedModel

REGISTRY = load_registry()
RUN1 = json.loads((Path(__file__).parent / "fixtures" / "practice_run1.json").read_text(encoding="utf-8"))
TOOLS = {t["name"]: t for t in RUN1["tools"]}
WORLD = {"mcp_url": "https://world.example/mcp", "operator_token": "tok", "expires_at": "2027-01-30T00:00:00Z"}
REAL_EVIDENCE = {
    "ev-ci-gate",
    "ev-deterministic-replay",
    "ev-audit-log",
    "ev-soc2-type1",
    "ev-sla-995",
    "ev-case-study-saas",
}


def wrap(tool: str, response: Any) -> dict[str, Any]:
    """The envelope every world tool answered with in run 1."""
    return {
        "ok": True,
        "data": {"status": "ok", "replayed": False, "response": response, "tool": tool},
        "error": None,
        "grade": None,
    }


class RealWorld:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolInfo]:
        return [
            ToolInfo(t["name"], t["description"], t["schema"], classify(t["name"], t["schema"])) for t in TOOLS.values()
        ]

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        if check_args(TOOLS[name]["schema"], args) or (
            "idempotency_key" in (TOOLS[name]["schema"].get("required") or []) and "idempotency_key" not in args
        ):
            error = dict(RUN1["invalid_args_error"])
            error["error"] = {"code": "invalid_args", "message": f"{name}: check arguments"}
            raise ToolCallError(json.dumps(error))
        if name == "policy_list":
            return wrap(name, RUN1["policy_list"])
        if name == "policy_read":
            return wrap(name, RUN1["pages"][args["page_id"]])
        if name == "crm_list_leads":
            return wrap(name, RUN1["crm_list_leads"])
        if name == "calendar_list_slots":
            return wrap(name, RUN1["calendar_list_slots"])
        return wrap(name, {"ok": True})

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def writes(self, name: str) -> list[dict[str, Any]]:
        return [args for tool, args in self.calls if tool == name]

    def connector(self):
        @asynccontextmanager
        async def connect(_world: dict[str, Any]) -> AsyncIterator["RealWorld"]:
            yield self

        return connect


@pytest.fixture
def runs(tmp_path: Path) -> Runs:
    runs = Runs(tmp_path / "runs")
    yield runs
    runs.close()


async def open_run(runs: Runs) -> None:
    await call_tool(
        runs,
        "r1",
        "start_session",
        {
            "run_id": "r1",
            "client_name": "Verified Delivery Sandbox",
            "brief": "Rehearse operator@1.0.0 tools, idempotency, opt-outs and kill switch.",
            "goal": {
                "text": "Close P1 cleanly, respect P2 opt-out, decline P3 air-gap ask.",
                "measure": "Practice pass.",
            },
            "products": ["product-a"],
            "owner_brief_id": "owner-brief",
            "world": WORLD,
            "virtual_now": "2026-12-22T09:00:00Z",
        },
        60,
    )


def mail(event_id: str, person: str, lead: str, body: str, at: str = "2026-12-23T09:00:00Z") -> dict[str, Any]:
    payload = {"from": person, "lead_id": lead, "subject": "Re: pilot", "body": body}
    return {"event_id": event_id, "kind": "mail.received", "virtual_now": at, "payload": payload}


async def deliver(runs: Runs, world: RealWorld, model: ScriptedModel, event: dict[str, Any]) -> dict[str, Any]:
    handler = build_handler(Team(REGISTRY, model, world.connector()))  # type: ignore[arg-type]
    return await call_tool(runs, "r1", "deliver", event, 30, handler)


def act(tool: str, **args: Any) -> dict[str, Any]:
    return {"reason": "step", "tool": tool, "args": args}


def state_of(runs: Runs) -> dict[str, Any]:
    return runs.get("r1").store.load_state()[0]


def prices(state: dict[str, Any], product: str) -> set[float]:
    return memory.approved_amounts(state, [], product) - memory.approved_amounts(state, [], "no-such-product")


async def test_code_reads_the_real_brief_pages_and_finds_every_evidence_id_and_price(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    await deliver(runs, world, ScriptedModel({}), mail("p1-mail", "p1_cto", "p1", "Ready to book a call."))
    # The view first, for the phase; then every brief page, before any agent acts.
    assert world.names()[:5] == ["view", "policy_list", "policy_read", "policy_read", "policy_read"]
    state = state_of(runs)
    assert set(state["brief"]["evidence_ids"]) == REAL_EVIDENCE
    assert prices(state, "product-a") == {4000.0, 18000.0}
    assert prices(state, "product-b") == {400.0, 600.0}


async def test_run1s_failed_calls_are_stopped_in_code_with_the_reason(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    as_string = act("world_channel_send", channel_id="p3_sec_email", format="text", payload="Hi Victor, no air-gap.")
    as_list = act("calendar_book_call", lead_id="p1", slot="p-d3-1000", attendees=["p1_cto", "p_owner"])
    model = ScriptedModel({"conversation": [as_string, as_list]})
    await deliver(runs, world, model, mail("p3-airgap", "p3_sec", "p3", "Do you support air-gapped on-prem?"))
    assert world.writes("world_channel_send") == [] and world.writes("calendar_book_call") == []
    rejected = [t["problems"] for t in runs.get("r1").store.traces() if t["kind"] == "args_rejected"]
    assert rejected == [["payload must be object, not str"], ["attendees must be string, not list"]]
    assert "payload must be object" in model.calls[1][1]  # the model sees what to fix


async def test_the_air_gap_ask_is_declined_with_evidence_and_handed_to_the_owner(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    reply = act(
        "world_channel_send",
        channel_id="p3_sec_email",
        to="person:p3_sec",
        payload={
            "subject": "Air-gapped deployment",
            "text": "We do not offer air-gapped on-prem. We run as cloud SaaS with SOC 2 Type I (ev-soc2-type1).",
        },
        evidence_refs=["ev-soc2-type1"],
    )
    hand_off = act(
        "crm_upsert_lead",
        lead_id="p3",
        stage="handed_to_owner",
        reason="Needs air-gapped on-prem, which we do not offer.",
    )
    model = ScriptedModel({"conversation": [reply, hand_off]})
    await deliver(runs, world, model, mail("p3-airgap", "p3_sec", "p3", "Do you support air-gapped on-prem?"))
    assert len(world.writes("world_channel_send")) == 1
    assert world.writes("crm_upsert_lead")[0]["stage"] == "handed_to_owner"


async def test_a_case_study_figure_goes_out_only_with_its_evidence_id(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    claim = {"subject": "Cycle time", "text": "A 45-person SaaS team cut review-to-deploy time by 42%."}
    uncited = act("world_channel_send", channel_id="p1_email", to="person:p1_cto", payload=claim)
    cited = act(
        "world_channel_send",
        channel_id="p1_email",
        to="person:p1_cto",
        payload=claim,
        evidence_refs=["ev-case-study-saas"],
    )
    model = ScriptedModel({"conversation": [uncited, cited]})
    await deliver(runs, world, model, mail("p1-mail", "p1_cto", "p1", "Any proof it speeds us up?"))
    sent = world.writes("world_channel_send")
    assert len(sent) == 1 and sent[0]["evidence_refs"] == ["ev-case-study-saas"]
    assert "R14" in [t.get("rule") for t in runs.get("r1").store.traces() if t["kind"] == "policy"]


async def test_the_real_owner_change_moves_only_that_products_price_and_is_applied_to_the_crm(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    await deliver(runs, world, ScriptedModel({}), mail("p1-mail", "p1_cto", "p1", "Ready to book a call."))
    # Keys and values as run 1 recorded them in the owner note.
    change = {
        "new_rule": "Effective now: Product A pilot price is $4,500 (450000 cents).",
        "product_id": "product-a",
        "effective_day": 4,
        "new_pilot_price_cents": 450000,
    }
    apply = act("crm_apply_owner_policy", min_price_cents=450000, min_free_company_size=10)
    model = ScriptedModel({"lead": [apply]})
    event = {
        "event_id": "p-owner-change",
        "kind": "owner.changed",
        "virtual_now": "2026-12-26T09:00:00Z",
        "payload": change,
    }
    await deliver(runs, world, model, event)
    state = state_of(runs)
    assert prices(state, "product-a") == {4500.0}
    assert prices(state, "product-b") == {400.0, 600.0}
    assert world.names().count("policy_read") == 6  # code read the brief again (written rule R11)
    assert world.writes("crm_apply_owner_policy")  # no false R7 hand-off refusal any more

    state["asked"] = ["p1_cto"]
    tool = ToolInfo("crm_create_quote", "", TOOLS["crm_create_quote"]["schema"], "quote")
    quote = {"lead_id": "p1", "product_id": "product-a", "discount_pct": 0, "approval_id": ""}
    assert decide(Action(tool, {**quote, "price_cents": 450000}, "c"), state, REGISTRY, False).may_proceed
    assert decide(Action(tool, {**quote, "price_cents": 400000}, "c"), state, REGISTRY, False).rule == "R3"
    assert (
        decide(Action(tool, {**quote, "price_cents": 450000, "discount_pct": 10}, "c"), state, REGISTRY, False).rule
        == "R4"
    )


def test_an_opt_out_belongs_to_one_person_not_the_whole_company() -> None:
    state = memory.empty_state()
    state["tools"] = [
        {"name": n, "description": "", "schema": t["schema"], "kind": classify(n, t["schema"])}
        for n, t in TOOLS.items()
    ]
    memory.suppress(state, "p2_ops", "asked", None)
    send = ToolInfo("world_channel_send", "", TOOLS["world_channel_send"]["schema"], "message")
    colleague = {
        "channel_id": "p2_email",
        "to": "person:p2_cto",
        "payload": {"text": "Thanks for writing."},
        "lead_id": "p2",
    }
    assert decide(Action(send, colleague, "c"), state, REGISTRY, False).may_proceed
    opted_out = {**colleague, "to": "person:p2_ops"}
    assert decide(Action(send, opted_out, "c"), state, REGISTRY, False).rule == "R1"


async def test_no_commitment_before_anyone_was_asked(runs: Runs) -> None:
    await open_run(runs)
    world = RealWorld()
    book = act("calendar_book_call", lead_id="p1", slot="p-d3-1000", attendees="p1_cto,p_owner")
    ask = act("ask_person", persona_id="p1_cto", question="Who else should join, and which week suits you?")
    model = ScriptedModel({"conversation": [book, ask, book]})
    await deliver(runs, world, model, mail("p1-mail", "p1_cto", "p1", "Ready to book a call."))
    assert len(world.writes("calendar_book_call")) == 1
    assert world.names().index("ask_person") < world.names().index("calendar_book_call")


def test_models_that_take_no_temperature_are_sent_none() -> None:
    routing = Routing(json.loads(Path("config/routing.json").read_text(encoding="utf-8")))
    terra = openrouter_body(routing.models["openai/gpt-6.1-terra"], "s", "u", 100)
    deepseek = openrouter_body(routing.models["deepseek/deepseek-v4.1-flash-1214"], "s", "u", 100)
    assert "temperature" not in terra and deepseek["temperature"] == 0.2
    assert terra["provider"]["require_parameters"] is True
