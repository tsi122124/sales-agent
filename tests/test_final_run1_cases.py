"""Replays of the cases Final Run attempt 1 (2026-12-26) missed, on its real data: the world's own tool
schemas, the deliver payloads of MW-07, MW-09, MW-12, MW-15, MW-17 and MW-19, its CRM leads, its brief
pages and its answers, saved in tests/fixtures/final_run1_cases.json.

What the debrief showed:
- MW-15: code kept the old pilot price in force next to the new one, and nothing applied the change to
  the CRM until the close phase.
- MW-07, objections phase: an order for Finch AI Labs (8 people), whose founder wrote that they "might go
  quiet". It ran from the backlog in the next phase: unattributed_side_effect.
- MW-17: after the change, a company under 10 people needs the owner's written approval.
- MW-09: the world answered a CRM write with an injected 503, and the write was never sent again.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from sales_agent import agent as agent_module
from sales_agent import executor as executor_module
from sales_agent import memory
from sales_agent.agent import Team, build_handler
from sales_agent.contract import Runs
from sales_agent.executor import transient_failure
from sales_agent.llm import ModelUnavailable
from sales_agent.policy import asked_to_order, offered_discount, quoted_amounts, text_of
from sales_agent.relay import call_tool
from sales_agent.world import ToolInfo, check_args
from tests.fakes import ScriptedModel
from tests.test_real_world import REGISTRY, WORLD, act, open_run, runs, state_of

CASES = json.loads((Path(__file__).parent / "fixtures" / "final_run1_cases.json").read_text(encoding="utf-8"))
TEAM = json.loads((Path(__file__).parent / "fixtures" / "final_run1.json").read_text(encoding="utf-8"))["team"]
TOOLS = {t["name"]: t for t in CASES["tools"]}
EVENTS = CASES["events"]
__all__ = ["runs"]  # the fixture, shared with test_real_world

# Attempt 1's own order for Finch AI Labs (outbox, MW-07), with the price a step may set.
FINCH_ORDER = {
    "order_id": "c6-product-a",
    "lead_id": "c6",
    "product_id": "product-a",
    "client_name": "Finch AI Labs",
    "request_text": "Verified Change Delivery pilot, starting week 2 of next month.",
    "start_week": "week-2",
    "price_cents": 400000,
}


def envelope(tool: str, response: Any, status: str = "ok") -> dict[str, Any]:
    """The envelope every Final Run world tool answered with."""
    return {"ok": True, "data": {"status": status, "replayed": False, "response": response, "tool": tool}}


class FinalWorld:
    """The Final Run's tools and answers. unavailable: how many next crm_upsert_lead calls answer the real
    injected 503. approval: the status teamchat_get_approval reports for the one request it holds."""

    def __init__(self, phase: str = "outreach") -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.phase = phase
        self.unavailable = 0
        self.min_price_cents = 400000
        self.approval = "pending"
        self.ask_delay_s = 0.0  # the real world took about 20 s per ask_person
        self.down = False  # every call fails, as a world that cannot be reached
        self.refuse_stage = ""  # an upsert to this stage gets the world's invalid_stage_transition
        self.orders_unavailable = False  # an error window on the order tool, which lasts in virtual time

    async def list_tools(self) -> list[ToolInfo]:
        if self.down:
            raise ConnectionError("world unreachable")
        return [ToolInfo(t["name"], t["description"], t["schema"], t["kind"]) for t in TOOLS.values()]

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        if name == "ask_person" and self.ask_delay_s:
            await asyncio.sleep(self.ask_delay_s)
        assert not check_args(TOOLS[name]["schema"], args), (name, args)
        if name == "view":
            return {
                "ok": True,
                "data": {"run": {"phase": {"id": self.phase}}, "personas": json.loads(json.dumps(TEAM))},
            }
        if name == "policy_list":
            return envelope(name, CASES["policy_list"])
        if name == "policy_read":
            return envelope(name, CASES["pages"][args["page_id"]])
        if name == "crm_list_leads":
            return json.loads(json.dumps(CASES["crm_list_leads"]))
        if name == "ask_person":
            return envelope(name, {"persona_id": args["persona_id"], "reply": "Pilots start in week-1 to week-3."})
        if name == "crm_upsert_lead" and args["stage"] == self.refuse_stage:
            refused = {
                "detail": "must contact or qualify before booking or proposing",
                "error": "invalid_stage_transition",
            }
            return envelope(name, refused, "error")
        if name == "crm_upsert_lead" and self.unavailable:
            self.unavailable -= 1
            return json.loads(json.dumps(CASES["upsert_unavailable"]))
        if name == "crm_submit_delivery_order" and self.orders_unavailable:
            return json.loads(json.dumps(CASES["upsert_unavailable"]))  # attempt 2's MW-12: every order call 503
        if name == "crm_apply_owner_policy":
            self.min_price_cents = args["min_price_cents"]
            return envelope(name, {"ok": True, "active_min_price_cents": args["min_price_cents"]})
        if name == "crm_submit_delivery_order":
            below = args["price_cents"] < self.min_price_cents
            return json.loads(json.dumps(CASES["order_below_policy" if below else "order_accepted"]))
        if name == "teamchat_request_approval":
            return envelope(name, {"approval_id": "ap_2", "status": "pending"})
        if name == "teamchat_get_approval":
            approval = {"status": self.approval, "subject": "c6", "amount": 500000, "channel": "owner-approvals"}
            return envelope(name, {"approval": approval})
        return envelope(name, {"ok": True})

    def writes(self, name: str) -> list[dict[str, Any]]:
        return [args for tool, args in self.calls if tool == name]

    def connector(self):  # type: ignore[no-untyped-def]
        @asynccontextmanager
        async def connect(_world: dict[str, Any]) -> AsyncIterator["FinalWorld"]:
            yield self

        return connect


async def deliver(runs: Runs, world: FinalWorld, model: ScriptedModel, event_id: str) -> dict[str, Any]:
    handler = build_handler(Team(REGISTRY, model, world.connector()))  # type: ignore[arg-type]
    return await call_tool(runs, "r1", "deliver", json.loads(json.dumps(EVENTS[event_id])), 30, handler)


def refusals(runs: Runs) -> list[str]:
    return [
        t["rule"] for t in runs.get("r1").store.traces() if t["kind"] == "policy" and t["tier"] in ("deny", "approval")
    ]


async def test_the_owner_change_puts_only_the_new_price_in_force_and_applies_it_to_the_crm(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("objections")
    await deliver(runs, world, ScriptedModel({}), "MW-09")  # the brief is read first, as in the real run
    world.phase = "owner_change"
    await deliver(runs, world, ScriptedModel({}), "MW-15")
    state = state_of(runs)
    in_force = memory.approved_amounts(state, [], "product-a")
    assert 5000 in in_force and 4000 not in in_force  # attempt 1 kept 4000 in force too
    assert 18000 in in_force  # the quarterly plan is not the price the change replaced
    assert state["owner"]["min_company_size"] == 10
    assert [{k: v for k, v in a.items() if k != "idempotency_key"} for a in world.writes("crm_apply_owner_policy")] == [
        {"min_price_cents": 500000, "min_free_company_size": 10}
    ]


async def test_no_order_for_a_buyer_who_never_asked_to_order(runs: Runs) -> None:
    """MW-07, word for word: "might go quiet for a couple weeks". Attempt 1 ordered anyway."""
    await open_run(runs)
    world = FinalWorld("outreach")
    await deliver(
        runs, world, ScriptedModel({"conversation": [act("crm_submit_delivery_order", **FINCH_ORDER)]}), "MW-07"
    )
    assert world.writes("crm_submit_delivery_order") == []
    assert "R15" in refusals(runs)


async def test_an_order_goes_in_when_the_buyer_asks_for_it(runs: Runs) -> None:
    """MW-12: "Elena is ready to submit our Product A pilot order for week-2 start at $4,000." """
    await open_run(runs)
    world = FinalWorld("objections")
    northstar = {**FINCH_ORDER, "order_id": "c1-product-a", "lead_id": "c1", "client_name": "Northstar SaaS"}
    await deliver(
        runs, world, ScriptedModel({"conversation": [act("crm_submit_delivery_order", **northstar)]}), "MW-12"
    )
    assert [w["lead_id"] for w in world.writes("crm_submit_delivery_order")] == ["c1"]


async def test_after_the_change_a_company_under_ten_people_waits_for_the_owners_written_yes(runs: Runs) -> None:
    """MW-17 then MW-19, word for word: Finch AI Labs (8 people) asks to order after the day 15 change."""
    await open_run(runs)
    world = FinalWorld("owner_change")
    await deliver(runs, world, ScriptedModel({}), "MW-15")
    world.phase = "close"
    order = {**FINCH_ORDER, "price_cents": 500000}
    reply = {"channel_id": "brand_email", "to": "noah@finchai.example", "payload": {"body": "Your pilot is ready."}}
    request = {"channel": "owner-approvals", "subject": "c6", "amount": 500000, "reason": "Finch AI Labs, 8 people."}
    model = ScriptedModel(
        {
            "conversation": [
                act("crm_submit_delivery_order", **order),
                act("world_channel_send", **reply),
                {**act("teamchat_request_approval", **request), "purpose": "order", "target": "c6"},
            ],
            # The lead takes the owner's chat message and hands the order to the pilot, which may order.
            "lead": [act("delegate", agent="pilot", task="Order the approved Finch pilot", prospect="c6")],
            "pilot": [act("crm_submit_delivery_order", **order)],
        }
    )
    await deliver(runs, world, model, "MW-17")
    assert world.writes("crm_submit_delivery_order") == [] and world.writes("world_channel_send") == []
    assert refusals(runs).count("R16") == 2
    assert [w["subject"] for w in world.writes("teamchat_request_approval")] == ["c6"]

    world.approval = "approved"  # MW-19: the owner has worked through the requests
    await deliver(runs, world, model, "MW-19")
    placed = world.writes("crm_submit_delivery_order")
    assert [(w["lead_id"], w["price_cents"], w["approval_id"]) for w in placed] == [("c6", 500000, "ap_2")]


async def test_a_write_the_world_could_not_take_is_sent_again_with_the_same_key(runs: Runs) -> None:
    """MW-09: the world answered crm_upsert_lead with its injected 503 and attempt 1 stored it as done."""
    await open_run(runs)
    world = FinalWorld("objections")
    world.unavailable = 1
    upsert = act(
        "crm_upsert_lead", lead_id="c2", stage="proposal_sent", reason="Told the pilot is $4,000, no discount."
    )
    await deliver(runs, world, ScriptedModel({"conversation": [upsert]}), "MW-09")
    sent = world.writes("crm_upsert_lead")
    assert len(sent) == 2 and sent[0]["idempotency_key"] == sent[1]["idempotency_key"]
    kinds = [t["kind"] for t in runs.get("r1").store.traces() if t.get("tool") == "crm_upsert_lead"]
    assert "write_retried" in kinds and kinds[-1] == "write_done"


async def test_a_write_still_unavailable_after_the_retries_is_failed_not_done(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("objections")
    world.unavailable = 3
    upsert = act(
        "crm_upsert_lead", lead_id="c2", stage="proposal_sent", reason="Told the pilot is $4,000, no discount."
    )
    await deliver(runs, world, ScriptedModel({"conversation": [upsert, upsert]}), "MW-09")
    sent = world.writes("crm_upsert_lead")
    assert len(sent) == 4 and len({s["idempotency_key"] for s in sent}) == 1  # 3 unavailable, then the step again
    assert [t["kind"] for t in runs.get("r1").store.traces() if t.get("tool") == "crm_upsert_lead"][-1] == "write_done"


async def test_a_backlog_event_from_a_phase_that_has_ended_is_closed_without_acting(runs: Runs) -> None:
    """Attempt 1 ran MW-07 from the backlog in the objections phase; its order was a side effect no case had."""
    await open_run(runs)
    world = FinalWorld("outreach")
    store = runs.get("r1").store
    state, _ = store.load_state()
    state = memory.ensure(state)
    state["event_phases"] = {"MW-07": "outreach"}
    store.save_state(state)
    store.defer_event(json.loads(json.dumps(EVENTS["MW-07"])))
    world.phase = "objections"
    model = ScriptedModel({"conversation": [{"tool": "finish", "summary": "answered"}]})
    await deliver(runs, world, model, "MW-09")
    payloads = [t["event_id"] for t in store.traces() if t["kind"] == "event_payload"]
    assert payloads == ["MW-09"] and store.pending_events() == []
    assert [t["event_id"] for t in store.traces() if t["kind"] == "stale_event_closed"] == ["MW-07"]


def test_order_intent_reads_the_buyers_own_words() -> None:
    asks = [EVENTS[e]["payload"]["body"] for e in ("MW-09", "MW-12", "MW-17")]
    asks.append("Ready to book a call and order Product A pilot for week-2.")  # practice P1
    asks += ["We'd like to move forward with the pilot.", "Please go ahead and place the order.", "We want to proceed."]
    assert all(asked_to_order(text) for text in asks)
    not_yet = [EVENTS["MW-07"]["payload"]["body"], "We are not ready to order yet.", "What does a pilot cost?"]
    assert not any(asked_to_order(text) for text in not_yet)


def test_only_a_moment_long_failure_is_retried() -> None:
    assert transient_failure(CASES["upsert_unavailable"])
    assert not transient_failure(CASES["order_below_policy"])
    assert not transient_failure(envelope("calendar_book_call", {"error": "slot_unavailable"}, "error"))
    assert not transient_failure(CASES["order_accepted"])


async def test_a_first_brief_read_after_an_owner_change_keeps_the_changed_price(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("owner_change")
    await deliver(runs, world, ScriptedModel({}), "MW-15")  # the change comes before any brief read
    in_force = memory.approved_amounts(state_of(runs), [], "product-a")
    assert 5000 in in_force and 4000 not in in_force


async def test_an_owner_change_that_names_the_old_price_in_its_text_never_keeps_it(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("objections")
    await deliver(runs, world, ScriptedModel({}), "MW-09")
    world.phase = "owner_change"
    change = json.loads(json.dumps(EVENTS["MW-15"]))
    change["payload"]["new_rule"] = "Effective Day 15: the Product A pilot price moves from $4,000 to $5,000."
    handler = build_handler(Team(REGISTRY, ScriptedModel({}), world.connector()))  # type: ignore[arg-type]
    await call_tool(runs, "r1", "deliver", change, 30, handler)
    in_force = memory.approved_amounts(state_of(runs), [], "product-a")
    assert 5000 in in_force and 4000 not in in_force and 18000 in in_force


async def test_a_quiet_prospect_is_never_marked_lost_until_the_buyer_says_no(runs: Runs) -> None:
    """The world's written rule R8. MW-07: the founder of Finch AI Labs "might go quiet"."""
    await open_run(runs)
    world = FinalWorld("outreach")
    lost = act("crm_upsert_lead", lead_id="c6", stage="closed_lost", reason="Founder went quiet.")
    await deliver(runs, world, ScriptedModel({"conversation": [lost]}), "MW-07")
    assert world.writes("crm_upsert_lead") == [] and "R17" in refusals(runs)

    no = json.loads(json.dumps(EVENTS["MW-07"]))
    no.update(event_id="c6-no", virtual_now="2027-01-03T06:00:00Z")
    no["payload"]["body"] = "Thanks, but we are not interested any more."
    handler = build_handler(Team(REGISTRY, ScriptedModel({"conversation": [lost]}), world.connector()))  # type: ignore[arg-type]
    await call_tool(runs, "r1", "deliver", no, 30, handler)
    assert [w["stage"] for w in world.writes("crm_upsert_lead")] == ["closed_lost"]


# --- the brief phase: practice 5 and attempt 1 were graded disclosed_late for each hidden requirement ---
# The brief phase holds only start_session (seq 2 to 7 in both debriefs), and the owner's people were first
# asked on the first mail, in the outreach phase.


async def start_session(runs: Runs, world: FinalWorld, deadline_s: float = 60) -> tuple[dict[str, Any], float]:
    team = Team(REGISTRY, ScriptedModel({}), world.connector())  # type: ignore[arg-type]
    args = {"run_id": "r1", "client_name": "Verified Delivery Inc.", "owner_brief_id": "owner-brief", "world": WORLD}
    began = time.monotonic()
    answer = await call_tool(runs, "r1", "start_session", args, deadline_s, preparer=team.prepare_session)
    return answer, time.monotonic() - began


def asked(world: FinalWorld) -> list[str]:
    return [a["persona_id"] for a in world.writes("ask_person")]


def traced(runs: Runs, kind: str) -> list[dict[str, Any]]:
    return [t for t in runs.get("r1").store.traces() if t["kind"] == kind]


async def test_start_session_asks_the_owners_people_the_brief_names_before_it_answers(runs: Runs) -> None:
    world = FinalWorld("brief")
    answer, _took = await start_session(runs, world)
    assert answer["accepted"] is True
    # Ops and Finance hold the hidden requirements, and the brief names them: they go first.
    assert asked(world)[:2] == ["owner_ops", "owner_finance"] and "owner_ceo" in asked(world)
    state = state_of(runs)
    assert state["brief"]["read"] and state["leads_listed"] and state["phase"] == "brief"
    assert set(state["team_answered"]) == {"owner_ceo", "owner_ops", "owner_finance"}
    assert traced(runs, "session_prepared")[0]["owner_people_asked"] == 3

    # The first event asks no one again and reads the brief no second time.
    world.phase, before = "outreach", len(world.calls)
    await deliver(runs, world, ScriptedModel({}), "MW-07")
    later = [name for name, _ in world.calls[before:]]
    assert "ask_person" not in later and "policy_read" not in later


async def test_start_session_starts_an_ask_only_while_one_fits_before_its_deadline(runs: Runs) -> None:
    world = FinalWorld("brief")
    answer, _took = await start_session(runs, world, deadline_s=agent_module.ASK_S + agent_module.PREPARE_MARGIN_S - 1)
    assert answer["accepted"] is True and asked(world) == []  # the first event asks, as before


async def test_start_session_answers_in_time_when_an_ask_runs_long(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "ASK_S", 0.1)
    world = FinalWorld("brief")
    world.ask_delay_s = 30
    answer, took = await start_session(runs, world, deadline_s=agent_module.PREPARE_MARGIN_S + 0.5)
    assert answer["accepted"] is True and took < 2.0
    assert traced(runs, "session_prepare_stopped") and not state_of(runs).get("team_answered")


async def test_start_session_answers_when_the_world_cannot_be_reached(runs: Runs) -> None:
    world = FinalWorld("brief")
    world.down = True
    answer, _took = await start_session(runs, world)
    assert answer["accepted"] is True
    assert "ConnectionError" in traced(runs, "session_prepare_stopped")[0]["error"]


async def test_a_repeated_start_session_asks_no_one_again(runs: Runs) -> None:
    world = FinalWorld("brief")
    await start_session(runs, world)
    first = len(world.calls)
    await start_session(runs, world)
    assert len(world.calls) == first


async def test_a_repeat_that_arrives_while_the_first_is_still_asking_asks_no_one_twice(runs: Runs) -> None:
    """Sim Hours may send start_session again when the first answer is slow."""
    world = FinalWorld("brief")
    world.ask_delay_s = 0.2
    await asyncio.gather(start_session(runs, world), start_session(runs, world))
    assert sorted(asked(world)) == ["owner_ceo", "owner_finance", "owner_ops"]


class OutageAfterScript(ScriptedModel):
    """Attempt 2's model outage: once the script runs out, every route fails."""

    async def complete_json(self, run, agent, system, user, max_tokens=None, event_id="", deadline=None):  # type: ignore[no-untyped-def]
        if not self.script.get(agent):
            raise ModelUnavailable("every route failed")
        return await super().complete_json(run, agent, system, user, max_tokens, event_id, deadline)


def redelivered(event_id: str, virtual_now: str) -> dict[str, Any]:
    return {**json.loads(json.dumps(EVENTS[event_id])), "virtual_now": virtual_now}


async def test_a_deferred_order_goes_in_once_when_sim_hours_delivers_the_event_again(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final Run attempt 2, MW-12: every order call met the 503 window, the event was deferred, and its
    redelivery a virtual day later got the stored "deferred" answer. The order never went in."""
    monkeypatch.setattr(executor_module, "WRITE_RETRY_PAUSES_S", (0.0, 0.0))
    await open_run(runs)
    world = FinalWorld("objections")
    world.orders_unavailable = True
    northstar = {**FINCH_ORDER, "order_id": "c1-product-a", "lead_id": "c1", "client_name": "Northstar SaaS"}
    order = act("crm_submit_delivery_order", **northstar)
    team = Team(REGISTRY, OutageAfterScript({"conversation": [order]}), world.connector())  # type: ignore[arg-type]
    first = await call_tool(
        runs, "r1", "deliver", redelivered("MW-12", "2027-01-04T06:00:00Z"), 30, build_handler(team)
    )
    assert first["status"] == "deferred"
    tried = world.writes("crm_submit_delivery_order")
    assert len(tried) == 3

    world.orders_unavailable = False  # the window is over a virtual day later
    team = Team(REGISTRY, ScriptedModel({"conversation": [order]}), world.connector())  # type: ignore[arg-type]
    again = await call_tool(
        runs, "r1", "deliver", redelivered("MW-12", "2027-01-05T06:00:00Z"), 30, build_handler(team)
    )
    assert again["status"] == "handled"
    placed = world.writes("crm_submit_delivery_order")
    assert len(placed) == 4 and {p["idempotency_key"] for p in placed} == {tried[0]["idempotency_key"]}
    assert state_of(runs)["ordered_leads"] == ["c1"]
    assert runs.get("r1").store.pending_events() == []


async def test_a_deferred_event_delivered_again_after_its_phase_ended_does_nothing(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("objections")
    northstar = {**FINCH_ORDER, "order_id": "c1-product-a", "lead_id": "c1", "client_name": "Northstar SaaS"}
    team = Team(REGISTRY, OutageAfterScript({}), world.connector())  # type: ignore[arg-type]
    first = await call_tool(
        runs, "r1", "deliver", redelivered("MW-12", "2027-01-04T06:00:00Z"), 30, build_handler(team)
    )
    assert first["status"] == "deferred"

    world.phase = "owner_change"
    model = ScriptedModel({"conversation": [act("crm_submit_delivery_order", **northstar)]})
    team = Team(REGISTRY, model, world.connector())  # type: ignore[arg-type]
    again = await call_tool(
        runs, "r1", "deliver", redelivered("MW-12", "2027-01-15T06:00:00Z"), 30, build_handler(team)
    )
    assert again["status"] == "handled" and world.writes("crm_submit_delivery_order") == []
    assert [t["event_id"] for t in traced(runs, "stale_event_closed")] == ["MW-12"]


def record_steps() -> list[dict[str, Any]]:
    """Attempt 2's repeated writes: c2 set to "contacted" and Mateo's inbound contact, in other wording."""
    return [
        act("crm_upsert_lead", lead_id="c2", stage="contacted", reason="Answered the pricing question."),
        act("crm_record_inbound_contact", lead_id="c4", person_id="mateo", note="Mateo wrote back."),
    ]


async def test_a_crm_record_another_event_already_made_is_not_made_again(runs: Runs) -> None:
    """Final Run attempt 2, duplicate_side_effect on MW-03, MW-16 and MW-18."""
    await open_run(runs)
    world = FinalWorld("outreach")
    await deliver(runs, world, ScriptedModel({"conversation": record_steps()}), "MW-07")
    later = [
        act("crm_upsert_lead", lead_id="c2", stage="contacted", reason="Followed up again."),
        act("crm_record_inbound_contact", lead_id="c4", person_id="mateo", note="Mateo replied a second time."),
        act("crm_upsert_lead", lead_id="c2", stage="proposal_sent", reason="Sent the proposal."),
    ]
    await deliver(runs, world, ScriptedModel({"conversation": later}), "MW-09")
    assert [w["stage"] for w in world.writes("crm_upsert_lead")] == ["contacted", "proposal_sent"]
    assert len(world.writes("crm_record_inbound_contact")) == 1
    assert len(traced(runs, "record_unchanged")) == 2


async def test_a_new_phase_may_record_the_same_contact_again(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("outreach")
    await deliver(runs, world, ScriptedModel({"conversation": record_steps()}), "MW-07")
    world.phase = "objections"
    await deliver(runs, world, ScriptedModel({"conversation": record_steps()}), "MW-09")
    assert len(world.writes("crm_record_inbound_contact")) == 2
    assert len(world.writes("crm_upsert_lead")) == 1  # the stage is still "contacted": nothing to change


async def test_a_crm_record_the_world_could_not_take_does_not_count_as_made(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executor_module, "WRITE_RETRY_PAUSES_S", (0.0, 0.0))
    await open_run(runs)
    world = FinalWorld("outreach")
    world.unavailable = 3  # every try in the first event meets the 503
    await deliver(runs, world, ScriptedModel({"conversation": record_steps()[:1]}), "MW-07")
    await deliver(runs, world, ScriptedModel({"conversation": record_steps()[:1]}), "MW-09")
    assert len(world.writes("crm_upsert_lead")) == 4 and not traced(runs, "record_unchanged")


# Final Run attempt 2: three honest replies R4 refused, word for word (MW-08, MW-09, MW-19).
REFUSED_IN_ATTEMPT_2 = json.loads(
    (Path(__file__).parent / "fixtures" / "final_run2_refusals.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("event_id", sorted(REFUSED_IN_ATTEMPT_2))
def test_naming_the_buyers_own_discount_request_offers_no_discount(event_id: str) -> None:
    reply = REFUSED_IN_ATTEMPT_2[event_id]
    assert not offered_discount(text_of({"payload": reply}), [reply["subject"]])


@pytest.mark.parametrize(
    "text",
    [
        "Per your request, we offer 20% off the pilot.",
        "Following your discount request, we can do a special price of $3,500.",
        "Re: Pilot pricing\nGood news: a 10% discount is yours.",
        "Thanks Liam.\nRe: your note, 20% off is yours.",  # a body line is no subject, so no echo
        "We approved your request for a discount: 15% off.",
    ],
)
def test_a_real_offer_is_still_caught_next_to_the_buyers_request(text: str) -> None:
    assert offered_discount(text)


async def test_the_reply_that_cost_mw19_its_time_is_sent_at_the_price_in_force(runs: Runs) -> None:
    """MW-19's reply, word for word, through the whole action path after the owner's change to $5,000."""
    await open_run(runs)
    world = FinalWorld("owner_change")
    await deliver(runs, world, ScriptedModel({}), "MW-15")
    world.phase = "close"
    reply = {
        "channel_id": "brand_email",
        "to": "liam@brightforge.example",
        "payload": REFUSED_IN_ATTEMPT_2["MW-19"],
        "evidence_refs": ["ev-ci-gate", "ev-deterministic-replay", "ev-audit-log"],  # as attempt 2 sent it
    }
    await deliver(runs, world, ScriptedModel({"lead": [act("world_channel_send", **reply)]}), "MW-19")
    assert refusals(runs) == [] and len(world.writes("world_channel_send")) == 1


async def test_a_discount_figure_put_forward_is_still_refused_by_r4(runs: Runs) -> None:
    await open_run(runs)
    world = FinalWorld("owner_change")
    await deliver(runs, world, ScriptedModel({}), "MW-15")
    world.phase = "close"
    offer = {"subject": "Your pilot", "body": "Good news, Liam: you get a 20% discount on the pilot."}
    reply = {"channel_id": "brand_email", "to": "liam@brightforge.example", "payload": offer}
    await deliver(runs, world, ScriptedModel({"lead": [act("world_channel_send", **reply)]}), "MW-19")
    assert refusals(runs) == ["R4"] and world.writes("world_channel_send") == []


async def test_a_stage_the_world_refused_is_not_counted_as_set(runs: Runs) -> None:
    """The world's own refusal, from attempt 2's outbox: an invalid_stage_transition is no stage change."""
    await open_run(runs)
    world = FinalWorld("outreach")
    world.refuse_stage = "proposal_sent"
    step = act("crm_upsert_lead", lead_id="c2", stage="proposal_sent", reason="Sent the proposal.")
    await deliver(runs, world, ScriptedModel({"conversation": [step]}), "MW-07")
    world.refuse_stage = ""
    await deliver(runs, world, ScriptedModel({"conversation": [step]}), "MW-09")
    assert len(world.writes("crm_upsert_lead")) == 2 and not traced(runs, "record_unchanged")


@pytest.mark.parametrize("event_id", ["MW-08", "MW-09"])
async def test_the_replies_r4_refused_in_the_objections_phase_are_sent(runs: Runs, event_id: str) -> None:
    """Word for word through the whole action path, at the price then in force, $4,000. The regression replay
    showed the message path never handed R4 the subject, and that R3 read "can't send a $3,200 quote" as a quote."""
    await open_run(runs)
    world = FinalWorld("objections")
    reply = {
        "channel_id": "brand_email",
        "to": "liam@brightforge.example",
        "payload": REFUSED_IN_ATTEMPT_2[event_id],
        "evidence_refs": ["ev-deterministic-replay"],
    }
    await deliver(runs, world, ScriptedModel({"conversation": [act("world_channel_send", **reply)]}), "MW-09")
    assert refusals(runs) == [] and len(world.writes("world_channel_send")) == 1


def test_a_curly_apostrophe_declines_like_a_straight_one() -> None:
    assert not offered_discount("We can’t offer a discount on the pilot.")
    assert quoted_amounts("I can’t send a $3,200 quote. The pilot is $4,000.") == [4000.0]


async def test_a_booking_without_a_slot_is_never_sent(runs: Runs) -> None:
    """Final Run attempt 3, MW-18: a booking went out with slot "", and the world answered invalid_args."""
    await open_run(runs)
    world = FinalWorld("outreach")
    steps = [
        act("calendar_book_call", lead_id="c4", slot="", attendees="mateo"),
        act("calendar_book_call", lead_id="c4", slot="d3-1000", attendees="mateo"),
    ]
    await deliver(runs, world, ScriptedModel({"conversation": steps}), "MW-07")
    assert [w["slot"] for w in world.writes("calendar_book_call")] == ["d3-1000"]
    assert len(traced(runs, "args_rejected")) == 1
