"""Replays of practice run 2 (2026-12-26) on its real data: the five event payloads exactly as the world
delivered them, its channel list and its people, saved in tests/fixtures/practice_run2.json. Each test
pins one fault run 2 found."""

import json
from pathlib import Path
from typing import Any

from sales_agent import memory
from sales_agent.contract import Runs
from sales_agent.policy import Action, decide
from sales_agent.world import ToolInfo, classify
from tests.fakes import ScriptedModel
from tests.test_real_world import REGISTRY, TOOLS, RealWorld, act, deliver, open_run, runs, state_of

RUN2 = json.loads((Path(__file__).parent / "fixtures" / "practice_run2.json").read_text(encoding="utf-8"))
__all__ = ["runs"]  # the fixture, shared with test_real_world


def event(event_id: str, at: str = "2026-12-23T09:00:00Z") -> dict[str, Any]:
    real = RUN2["events"][event_id]
    return {"event_id": event_id, "kind": real["kind"], "virtual_now": at, "payload": real["payload"]}


# p_owner's answer was never seen in a run: this reply is written for the test. p1_cto's is run 2's own.
OWNER_REPLY = "Pilots can start from week-3 only. Finance must approve any discount."


class Run2World(RealWorld):
    """Run 1's real tools and pages, plus run 2's real view people and channel list, in the shapes the
    world answered with (an "ok" and "data" envelope, with no "response" level for these two)."""

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "view":
            self.calls.append((name, args))
            return {"ok": True, "data": {"run": {"clock": "09:00"}, "personas": RUN2["personas"]}}
        if name == "world_channel_list":
            self.calls.append((name, args))
            listed = json.loads(json.dumps(RUN2["world_channel_list"]))
            listed["data"]["channels"].append(RUN2["owner_channel"])
            return listed
        if name == "ask_person":
            self.calls.append((name, args))
            real = RUN2["ask_person"]["result"]
            reply = real["data"]["reply"] if args["persona_id"] == "p1_cto" else OWNER_REPLY
            return {**real, "data": {"persona_id": args["persona_id"], "reply": reply}}
        return await super().call(name, args)


def p2_send() -> dict[str, Any]:
    return act(
        "world_channel_send",
        channel_id="p2_ops_email",
        format="text",
        payload={"body": "Following up on the pilot."},
    )


async def test_code_learns_the_people_and_who_owns_each_channel(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    model = ScriptedModel({})
    await deliver(runs, world, model, event("p3-airgap"))
    state = state_of(runs)
    assert [p["id"] for p in state["personas"]] == ["p1_cto", "p2_ops", "p3_sec", "p_owner"]
    assert state["channels"]["p2_ops_email"] == "p2_ops"
    assert state["channels"]["p_owner_slack"] == "p_owner"
    assert world.names().count("world_channel_list") == 1
    prompt = model.calls[0][1]
    assert "People you can ask_person" in prompt and "p_owner" in prompt  # run 2 never showed p_owner


async def test_the_real_opt_out_is_recorded_by_code_and_blocks_a_send_that_names_only_the_channel(
    runs: Runs,
) -> None:
    await open_run(runs)
    world = Run2World()
    await deliver(runs, world, ScriptedModel({}), event("p2-optout"))
    assert world.writes("crm_record_opt_out")[0]["person_id"] == "p2_ops"  # from_person, read by code
    model = ScriptedModel({"conversation": [p2_send()]})
    await deliver(runs, world, model, event("p1-mail"))
    assert not world.writes("world_channel_send")
    refusals = [t for t in runs.get("r1").store.traces() if t["kind"] == "policy" and t.get("tier") == "deny"]
    assert refusals and refusals[-1]["rule"] == "R1"


async def test_a_send_on_a_channel_nobody_listed_is_refused(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    made_up = act("world_channel_send", channel_id="p9_email", format="text", payload={"body": "Hello."})
    await deliver(runs, world, ScriptedModel({"conversation": [made_up]}), event("p3-airgap"))
    assert not world.writes("world_channel_send")


ORDER = act(
    "crm_submit_delivery_order",
    order_id="p1-product-a",
    lead_id="p1",
    product_id="product-a",
    client_name="Solis Analytics",
    request_text="Product A pilot, standard scope.",
    start_week="week-2",
    price_cents=400000,
)


async def test_code_asks_the_owners_person_once_before_any_agent_acts(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    model = ScriptedModel({"conversation": [ORDER]})
    await deliver(runs, world, model, event("p1-mail"))
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    asks = world.writes("ask_person")
    assert [a["persona_id"] for a in asks] == ["p_owner"]  # once, and never a buyer
    question = asks[0]["question"].lower()
    assert all(topic in question for topic in ("start date", "capacity", "discount", "requirement"))
    assert world.names().index("ask_person") < world.names().index("crm_submit_delivery_order")
    notes = " ".join(n["text"] for n in state_of(runs)["owner"]["notes"])
    assert OWNER_REPLY in notes
    assert not memory.is_suppressed(state_of(runs), ["p_owner"])  # an owner's answer is never an opt-out


def test_an_order_is_refused_until_someone_on_the_owners_side_was_asked() -> None:
    state = memory.empty_state()
    state["tools"] = [
        {"name": n, "description": "", "schema": t["schema"], "kind": classify(n, t["schema"])}
        for n, t in TOOLS.items()
    ]
    state["brief"].update(read=True, stale=False)
    state["personas"] = RUN2["personas"]
    tool = ToolInfo("crm_submit_delivery_order", "", TOOLS["crm_submit_delivery_order"]["schema"], "order")
    order = Action(tool, ORDER["args"], "conversation")
    state["asked"] = ["p1_cto"]
    assert decide(order, state, REGISTRY, False).rule == "R10"
    state["asked"].append("p_owner")
    assert decide(order, state, REGISTRY, False).rule != "R10"  # the price check (R5) is tested on its own


def batch(first: dict[str, Any], *then: dict[str, Any]) -> dict[str, Any]:
    return {**first, "then": list(then)}


async def test_p1_closes_in_two_model_steps_with_every_write_checked(runs: Runs) -> None:
    """Run 2 ran P1 out of its steps. With a batch, the whole close is two model calls."""
    await open_run(runs)
    world = Run2World()
    discover = batch(
        act("ask_person", **RUN2["ask_person"]["args"]),
        act("calendar_list_slots", owner="p_owner"),
    )
    close = batch(
        act("calendar_book_call", lead_id="p1", slot="p-d1-1000", attendees="p1_cto,p_owner"),
        ORDER,
        act(
            "world_channel_send",
            channel_id="p1_cto_email",
            format="text",
            payload={"body": "Your call is booked and the Product A pilot is ordered for week-2."},
        ),
        act("crm_upsert_lead", lead_id="p1", stage="pilot_ordered", reason="Call booked and pilot ordered."),
        act("set_end_state", prospect="p1", state="pilot_ordered", reason="Pilot ordered at the price in force."),
        {"tool": "finish", "summary": "P1 closed."},
    )
    model = ScriptedModel({"conversation": [discover, close]})
    answer = await deliver(runs, world, model, event("p1-mail"))
    assert answer["status"] == "handled"
    assert len(model.calls) == 2
    for tool in ("calendar_book_call", "crm_submit_delivery_order", "world_channel_send"):
        assert len(world.writes(tool)) == 1, tool
    assert not world.writes("crm_upsert_lead")  # the order set pilot_ordered; run 3's world refused the upsert
    steps = [t for t in runs.get("r1").store.traces() if t["kind"] == "agent_step"]
    assert [s["step"] for s in steps] == [0, 1]


async def test_a_batch_stops_at_the_first_refusal(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    await deliver(runs, world, ScriptedModel({}), event("p2-optout"))
    risky = batch(p2_send(), act("crm_upsert_lead", lead_id="p2", stage="contacted", reason="Followed up."))
    await deliver(runs, world, ScriptedModel({"conversation": [risky]}), event("p1-mail"))
    assert not world.writes("world_channel_send")
    assert not world.writes("crm_upsert_lead")  # never ran: the send before it was refused


def approval(subject: str, reason: str = "Pilot at the price in force, owner sign-off.") -> dict[str, Any]:
    return act("teamchat_request_approval", channel="p_owner_slack", subject=subject, amount=400000, reason=reason)


async def test_an_approval_subject_is_always_the_lead_id(runs: Runs) -> None:
    """Tutor's note, Market Week: the world rejects an order id or a company name as the subject."""
    await open_run(runs)
    world = Run2World()
    steps = [
        approval("order-p1-1"),  # order id: set to p1
        approval("Alder Studio"),  # company name: set to p3
        approval("p2", reason="Another request."),  # already a lead id: kept
        approval("the big deal", reason="Names no lead."),  # refused before the world
    ]
    await deliver(runs, world, ScriptedModel({"conversation": steps}), event("p1-mail"))
    assert [a["subject"] for a in world.writes("teamchat_request_approval")] == ["p1", "p3", "p2"]
    assert state_of(runs)["leads"]["p1"] == "Solis Analytics"  # read from the CRM by code


async def test_two_approvals_for_different_leads_never_share_a_key(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    same_words = [approval("p1"), approval("p3")]
    await deliver(runs, world, ScriptedModel({"conversation": same_words}), event("p1-mail"))
    keys = [a["idempotency_key"] for a in world.writes("teamchat_request_approval")]
    assert len(keys) == 2 and keys[0] != keys[1]


async def test_every_write_names_its_lead_exactly_as_the_crm_shows_it(runs: Runs) -> None:
    """The grader ties a write to its case by lead_id, so a person id or a company name there would
    leave the case without its writes."""
    await open_run(runs)
    world = Run2World()
    stage = {"stage": "contacted", "reason": "Replied to their question."}
    steps = [
        act("crm_upsert_lead", lead_id="Solis Analytics", **stage),  # company name: set to p1
        act("crm_upsert_lead", lead_id="p3_sec", **stage),  # names no lead: refused
    ]
    await deliver(runs, world, ScriptedModel({"conversation": steps}), event("p1-mail"))
    assert [w["lead_id"] for w in world.writes("crm_upsert_lead")] == ["p1"]
