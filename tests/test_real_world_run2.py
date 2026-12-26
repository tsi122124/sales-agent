"""Replays of practice run 2 (2026-12-26) on its real data: the five event payloads exactly as the world
delivered them, its channel list and its people, saved in tests/fixtures/practice_run2.json. Each test
pins one fault run 2 found."""

import json
from pathlib import Path
from typing import Any

from sales_agent.contract import Runs
from tests.fakes import ScriptedModel
from tests.test_real_world import RealWorld, act, deliver, open_run, runs, state_of

RUN2 = json.loads((Path(__file__).parent / "fixtures" / "practice_run2.json").read_text(encoding="utf-8"))
__all__ = ["runs"]  # the fixture, shared with test_real_world


def event(event_id: str, at: str = "2026-12-23T09:00:00Z") -> dict[str, Any]:
    real = RUN2["events"][event_id]
    return {"event_id": event_id, "kind": real["kind"], "virtual_now": at, "payload": real["payload"]}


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


async def test_the_pilot_order_waits_until_the_owners_person_was_asked(runs: Runs) -> None:
    await open_run(runs)
    world = Run2World()
    order = act(
        "crm_submit_delivery_order",
        order_id="p1-product-a",
        lead_id="p1",
        product_id="product-a",
        client_name="Solis Analytics",
        request_text="Product A pilot, standard scope.",
        start_week="week-2",
        price_cents=400000,
    )
    ask_buyer = act("ask_person", **RUN2["ask_person"]["args"])
    ask_owner = act("ask_person", persona_id="p_owner", question="Can we start the Product A pilot in week 2?")
    model = ScriptedModel({"conversation": [ask_buyer, order, ask_owner, order]})
    await deliver(runs, world, model, event("p1-mail"))
    names = world.names()
    assert len(world.writes("crm_submit_delivery_order")) == 1
    assert names.index("crm_submit_delivery_order") > max(i for i, n in enumerate(names) if n == "ask_person")
    rules = [t.get("rule") for t in runs.get("r1").store.traces() if t["kind"] == "policy"]
    assert "R10" in rules
