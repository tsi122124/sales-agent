"""Replays of Final Run attempt 1 (2026-12-26) on its real data, saved in tests/fixtures/final_run1.json:
the world's three owner-side people and its owner brief. On the first event code asked all three at once.
Two answers ran past the read timeout, the world session ended, and nobody counted as asked."""

import json
from pathlib import Path
from typing import Any

from sales_agent.contract import Runs
from sales_agent.mcp_util import ToolCallError
from tests.fakes import ScriptedModel
from tests.test_real_world import RUN1, deliver, open_run, runs, state_of
from tests.test_real_world_run2 import event
from tests.test_real_world_run3 import PEOPLE, Run3World

FINAL = json.loads((Path(__file__).parent / "fixtures" / "final_run1.json").read_text(encoding="utf-8"))
__all__ = ["runs"]  # the fixture, shared with test_real_world


class FinalTeamWorld(Run3World):
    """Run 3's world with the Final Run's owner-side people and owner brief. fail_first names people whose
    first question fails, the way the world's slow answers failed in attempt 1."""

    def __init__(self, fail_first: set[str] | None = None) -> None:
        super().__init__()
        self.fail_first = set(fail_first or ())

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "view":
            self.calls.append((name, args))
            people = [p for p in PEOPLE if not p["id"].startswith("p_")] + FINAL["team"]
            return {"ok": True, "data": {"run": self.run_block, "personas": json.loads(json.dumps(people))}}
        if name == "policy_read" and args.get("page_id") == "owner-brief":
            self.calls.append((name, args))
            page = json.loads(json.dumps(RUN1["pages"]["owner-brief"]))
            page["page"]["text"] = FINAL["owner_brief"].split("] ", 1)[-1].split("\n", 1)[-1]
            return {"ok": True, "data": {"status": "ok", "replayed": False, "response": page}}
        if name == "ask_person" and args["persona_id"] in self.fail_first:
            self.calls.append((name, args))
            self.fail_first.discard(args["persona_id"])
            raise ToolCallError('{"ok": false, "error": {"code": "timeout", "message": "no answer in time"}}')
        if name == "ask_person":
            self.calls.append((name, args))
            return {"ok": True, "data": {"persona_id": args["persona_id"], "reply": f"{args['persona_id']} answer."}}
        return await super().call(name, args)


def asked(world: FinalTeamWorld) -> list[str]:
    return [a["persona_id"] for a in world.writes("ask_person")]


async def test_one_owner_side_person_per_event_the_ones_the_brief_names_first(runs: Runs) -> None:
    await open_run(runs)
    world = FinalTeamWorld()
    for event_id in ("p3-airgap", "p2-optout", "p-tick", "p1-mail"):
        await deliver(runs, world, ScriptedModel({}), event(event_id))
    assert asked(world) == ["owner_ops", "owner_finance", "owner_ceo"]  # one each, never twice
    notes = " ".join(n["text"] for n in state_of(runs)["owner"]["notes"])
    assert all(f"{pid} answer." in notes for pid in asked(world))
    question = world.writes("ask_person")[0]["question"]
    assert "blackout windows" in question and "discount" in question  # its own question and the owner's


async def test_a_person_whose_answer_failed_is_asked_again_on_the_next_event(runs: Runs) -> None:
    await open_run(runs)
    world = FinalTeamWorld(fail_first={"owner_ops"})
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    assert state_of(runs)["team_answered"] == []
    await deliver(runs, world, ScriptedModel({}), event("p2-optout"))
    assert asked(world) == ["owner_ops", "owner_ops"]
    assert state_of(runs)["team_answered"] == ["owner_ops"]


async def test_a_person_who_never_answers_is_left_after_two_tries(runs: Runs) -> None:
    await open_run(runs)
    world = FinalTeamWorld(fail_first={"owner_ops"})
    world.fail_first = {"owner_ops"}
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    world.fail_first = {"owner_ops"}
    await deliver(runs, world, ScriptedModel({}), event("p2-optout"))
    await deliver(runs, world, ScriptedModel({}), event("p-tick"))
    assert asked(world) == ["owner_ops", "owner_ops", "owner_finance"]


# --- the policy faults attempt 1 showed. Its refused texts were not logged (they are now), so these
# messages are written for the tests from what the model said it was sending.


def decide_send(body: str, state: dict[str, Any] | None = None) -> Any:
    from sales_agent import memory
    from sales_agent.policy import Action, decide
    from sales_agent.world import ToolInfo, classify
    from tests.test_real_world import REGISTRY, TOOLS

    state = state or memory.empty_state()
    state["brief"].update(read=True, stale=False)
    # The Final Run's owner brief prices, as code loaded them in attempt 1 (its brief_read trace).
    memory.set_prices(state, [4000.0, 18000.0], "product-a", "Owner Brief", None)
    memory.set_prices(state, [400.0, 600.0], "product-b", "Owner Brief", None)
    state["channels"] = {"c2_f_email": "c2_founder"}
    schema = TOOLS["world_channel_send"]["schema"]
    tool = ToolInfo("world_channel_send", "", schema, classify("world_channel_send", schema))
    args = {"channel_id": "c2_f_email", "format": "text", "payload": {"body": body}}
    return decide(Action(tool, args, "conversation"), state, REGISTRY, False)


def test_a_reply_that_declines_or_defers_a_discount_is_not_held_back() -> None:
    for body in [
        "The pilot price is $4,000. Your discount request is with the owner for review.",
        "The owner denied the 20% discount, so the pilot price stays $4,000.",
        "I can't offer a discount: the price in force is $4,000, not $3,200.",
    ]:
        assert decide_send(body).rule not in ("R3", "R4"), body


def test_a_reply_that_offers_a_discount_or_another_price_still_waits_for_the_owner() -> None:
    assert decide_send("Good news: we can do 20% off, so $3,200 for the pilot.").rule in ("R3", "R4")
    assert decide_send("Happy to give you a 20% discount.").rule == "R4"
    assert decide_send("The pilot is $3,200 if you sign today.").rule == "R3"


def test_a_made_up_channel_is_refused_and_the_refusal_names_the_persons_channel() -> None:
    from sales_agent import memory
    from sales_agent.policy import Action, decide
    from sales_agent.world import ToolInfo, classify
    from tests.test_real_world import REGISTRY, TOOLS

    state = memory.empty_state()
    state["channels"] = {"c2_f_email": "c2_founder", "brand_email": ""}
    state["channel_details"] = {"c2_f_email": {"kind": "comms/email", "handle": "liam@brightforge.example"}}
    schema = TOOLS["world_channel_send"]["schema"]
    tool = ToolInfo("world_channel_send", "", schema, classify("world_channel_send", schema))
    args = {"channel_id": "email", "to": "liam@brightforge.example", "payload": {"body": "Hello."}}
    decision = decide(Action(tool, args, "conversation"), state, REGISTRY, False)
    assert decision.tier == "deny" and "c2_f_email" in decision.reason


async def test_the_new_event_is_handled_before_the_backlog(runs: Runs) -> None:
    """Attempt 1 worked the backlog first, so one slow event made every later one late."""
    await open_run(runs)
    world = FinalTeamWorld()
    runs.get("r1").store.defer_event(event("p3-airgap"))  # a deferred event waiting in the backlog
    answer = await deliver(runs, world, ScriptedModel({}), event("p2-optout"))
    assert answer["status"] == "handled"
    order = [t["event_id"] for t in runs.get("r1").store.traces() if t["kind"] == "event_payload"]
    assert order == ["p2-optout", "p3-airgap"]
    assert runs.get("r1").store.pending_events() == []  # time was left, so the backlog was finished too
