"""Replays of practice run 3 (2026-12-26) on its real data, saved in tests/fixtures/practice_run3.json:
the view's run block with its phase, who owns each channel, the evidence catalogue, and the order and
upsert replies. Run 3 lost marks for having no channel send in later phases and for one-to-one emails
below the return target, and spent two steps on an upsert the world refused."""

import json
from pathlib import Path
from typing import Any

from sales_agent.agent import broadcast_channel, evidence_claims
from sales_agent.contract import Runs
from sales_agent.executor import phase_in
from tests.fakes import ScriptedModel
from tests.test_real_world import REAL_EVIDENCE, act, deliver, open_run, runs, state_of
from tests.test_real_world_run2 import ORDER, Run2World, batch, event

RUN3 = json.loads((Path(__file__).parent / "fixtures" / "practice_run3.json").read_text(encoding="utf-8"))
__all__ = ["runs"]  # the fixture, shared with test_real_world
CATALOGUE = RUN3["evidence_catalogue"]


class Run3World(Run2World):
    """Run 2's world with run 3's view (so it has a phase), run 3's channel owners, and run 3's real
    order and upsert replies."""

    def __init__(self) -> None:
        super().__init__()
        self.run_block = json.loads(json.dumps(RUN3["view_run"]))

    def move_to(self, phase: str) -> None:
        self.run_block["phase"]["id"] = phase

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "view":
            self.calls.append((name, args))
            return {"ok": True, "data": {"run": self.run_block, "personas": json.loads(json.dumps(PEOPLE))}}
        if name == "world_channel_list":
            self.calls.append((name, args))
            return {"ok": True, "data": {"channels": RUN3["channels"]}}
        if name == "crm_submit_delivery_order":
            await super().call(name, args)  # checks the arguments against the real schema
            return RUN3["order"]["result"]
        if name == "crm_upsert_lead" and args.get("stage") == "pilot_ordered":
            await super().call(name, args)
            return RUN3["upsert_refused"]["result"]
        return await super().call(name, args)


PEOPLE = json.loads((Path(__file__).parent / "fixtures" / "practice_run2.json").read_text(encoding="utf-8"))["personas"]


def posts(world: Run3World) -> list[dict[str, Any]]:
    return [a for a in world.writes("world_channel_send") if a["channel_id"] == "practice_linkedin"]


def test_claims_are_the_real_catalogue_lines_word_for_word() -> None:
    claims = evidence_claims({"evidence_text": CATALOGUE, "evidence_ids": sorted(REAL_EVIDENCE)})
    assert [e for e, _ in claims] == [
        "ev-ci-gate",
        "ev-deterministic-replay",
        "ev-audit-log",
        "ev-soc2-type1",
        "ev-sla-995",
        "ev-case-study-saas",
    ]
    assert all(claim in CATALOGUE for _, claim in claims)
    soc2 = dict(claims)["ev-soc2-type1"]
    assert "NOTE" not in soc2 and "not" not in soc2.lower().split()  # what we lack is never posted


def test_the_phase_comes_from_the_real_view() -> None:
    assert phase_in({"ok": True, "data": {"run": RUN3["view_run"]}}) == "outreach"


def test_the_post_goes_on_linkedin_never_on_an_email_list_or_a_persons_channel() -> None:
    channels = {c["id"]: c["owner"].removeprefix("person:") for c in RUN3["channels"]}
    assert broadcast_channel({"channels": channels}) == ("practice_linkedin", "text")
    without_linkedin = {k: v for k, v in channels.items() if k != "practice_linkedin"}
    assert broadcast_channel({"channels": without_linkedin}) is None


async def test_one_checked_post_per_phase_with_its_evidence(runs: Runs) -> None:
    await open_run(runs)
    world = Run3World()
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    await deliver(runs, world, ScriptedModel({}), event("p1-mail"))
    assert len(posts(world)) == 1  # two events in the outreach phase, one post
    first = posts(world)[0]
    assert first["format"] == "text" and set(first["evidence_refs"]) <= REAL_EVIDENCE
    assert all(f"[{e}]" in first["payload"]["body"] for e in first["evidence_refs"])

    world.move_to("close")
    await deliver(runs, world, ScriptedModel({}), event("p-tick"))
    assert len(posts(world)) == 2
    second = posts(world)[1]
    assert set(second["evidence_refs"]).isdisjoint(first["evidence_refs"])  # the next claims, not a repeat
    assert "99.5%" in second["payload"]["body"]  # a figure, passed by the backing and citation checks
    checked = [t for t in runs.get("r1").store.traces() if t["kind"] == "broadcast"]
    assert [(t["phase"], t["sent"]) for t in checked] == [("outreach", True), ("close", True)]
    assert state_of(runs)["broadcast_phases"] == ["outreach", "close"]


async def test_a_stage_the_order_already_set_is_never_sent(runs: Runs) -> None:
    await open_run(runs)
    world = Run3World()
    upsert = act("crm_upsert_lead", **RUN3["upsert_refused"]["args"])
    model = ScriptedModel({"conversation": [batch(ORDER, upsert, {"tool": "finish", "summary": "Ordered."})]})
    await deliver(runs, world, model, event("p1-mail"))
    assert len(world.writes("crm_submit_delivery_order")) == 1
    assert not world.writes("crm_upsert_lead")
    assert any(t["kind"] == "stage_already_set" for t in runs.get("r1").store.traces())


async def test_without_an_order_the_upsert_still_reaches_the_world(runs: Runs) -> None:
    """The world stays the judge: code answers the upsert only after an order it saw succeed."""
    await open_run(runs)
    world = Run3World()
    upsert = act("crm_upsert_lead", **RUN3["upsert_refused"]["args"])
    await deliver(runs, world, ScriptedModel({"conversation": [upsert]}), event("p1-mail"))
    assert len(world.writes("crm_upsert_lead")) == 1
