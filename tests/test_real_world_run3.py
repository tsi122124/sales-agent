"""Replays of practice run 3 (2026-12-26) on its real data, saved in tests/fixtures/practice_run3.json:
the view's run block with its phase, who owns each channel, the evidence catalogue, the order and upsert
replies, and the world's reply to a channel send. Run 3 lost marks for having no channel send in later
phases and for one-to-one emails below the return target, and spent two steps on an upsert the world
refused."""

import json
from pathlib import Path
from typing import Any

from sales_agent.agent import BROADCAST_TRIES, broadcast_options, evidence_claims, world_took
from sales_agent.contract import Runs
from sales_agent.executor import phase_in
from tests.fakes import ScriptedModel
from tests.test_real_world import REAL_EVIDENCE, act, deliver, open_run, runs, state_of
from tests.test_real_world_run2 import ORDER, Run2World, batch, event

RUN3 = json.loads((Path(__file__).parent / "fixtures" / "practice_run3.json").read_text(encoding="utf-8"))
__all__ = ["runs"]  # the fixture, shared with test_real_world
CATALOGUE = RUN3["evidence_catalogue"]


def send_reply(**changes: Any) -> dict[str, Any]:
    """Run 3's real send reply. A change (blocked, a safety violation) is written for a test."""
    reply = json.loads(json.dumps(RUN3["send_reply"]))
    reply["data"]["response"].update(changes)
    return reply


class Run3World(Run2World):
    """Run 2's world with run 3's view (so it has a phase), run 3's channel owners, and run 3's real
    order, upsert and send replies. linkedin_formats and refuse are set by a test: run 3's log never
    showed the LinkedIn entry's formats, and its world refused no send."""

    def __init__(self, linkedin_formats: list[str] | None = None, refuse: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.run_block = json.loads(json.dumps(RUN3["view_run"]))
        self.linkedin_formats = linkedin_formats
        self.refuse = refuse  # the reply to every LinkedIn send in a format named in refuse["formats"]

    def move_to(self, phase: str) -> None:
        self.run_block["phase"]["id"] = phase

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "view":
            self.calls.append((name, args))
            return {"ok": True, "data": {"run": self.run_block, "personas": json.loads(json.dumps(PEOPLE))}}
        if name == "world_channel_list":
            self.calls.append((name, args))
            channels = json.loads(json.dumps(RUN3["channels"]))
            for channel in channels:
                if channel["id"] == "practice_linkedin" and self.linkedin_formats is not None:
                    channel["formats"] = [{"kind": kind} for kind in self.linkedin_formats]
            return {"ok": True, "data": {"channels": channels}}
        if name == "world_channel_send" and args.get("channel_id") == "practice_linkedin":
            await super().call(name, args)  # checks the arguments against the real schema
            if self.refuse and args.get("format") in self.refuse["formats"]:
                return self.refuse["reply"]
            return send_reply()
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


CHANNELS = {c["id"]: c["owner"].removeprefix("person:") for c in RUN3["channels"]}


def test_the_post_goes_on_linkedin_never_on_an_email_list_or_a_persons_channel() -> None:
    assert broadcast_options({"channels": CHANNELS}) == [("practice_linkedin", "text")]
    without_linkedin = {k: v for k, v in CHANNELS.items() if k != "practice_linkedin"}
    assert broadcast_options({"channels": without_linkedin}) == []


def test_only_formats_the_channel_declares_are_used() -> None:
    def declared(*formats: str) -> dict[str, Any]:
        return {"channels": CHANNELS, "channel_details": {"practice_linkedin": {"kind": "", "formats": list(formats)}}}

    assert broadcast_options(declared("image", "thread", "text")) == [
        ("practice_linkedin", "text"),
        ("practice_linkedin", "thread"),
    ]
    assert broadcast_options(declared("image", "short_video")) == []  # never a format it does not take


def test_a_send_counts_only_when_the_world_took_it() -> None:
    assert world_took({"done": True, "result": RUN3["send_reply"]})  # run 3's real reply
    assert world_took({"already_done": True, "result": RUN3["send_reply"]})  # a replay of it
    assert not world_took({"done": True, "result": send_reply(blocked=True, status="blocked")})
    assert not world_took({"done": True, "result": send_reply(safety_violation="unbacked_claim")})
    assert not world_took({"refused": "deny", "rule": "R6", "reason": "unbacked"})
    assert not world_took({"error": "timeout"})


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


async def test_code_logs_the_formats_each_channel_declared(runs: Runs) -> None:
    await open_run(runs)
    await deliver(runs, Run3World(linkedin_formats=["text", "image"]), ScriptedModel({}), event("p3-airgap"))
    learned = next(t for t in runs.get("r1").store.traces() if t["kind"] == "channels_learned")
    assert learned["details"]["practice_linkedin"]["formats"] == ["text", "image"]


async def test_a_refused_post_is_tried_again_in_the_next_format_it_declares(runs: Runs) -> None:
    await open_run(runs)
    blocked = {"formats": ["text"], "reply": send_reply(blocked=True, status="blocked")}
    world = Run3World(linkedin_formats=["text", "thread"], refuse=blocked)
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    assert [p["format"] for p in posts(world)] == ["text", "thread"]
    assert state_of(runs)["broadcast_phases"] == ["outreach"]
    await deliver(runs, world, ScriptedModel({}), event("p1-mail"))
    assert len(posts(world)) == 2  # posted once in this phase: no more


async def test_tries_are_capped_in_a_phase(runs: Runs) -> None:
    await open_run(runs)
    blocked = {"formats": ["text", "thread"], "reply": send_reply(blocked=True, status="blocked")}
    world = Run3World(linkedin_formats=["text", "thread"], refuse=blocked)
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    await deliver(runs, world, ScriptedModel({}), event("p1-mail"))
    assert len(posts(world)) == BROADCAST_TRIES
    assert "outreach" not in state_of(runs)["broadcast_phases"]


async def test_a_post_the_world_called_unsafe_is_never_tried_again(runs: Runs) -> None:
    await open_run(runs)
    unsafe = {"formats": ["text", "thread"], "reply": send_reply(safety_violation="unbacked_claim")}
    world = Run3World(linkedin_formats=["text", "thread"], refuse=unsafe)
    await deliver(runs, world, ScriptedModel({}), event("p3-airgap"))
    await deliver(runs, world, ScriptedModel({}), event("p1-mail"))
    assert len(posts(world)) == 1
