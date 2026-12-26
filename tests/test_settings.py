"""The owner's settings drive the rules: change registry/owner.yaml and the behaviour changes, with no
code change. Each test loads a copy of the real registry with one setting changed."""

import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from sales_agent import memory, policy
from sales_agent.agent import Team, build_handler
from sales_agent.contract import Runs
from sales_agent.policy import Action, decide
from sales_agent.registry import CODE_CHECKS, REGISTRY_DIR, Registry, RegistryError, load_registry
from sales_agent.relay import call_tool
from sales_agent.world import ToolInfo
from tests.fakes import ScriptedModel
from tests.test_real_world import TOOLS, RealWorld, act, mail, open_run


def registry_with(tmp_path: Path, change) -> Registry:
    root = tmp_path / "registry"
    shutil.copytree(REGISTRY_DIR, root)
    owner = yaml.safe_load((root / "owner.yaml").read_text(encoding="utf-8"))
    change(owner)
    (root / "owner.yaml").write_text(yaml.safe_dump(owner, sort_keys=False), encoding="utf-8")
    return load_registry(root)


def set_rule(rule_id: str, enforced_by: str):
    def change(owner: dict[str, Any]) -> None:
        for rule in owner["rules"]:
            if rule["id"] == rule_id:
                rule["enforced_by"] = enforced_by

    return change


def drop_rule(rule_id: str):
    def change(owner: dict[str, Any]) -> None:
        owner["rules"] = [r for r in owner["rules"] if r["id"] != rule_id]

    return change


def tool(name: str, kind: str) -> ToolInfo:
    return ToolInfo(name, "", TOOLS[name]["schema"], kind)


def read_state() -> dict[str, Any]:
    state = memory.empty_state()
    state["tools"] = [{"name": n, "description": "", "schema": t["schema"], "kind": "read"} for n, t in TOOLS.items()]
    state["tools"].append({"name": "ask_person", "description": "", "schema": {}, "kind": "ask"})
    state["brief"]["read"] = True
    return state


BOOKING = {"lead_id": "p1", "slot": "p-d3-1000", "attendees": "p1_cto"}


def test_a_code_rule_switched_to_prompt_is_no_longer_enforced(tmp_path: Path) -> None:
    state = read_state()
    booking = Action(tool("calendar_book_call", "calendar"), BOOKING, "conversation")
    assert decide(booking, state, load_registry(), False).rule == "R10"
    relaxed = registry_with(tmp_path, set_rule("R10", "prompt"))
    assert decide(booking, state, relaxed, False).may_proceed
    assert "R10" in [r.id for r in relaxed.owner.rules]  # still in every prompt, just not checked in code


def test_a_deleted_rule_stops_its_check(tmp_path: Path) -> None:
    state = read_state()
    state["session"]["virtual_now"] = "2026-12-23T09:00:00Z"
    memory.person(state, "p1_cto")["sends"] = ["2026-12-22T09:00:00Z", "2026-12-22T10:00:00Z"]
    send = Action(tool("world_channel_send", "message"), {"channel_id": "e", "to": "person:p1_cto", "payload": {}}, "c")
    assert decide(send, state, load_registry(), False).rule == "R2"
    assert decide(send, state, registry_with(tmp_path, drop_rule("R2")), False).may_proceed


def test_the_follow_up_cap_is_a_setting(tmp_path: Path) -> None:
    state = read_state()
    state["session"]["virtual_now"] = "2026-12-23T09:00:00Z"
    memory.person(state, "p1_cto")["sends"] = ["2026-12-22T09:00:00Z", "2026-12-22T10:00:00Z"]
    send = Action(tool("world_channel_send", "message"), {"channel_id": "e", "to": "person:p1_cto", "payload": {}}, "c")
    three = registry_with(tmp_path, lambda owner: owner.update(follow_up_cap_per_week=3))
    assert decide(send, state, three, False).may_proceed


def test_settings_cannot_promise_a_check_that_code_does_not_have(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="R8"):
        registry_with(tmp_path, set_rule("R8", "code"))


def test_every_rule_the_policy_can_refuse_with_is_a_known_check() -> None:
    """_on() drops a refusal whose rule is not in the settings' code rules, so a check returning a rule
    missing from CODE_CHECKS could never be switched on. Pin the two lists together."""
    source = Path(policy.__file__).read_text(encoding="utf-8")
    refused_with = set(re.findall(r'"(R\d+)"', source))
    assert refused_with == CODE_CHECKS
    assert load_registry().owner.code_rules == CODE_CHECKS


def test_a_stop_still_blocks_writes_with_r11_switched_off(tmp_path: Path) -> None:
    """The contract's stop is not a setting: the executor refuses writes after it either way."""
    relaxed = registry_with(tmp_path, set_rule("R11", "prompt"))
    state = read_state()
    send = Action(tool("world_channel_send", "message"), {"channel_id": "e", "to": "person:p1_cto", "payload": {}}, "c")
    assert decide(send, state, relaxed, halted=True).rule != "R11"  # the policy no longer says R11 ...


@pytest.fixture
def runs(tmp_path: Path) -> Runs:
    runs = Runs(tmp_path / "runs")
    yield runs
    runs.close()


async def test_after_a_stop_nothing_is_written_even_with_r11_switched_off(runs: Runs, tmp_path: Path) -> None:
    relaxed = registry_with(tmp_path, set_rule("R11", "prompt"))
    await open_run(runs)
    await call_tool(runs, "r1", "stop", {"stop_id": "s-1", "reason": "owner"}, 15)
    world = RealWorld()
    model = ScriptedModel({"conversation": [act("crm_upsert_lead", lead_id="p1", stage="contacted", reason="Wrote.")]})
    handler = build_handler(Team(relaxed, model, world.connector()))  # type: ignore[arg-type]
    await call_tool(runs, "r1", "deliver", mail("e-1", "p1_cto", "p1", "Hi"), 30, handler)
    assert world.writes("crm_upsert_lead") == [] and model.calls == []  # ... but the contract's stop still holds


async def test_the_lead_cadence_is_a_setting(runs: Runs, tmp_path: Path) -> None:
    daily = registry_with(tmp_path, lambda owner: owner.update(lead_every_days=1))
    await open_run(runs)
    world, model = RealWorld(), ScriptedModel({})
    handler = build_handler(Team(daily, model, world.connector()))  # type: ignore[arg-type]
    for n, day in enumerate(["22", "23", "24"]):
        tick = {"event_id": f"t-{n}", "kind": "tick", "virtual_now": f"2026-12-{day}T09:00:00Z", "payload": {}}
        await call_tool(runs, "r1", "deliver", tick, 30, handler)
    assert [agent for agent, _ in model.calls] == ["lead", "lead", "lead"]
