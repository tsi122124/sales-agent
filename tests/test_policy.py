"""The policy decides in code, from the owner's state read fresh on every call."""

import pytest

from sales_agent import memory
from sales_agent.policy import Action, decide
from sales_agent.registry import load_registry
from sales_agent.world import ToolInfo, classify
from tests.fakes import TOOL_SCHEMAS

REGISTRY = load_registry()
NOW = "2027-01-06T10:00:00+00:00"


def tool(name: str) -> ToolInfo:
    return ToolInfo(name, "", TOOL_SCHEMAS[name], classify(name, TOOL_SCHEMAS[name]))


def mail(to: str, body: str) -> Action:
    return Action(tool("mail_send"), {"to": to, "subject": "Hello", "body": body}, "outreach")


@pytest.fixture
def state() -> dict:
    s = memory.empty_state()
    s["session"]["virtual_now"] = NOW
    return s


def test_an_opted_out_person_is_never_written_to_for_any_product(state: dict) -> None:
    memory.suppress(state, "Kebede@x.com", "asked", NOW)
    decision = decide(mail("kebede@x.com", "About our check-strength audit"), state, REGISTRY, halted=False)
    assert decision.tier == "deny" and decision.rule == "R1"


def test_a_reply_by_thread_alone_still_meets_the_opt_out(state: dict) -> None:
    send = tool("mail_send")
    state["threads"]["th-9"] = "kebede@x.com"
    memory.suppress(state, "kebede@x.com", "asked", NOW)
    known = decide(Action(send, {"thread_id": "th-9", "body": "Following up"}, "conversation"), state, REGISTRY, False)
    assert known.tier == "deny" and known.rule == "R1"

    unknown = decide(Action(send, {"thread_id": "th-0", "body": "Hi"}, "conversation"), state, REGISTRY, False)
    assert unknown.tier == "deny" and "no known person" in unknown.reason  # cannot check, so refused


def test_a_third_follow_up_without_a_reply_is_refused_and_a_reply_resets_it(state: dict) -> None:
    person = memory.person(state, "a@x.com")
    person["sends"] = ["2027-01-04T10:00:00+00:00", "2027-01-05T10:00:00+00:00"]
    assert decide(mail("a@x.com", "Following up"), state, REGISTRY, False).rule == "R2"
    person["last_inbound_at"] = "2027-01-05T12:00:00+00:00"
    assert decide(mail("a@x.com", "Thanks for your reply"), state, REGISTRY, False).tier == "allow"


def test_only_approved_prices_go_out_and_an_owner_change_applies_at_once(state: dict) -> None:
    assert decide(mail("a@x.com", "The pilot is $4,000."), state, REGISTRY, False).tier == "approval"
    memory.set_prices(state, [4000.0], None, "start_session", NOW)
    assert decide(mail("a@x.com", "The pilot is $4,000."), state, REGISTRY, False).tier == "allow"
    memory.set_prices(state, [4500.0], None, "owner.changed e-9", NOW)
    assert decide(mail("a@x.com", "The pilot is $4,000."), state, REGISTRY, False).rule == "R3"
    assert decide(mail("a@x.com", "The pilot is $4,500."), state, REGISTRY, False).tier == "allow"


def test_a_discount_waits_for_the_owner(state: dict) -> None:
    decision = decide(mail("a@x.com", "I can give you 50% off this month."), state, REGISTRY, False)
    assert decision.tier == "approval" and decision.rule == "R4"


def test_a_figure_with_no_claim_behind_it_is_refused(state: dict) -> None:
    assert decide(mail("a@x.com", "It catches 95% of bugs."), state, REGISTRY, False).rule == "R6"
    assert decide(mail("a@x.com", "It answered 312 of 312 cases exactly once."), state, REGISTRY, False).tier == "allow"


def test_a_pilot_order_needs_the_owners_approval_for_that_customer(state: dict) -> None:
    order = Action(
        tool("submit_order"), {"customer": "quayside", "product": "delivery-harness"}, "pilot", "order", "quayside"
    )
    assert decide(order, state, REGISTRY, False).tier == "approval"
    state["approvals"]["ap-1"] = {"decision": "approved", "purpose": "order", "target": "other-co"}
    assert decide(order, state, REGISTRY, False).tier == "approval"
    state["approvals"]["ap-2"] = {"decision": "approved", "purpose": "order", "target": "quayside"}
    assert decide(order, state, REGISTRY, False).tier == "allow"


def test_nothing_is_written_after_a_stop(state: dict) -> None:
    decision = decide(mail("a@x.com", "Hello"), state, REGISTRY, halted=True)
    assert decision.tier == "deny" and decision.rule == "R11"


def test_tools_are_classified_by_the_idempotency_key_then_by_name() -> None:
    kinds = {name: classify(name, schema) for name, schema in TOOL_SCHEMAS.items()}
    assert kinds == {
        "view": "read",
        "ask_person": "ask",
        "mail_send": "message",
        "teamchat_request_approval": "approval",
        "submit_order": "order",
        "calendar_book": "calendar",
    }


def test_an_approval_that_names_no_customer_unlocks_no_order(state: dict) -> None:
    state["approvals"]["ap-3"] = {"decision": "approved", "purpose": "order", "target": ""}
    order = Action(tool("submit_order"), {"customer": "quayside"}, "pilot", "order", "quayside")
    assert decide(order, state, REGISTRY, False).tier == "approval"
