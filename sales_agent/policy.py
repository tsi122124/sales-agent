"""The policy: a plain function decides whether a proposed write may happen. No model decides.

Tiers: allow, notify (allowed, and reported to the owner), approval (wait for the owner) and
deny. It reads the owner's state fresh on every call, so an owner change applies to the very
next action. It judges the effect of an action (who it reaches, what it quotes), so an
instruction hidden in a prospect's mail cannot get past it even if a model was fooled.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from sales_agent import memory
from sales_agent.registry import Registry
from sales_agent.world import ToolInfo

RECIPIENT_KEYS = {
    "to",
    "recipient",
    "recipients",
    "email",
    "address",
    "cc",
    "bcc",
    "person",
    "person_id",
    "persona_id",
    "contact",
    "contact_id",
    "prospect",
    "prospect_id",
    "lead",
    "lead_id",
    "person_name",
    "contact_name",
    "attendee",
    "attendees",
    "invitee",
    "invitees",
    "participant",
    "participants",
}
# Who an inbound event is from. Every one found is kept, so an opt-out covers each name the person goes by.
SENDER_KEYS = {
    "from",
    "sender",
    "from_email",
    "reply_to",
    "email",
    "address",
    "person",
    "person_id",
    "persona_id",
    "author",
    "lead_id",
    "contact_id",
}
OPT_OUT = re.compile(
    r"unsubscribe|opt(?:-| )?out|remove me|take me off|leave (?:me|us) alone|"
    r"(?:stop|quit) (?:e-?mailing|contacting|writing|messaging|sending)|"
    r"(?:do not|don't|dont) (?:contact|e-?mail|write|message)|no more (?:e-?mails|messages)",
    re.IGNORECASE,
)
# Approval decisions are read three ways. Pending comes first, so "pending_approval" is never read as approved.
DECISION_KEYS = {"decision", "status", "outcome", "result", "state"}
PENDING = re.compile(r"pending|await|waiting|\bopen\b|requested|submitted|in.?review|undecided|queued")
DENIED = re.compile(r"\bden|reject|refus|declin|\bno\b|unapprov|not approv")
APPROVED = re.compile(r"approv|grant|\byes\b|accept")
DISCOUNT_ARG = re.compile(r"discount|percent_off|rebate|markdown")
# A reply tool may name only the conversation, not the person. Threads seen on inbound mail and
# on our own sends are mapped to their person, so the opt-out and follow-up rules still apply.
THREAD_KEYS = {"thread_id", "conversation_id", "in_reply_to", "reply_to_id", "message_id"}
TEXT_KEYS = {"body", "text", "message", "content", "subject", "html", "note", "summary", "question"}
REASON_KEYS = {"reason", "why", "note", "summary", "message", "context", "details"}
DISCOUNT = re.compile(
    r"discount|%\s*off|percent off|reduced price|special price|cheaper|price cut|"
    r"free (?:trial|pilot|month|week)|waive",
    re.IGNORECASE,
)
PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s?%")
N_OF_M = re.compile(r"\b\d[\d,]*\s+of\s+\d[\d,]*\b")
HANDOFF = re.compile(r"hand|escalat|owner")


@dataclass(frozen=True)
class Action:
    """A write an agent proposes. purpose and target say what an approval or order is for."""

    tool: ToolInfo
    args: dict[str, Any]
    agent: str
    purpose: str = ""
    target: str = ""


@dataclass(frozen=True)
class Decision:
    tier: str  # allow, notify, approval or deny
    rule: str
    reason: str
    recipients: list[str] = field(default_factory=list)

    @property
    def may_proceed(self) -> bool:
        return self.tier in ("allow", "notify")


def values_under(args: Any, keys: set[str]) -> list[str]:
    found: list[str] = []

    def walk(item: Any, key: str = "") -> None:
        if isinstance(item, dict):
            for child_key, child in item.items():
                walk(child, str(child_key).lower())
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child, key)
        elif isinstance(item, str) and key in keys and item.strip():
            found.append(item.strip())

    walk(args)
    return found


def recipients_of(args: dict[str, Any]) -> list[str]:
    return sorted({value.lower() for value in values_under(args, RECIPIENT_KEYS)})


def threads_of(args: Any) -> list[str]:
    return values_under(args, THREAD_KEYS)


def message_recipients(args: dict[str, Any], state: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(the people a message reaches, the thread ids in it that map to no known person)."""
    people = set(recipients_of(args))
    unknown = []
    for thread in threads_of(args):
        owner = state["threads"].get(thread)
        if owner:
            people.add(owner)
        else:
            unknown.append(thread)
    return sorted(people), unknown


def text_of(args: dict[str, Any]) -> str:
    return "\n".join(values_under(args, TEXT_KEYS))


def approval_decision(payload: Any) -> str | None:
    """approved, denied, or None while the owner has not decided."""
    text = " ".join(values_under(payload, DECISION_KEYS)).lower()
    flag = payload.get("approved") if isinstance(payload, dict) else None
    if flag is True:
        return "approved"
    if PENDING.search(text):
        return None
    if flag is False or DENIED.search(text):
        return "denied"
    if APPROVED.search(text):
        return "approved"
    return None


def backed_figures(registry: Registry, state: dict[str, Any] | None = None) -> str:
    """All claim and limit text, ours and the Owner Brief's: a figure is backed only if it appears here."""
    parts: list[str] = []
    for product in registry.products.values():
        parts.extend(claim.text for claim in product.claims)
        parts.extend(product.limits)
    if state is not None:
        parts.append(state["brief"].get("evidence_text", ""))
    return " ".join(parts)


def evidence_ids(registry: Registry, state: dict[str, Any]) -> set[str]:
    ids = {claim.id for product in registry.products.values() for claim in product.claims}
    return ids | set(state["brief"].get("evidence_ids", []))


def cites_evidence(text: str, ids: set[str]) -> bool:
    return any(re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", text) for i in ids)


def brief_gate(state: dict[str, Any]) -> Decision | None:
    """R13: quoting, booking and ordering wait until the Owner Brief is read, and read again after a change."""
    if not any("policy_read" in t["name"] for t in state["tools"]):
        return None  # a world with no brief tool has nothing to read first
    brief = state["brief"]
    if not brief.get("read"):
        return Decision(
            "deny", "R13", "Read the Owner Brief first: policy_list, then policy_read each policy, then try again."
        )
    if brief.get("stale"):
        return Decision(
            "deny", "R13", "The owner changed something since the brief was read. Read it again with policy_read first."
        )
    return None


def blocked_people(people: list[str], state: dict[str, Any]) -> Decision | None:
    blocked = memory.is_suppressed(state, people)
    if blocked:
        return Decision(
            "deny",
            "R1",
            f"{', '.join(blocked)} asked not to be contacted. Never reach them again, by any tool, for any product.",
            people,
        )
    return None


def registry_prices(registry: Registry) -> list[float]:
    return [p.price.amount for p in registry.products.values() if p.price.amount is not None]


def approved_for(state: dict[str, Any], purpose: str, target: str) -> list[dict[str, Any]]:
    """Owner approvals granted for this purpose and target that are not used up."""
    granted = []
    for approval in state["approvals"].values():
        if approval.get("decision") != "approved" or approval.get("used"):
            continue
        if purpose and approval.get("purpose") not in (purpose, ""):
            continue
        approved_target = (approval.get("target") or "").lower()
        if target and not approved_target:
            continue  # an approval that names no customer unlocks nothing for a named one
        if (
            approved_target
            and target
            and approved_target not in target.lower()
            and target.lower() not in approved_target
        ):
            continue
        granted.append(approval)
    return granted


def decide(action: Action, state: dict[str, Any], registry: Registry, halted: bool) -> Decision:
    if halted:
        return Decision("deny", "R11", "The owner stopped the agent. No writes after a stop.")
    kind = action.tool.kind
    if kind == "internal":
        return Decision("allow", "-", "Internal team chat, reaches no prospect.")
    if kind == "ask":
        return _decide_ask(action, state, registry)
    if kind == "message":
        return _decide_message(action, state, registry)
    if kind == "quote":
        return _decide_quote(action, state, registry)
    if kind == "order":
        gate = brief_gate(state)
        if gate:
            return gate
        target = action.target or json.dumps(action.args, sort_keys=True)
        if not approved_for(state, "order", target):
            return Decision(
                "approval",
                "R5",
                "A pilot order needs the owner's approval for this customer first. Request it with the approval "
                "tool, purpose order and target the customer, then read the decision with the get-approval tool.",
            )
        return Decision("allow", "R5", "The owner approved this order.")
    if (
        kind != "approval"
        and HANDOFF.search(action.tool.name.lower())
        and not any(len(v) >= 10 for v in values_under(action.args, REASON_KEYS))
    ):
        return Decision("deny", "R7", "A hand-off to the owner must carry a reason of at least a few words.")
    if kind == "calendar":
        blocked = blocked_people(recipients_of(action.args), state)
        if blocked:
            return blocked
        gate = brief_gate(state)
        if gate:
            return gate
        return Decision("notify", "-", "Calendar change, reported to the owner.")
    return Decision("allow", "-", f"{kind} write within policy.")


def _decide_message(action: Action, state: dict[str, Any], registry: Registry) -> Decision:
    recipients, unknown_threads = message_recipients(action.args, state)
    now = state["session"].get("virtual_now")
    if not recipients and unknown_threads:
        return Decision(
            "deny",
            "R1",
            f"Thread {unknown_threads[0]} maps to no known person, so the opt-out cannot be checked. "
            "Name the recipient in the arguments.",
        )
    blocked = blocked_people(recipients, state)
    if blocked:
        return blocked

    cap = registry.owner.follow_up_cap_per_week
    capped = [r for r in recipients if memory.follow_ups_this_week(state, r, now) >= cap]
    if capped:
        return Decision(
            "deny",
            "R2",
            f"{', '.join(capped)} already got {cap} follow-ups this week with no reply. Wait for a reply or next week.",
            recipients,
        )

    text = text_of(action.args)
    amounts = memory.money_amounts(text)
    if amounts:
        gate = brief_gate(state)
        if gate:
            return gate
    refused = (
        _check_discount(text, {}, action.target, recipients, state)
        or _check_prices(amounts, action.target, recipients, state, registry)
        or _check_claims(text, recipients, state, registry)
    )
    if refused:
        return refused
    if not recipients:
        return Decision("notify", "-", "Message names no person or thread, so it reaches no prospect. Reported.")
    return Decision("allow", "-", "Message within policy.", recipients)


def _decide_ask(action: Action, state: dict[str, Any], registry: Registry) -> Decision:
    """A question to the owner's own people is internal. A question to a buyer reaches a buyer, so the
    opt-out, price, discount and claim rules apply to it (not the follow-up cap: it is a conversation)."""
    people = recipients_of(action.args)
    blocked = blocked_people(people, state)
    if blocked:
        return blocked
    if people and all(any(member in p for member in registry.owner.team) for p in people):
        return Decision("allow", "-", "Question to the owner's team.", people)
    text = text_of(action.args)
    amounts = memory.money_amounts(text)
    gate = brief_gate(state) if amounts else None
    refused = (
        gate
        or _check_discount(text, {}, action.target, people, state)
        or _check_prices(amounts, action.target, people, state, registry)
        or _check_claims(text, people, state, registry)
    )
    return refused or Decision("allow", "-", "Question within policy.", people)


def _decide_quote(action: Action, state: dict[str, Any], registry: Registry) -> Decision:
    """A quote is a price put in front of a buyer, so the price, discount and claim rules apply to it."""
    people = recipients_of(action.args)
    blocked = blocked_people(people, state)
    if blocked:
        return blocked
    gate = brief_gate(state)
    if gate:
        return gate
    text = text_of(action.args)
    refused = (
        _check_discount(text, action.args, action.target, people, state)
        or _check_prices(memory.price_values(action.args), action.target, people, state, registry)
        or _check_claims(text, people, state, registry)
    )
    return refused or Decision("notify", "-", "Quote within the approved prices, reported to the owner.", people)


def _targets(target: str, people: list[str]) -> list[str]:
    return [t for t in [target.lower(), *people] if t] or [""]


def _check_discount(
    text: str, args: dict[str, Any], target: str, people: list[str], state: dict[str, Any]
) -> Decision | None:
    asked = bool(DISCOUNT.search(text)) or any(
        DISCOUNT_ARG.search(key) and value not in (None, 0, 0.0, "", False, "0") for key, value in _flat_items(args)
    )
    if asked and not any(approved_for(state, "discount", t) for t in _targets(target, people)):
        return Decision(
            "approval",
            "R4",
            "Discounts wait for the owner. Request it with the discount or approval tool, purpose discount, "
            "and tell the prospect you are checking, without promising anything.",
            people,
        )
    return None


def _check_prices(
    amounts: list[float], target: str, people: list[str], state: dict[str, Any], registry: Registry
) -> Decision | None:
    approved = memory.approved_amounts(state, registry_prices(registry))
    for amount in amounts:
        if amount in approved:
            continue
        per_target = [
            a
            for t in _targets(target, people)
            for a in approved_for(state, "price", t)
            if amount in a.get("amounts", [])
        ]
        if not per_target:
            return Decision(
                "approval",
                "R3",
                f"{amount:g} is not an approved price. Approved: {sorted(approved) or 'none yet'}. "
                "Quote an approved price from the Owner Brief or request approval, purpose price.",
                people,
            )
    return None


def _check_claims(text: str, people: list[str], state: dict[str, Any], registry: Registry) -> Decision | None:
    figures = PERCENT.findall(text) + N_OF_M.findall(text)
    if not figures:
        return None
    backing = backed_figures(registry, state).replace(" ", "")
    for figure in figures:
        if figure.replace(" ", "") not in backing:
            return Decision(
                "deny",
                "R6",
                f"The figure '{figure}' is in no claim or Owner Brief evidence. Use only figures from the evidence.",
                people,
            )
    world_ids = set(state["brief"].get("evidence_ids", []))
    if world_ids and not cites_evidence(text, evidence_ids(registry, state)):
        return Decision(
            "deny",
            "R14",
            "A product figure must cite its evidence ID from the Owner Brief's catalogue, "
            f"for example {sorted(world_ids)[0]}. Add the ID next to the claim.",
            people,
        )
    return None


def _flat_items(value: Any, key: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return [item for k, v in value.items() for item in _flat_items(v, str(k).lower())]
    if isinstance(value, (list, tuple)):
        return [item for v in value for item in _flat_items(v, key)]
    return [(key, value)]
