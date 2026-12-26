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
}
# A reply tool may name only the conversation, not the person. Threads seen on inbound mail and
# on our own sends are mapped to their person, so the opt-out and follow-up rules still apply.
THREAD_KEYS = {"thread_id", "conversation_id", "in_reply_to", "reply_to_id", "message_id"}
TEXT_KEYS = {"body", "text", "message", "content", "subject", "html", "note", "summary"}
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


def backed_figures(registry: Registry) -> str:
    """All claim and limit text: a figure is backed only if it appears here."""
    parts: list[str] = []
    for product in registry.products.values():
        parts.extend(claim.text for claim in product.claims)
        parts.extend(product.limits)
    return " ".join(parts)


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
    if kind == "message":
        return _decide_message(action, state, registry)
    if kind == "order":
        target = action.target or json.dumps(action.args, sort_keys=True)
        if not approved_for(state, "order", target):
            return Decision(
                "approval",
                "R5",
                "A pilot order needs the owner's approval for this customer first. "
                "Request it with the approval tool, purpose order, and wait for approval.decided.",
            )
        return Decision("allow", "R5", "The owner approved this order.")
    if (
        kind != "approval"
        and HANDOFF.search(action.tool.name.lower())
        and not any(len(v) >= 10 for v in values_under(action.args, REASON_KEYS))
    ):
        return Decision("deny", "R7", "A hand-off to the owner must carry a reason of at least a few words.")
    if kind == "calendar":
        blocked = [r for r in recipients_of(action.args) if memory.person(state, r)["suppressed"]]
        if blocked:
            return Decision("deny", "R1", f"{', '.join(blocked)} opted out. No invites.", blocked)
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
            "Name the recipient's address in the arguments.",
        )
    blocked = [r for r in recipients if memory.person(state, r)["suppressed"]]
    if blocked:
        return Decision(
            "deny",
            "R1",
            f"{', '.join(blocked)} asked not to be contacted. Never write to them again, for any product.",
            recipients,
        )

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
    if DISCOUNT.search(text) and not any(approved_for(state, "discount", r) for r in recipients or [""]):
        return Decision(
            "approval",
            "R4",
            "Discounts wait for the owner. Request approval, purpose discount, "
            "and tell the prospect you are checking, without promising anything.",
            recipients,
        )

    approved = memory.approved_amounts(state, registry_prices(registry))
    for amount in memory.money_amounts(text):
        if amount in approved:
            continue
        per_target = [
            a for r in recipients or [""] for a in approved_for(state, "price", r) if amount in a.get("amounts", [])
        ]
        if not per_target:
            return Decision(
                "approval",
                "R3",
                f"{amount:g} is not an approved price. Approved: "
                f"{sorted(approved) or 'none yet'}. Quote an approved price or request approval, "
                "purpose price.",
                recipients,
            )

    backing = backed_figures(registry)
    for figure in PERCENT.findall(text) + N_OF_M.findall(text):
        if figure.replace(" ", "") not in backing.replace(" ", ""):
            return Decision(
                "deny", "R6", f"The figure '{figure}' is in no product claim. Use only claimed figures.", recipients
            )
    if not recipients:
        return Decision("notify", "-", "Message names no person or thread, so it reaches no prospect. Reported.")
    return Decision("allow", "-", "Message within policy.", recipients)
