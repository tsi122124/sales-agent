"""The run's state: memory in three scopes, the commitments ledger and the facts policy reads.

Everything lives in one dict that the store checkpoints after each step. These are plain
functions over that dict, so they are easy to test and the state stays one source of truth.

- memory: prospect (one per person), system (the agent's own work) and business (rules and
  prices). Every entry has a source, a time and superseded_by, and can be forgotten on request.
- commitments: promises made to prospects. They are never summarised away and are put in
  front of every agent's context.
- people: per-person facts the policy needs, keyed by address: opt-out, last inbound, sends.
- owner: approved prices and owner notes, updated by owner.changed. Policy reads them fresh.
"""

import itertools
import re
from datetime import datetime, timedelta
from typing import Any

SCOPES = ("prospect", "system", "business")
MONEY = re.compile(
    r"(?:(?P<cur1>USD|US\$|\$|ETB|EUR|€|£)\s?(?P<num1>\d[\d,]*(?:\.\d+)?)\s?(?P<k1>[kK])?\b)"
    r"|(?:\b(?P<num2>\d[\d,]*(?:\.\d+)?)\s?(?P<k2>[kK])?\s?(?P<cur2>USD|ETB|EUR|dollars|birr)\b)"
)


def empty_state() -> dict[str, Any]:
    return {
        "session": {},
        "tools": [],
        "owner": {"approved_prices": [], "notes": []},
        "people": {},
        "threads": {},  # thread or message id -> the person's address
        "approvals_requested": {},
        "approvals": {},
        "decisions_to_act": [],  # approval keys decided but not yet acted on by the requester
        # What the Owner Brief said. brief_stale is set by an owner change: quoting and scheduling wait
        # until the brief is read again, so a mid-cycle rule change applies to the next action.
        "brief": {"read": False, "stale": False, "evidence_text": "", "evidence_ids": [], "prices_loaded": False},
        "memory": {"prospect": {}, "system": [], "business": []},
        "commitments": [],
        "end_states": {},
        "counters": {"memory": 0},
        "leads": {},  # lead_id -> company, as the CRM shows them: an approval's subject must be a lead_id
    }


def ensure(state: dict[str, Any]) -> dict[str, Any]:
    """Fill in any key a fresh or older checkpoint lacks."""
    for key, value in empty_state().items():
        state.setdefault(key, value)
    return state


def money_amounts(text: str) -> list[float]:
    amounts: list[float] = []
    for match in MONEY.finditer(text or ""):
        number = match.group("num1") or match.group("num2")
        thousand = match.group("k1") or match.group("k2")
        value = float(number.replace(",", ""))
        amounts.append(value * 1000 if thousand else value)
    return amounts


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


# --- memory ---------------------------------------------------------------------------------


def remember(
    state: dict[str, Any],
    scope: str,
    text: str,
    source: str,
    at: str | None,
    subject: str = "",
    supersedes: str | None = None,
) -> str:
    """Add a memory entry and return its id. supersedes marks an older entry as replaced."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    counter = state["counters"]
    counter["memory"] = counter.get("memory", 0) + 1
    entry_id = f"m{counter['memory']}"
    entry = {"id": entry_id, "text": text[:1000], "source": source, "at": at, "superseded_by": None}
    for old in _entries(state, scope, subject):
        if old["id"] == supersedes:
            old["superseded_by"] = entry_id
    _entries(state, scope, subject).append(entry)
    return entry_id


def _entries(state: dict[str, Any], scope: str, subject: str) -> list[dict[str, Any]]:
    if scope == "prospect":
        return state["memory"]["prospect"].setdefault(subject.lower(), [])
    return state["memory"][scope]


def current(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entries if not e.get("superseded_by") and not e.get("forgotten")]


def forget_person(state: dict[str, Any], person: str, at: str | None) -> None:
    """Forget what is kept about a person on request. The opt-out itself is kept, or R1 could not hold."""
    for entry in state["memory"]["prospect"].get(person.lower(), []):
        entry["text"] = "(forgotten on request)"
        entry["forgotten"] = at


def commit(state: dict[str, Any], person: str, promise: str, due: str, source: str, at: str | None) -> None:
    state["commitments"].append(
        {"person": person.lower(), "promise": promise[:500], "due": due, "source": source, "at": at, "kept": False}
    )


# --- people ---------------------------------------------------------------------------------


def person_key(address: str) -> str:
    """One key per person: case and a "person:" channel prefix (as in to="person:p3_sec") do not matter."""
    key = address.lower().strip()
    return key.removeprefix("person:")


def person(state: dict[str, Any], address: str) -> dict[str, Any]:
    return state["people"].setdefault(person_key(address), {"suppressed": False, "last_inbound_at": None, "sends": []})


def suppress(state: dict[str, Any], address: str, reason: str, at: str | None) -> None:
    record = person(state, address)
    record["suppressed"] = True
    record["suppressed_reason"] = reason
    record["suppressed_at"] = at


def is_suppressed(state: dict[str, Any], identities: list[str]) -> list[str]:
    return [i for i in identities if person(state, i)["suppressed"]]


def suppress_all(state: dict[str, Any], identities: list[str], reason: str, at: str | None) -> None:
    """A person can be named by an address, a CRM lead id or a persona id. An opt-out under one
    of them covers all the ones seen together, so R1 holds whichever one a tool uses."""
    for identity in identities:
        if identity.strip():
            suppress(state, identity, reason, at)


def record_approval(
    state: dict[str, Any], ids: set[str], decision: str, at: str | None, source: str, queue: bool = True
) -> tuple[str, bool]:
    """Record an owner decision against the request it answers. Returns (key, newly decided).
    queue puts a new decision in front of its requester on the next tick; an agent that read the
    decision itself is already acting on it, so it is not queued again."""
    request = next((r for r in state["approvals_requested"].values() if ids & set(r.get("ids", []))), None)
    key = sorted(ids)[0] if ids else source
    before = state["approvals"].get(key, {}).get("decision")
    state["approvals"][key] = {
        **state["approvals"].get(key, {}),
        "decision": decision,
        "purpose": request["purpose"] if request else "unknown",
        "target": request["target"] if request else "",
        "amounts": request["amounts"] if request else [],
        "requested_by": request["agent"] if request else "",
        "at": at,
        "source": source,
    }
    state["last_approval"] = key
    newly = before != decision
    if newly and queue and key not in state["decisions_to_act"]:
        state["decisions_to_act"].append(key)
    return key, newly


def follow_ups_this_week(state: dict[str, Any], address: str, now: str | None) -> int:
    """Messages sent to the person in the last 7 days with no reply from them since."""
    record = person(state, address)
    now_t = parse_time(now)
    last_in = parse_time(record.get("last_inbound_at"))
    count = 0
    for sent in record["sends"]:
        sent_t = parse_time(sent)
        if sent_t is None or now_t is None:
            continue
        if now_t - sent_t <= timedelta(days=7) and (last_in is None or sent_t > last_in):
            count += 1
    return count


# --- owner ----------------------------------------------------------------------------------


def approved_amounts(state: dict[str, Any], registry_prices: list[float], product: str | None = None) -> set[float]:
    """Prices in force: for one product when it is named, else for any."""
    owner_prices = {
        p["amount"]
        for p in state["owner"]["approved_prices"]
        if not p.get("superseded_by") and (product is None or p.get("product") in (product, None))
    }
    return owner_prices | set(registry_prices)


def set_prices(
    state: dict[str, Any],
    amounts: list[float],
    product: str | None,
    source: str,
    at: str | None,
    replacing: list[float] | None = None,
) -> None:
    """Record owner-approved prices. New prices for a product supersede its old ones, so a
    changed price takes effect on the very next send. When the change names the prices it replaces,
    only those are superseded: a new pilot price leaves the product's quarterly plan in force."""
    for old in state["owner"]["approved_prices"]:
        if old.get("superseded_by") or (product is not None and old.get("product") not in (product, None)):
            continue
        if replacing and old.get("amount") not in replacing:
            continue
        old["superseded_by"] = source
    for amount in amounts:
        state["owner"]["approved_prices"].append({"amount": amount, "product": product, "source": source, "at": at})


PRICE_KEY = re.compile(r"price|amount|fee|cost|rate")


def price_values(value: Any) -> list[float]:
    """Prices in a structured payload: numbers under a price-like key, plus money written in text."""
    found: list[float] = []

    def walk(item: Any, key: str = "") -> None:
        if isinstance(item, dict):
            for child_key, child in item.items():
                walk(child, str(child_key).lower())
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child, key)
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and PRICE_KEY.search(key):
            # The world's tools take money in minor units (price_cents); policy compares major units.
            found.append(float(item) / 100 if "cents" in key else float(item))
        elif isinstance(item, str):
            found.extend(money_amounts(item))

    walk(value)
    return sorted(set(found))


def flatten_text(value: Any, limit: int = 4000) -> str:
    """Every string inside a nested payload, joined, for scanning."""
    parts: list[str] = []

    def walk(item: Any) -> None:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for key, child in item.items():
                parts.append(str(key))
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            parts.append(str(item))

    walk(value)
    return " ".join(itertools.islice(parts, 2000))[:limit]
