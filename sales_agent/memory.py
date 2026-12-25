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
        "memory": {"prospect": {}, "system": [], "business": []},
        "commitments": [],
        "end_states": {},
        "counters": {"memory": 0},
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


def person(state: dict[str, Any], address: str) -> dict[str, Any]:
    return state["people"].setdefault(
        address.lower().strip(), {"suppressed": False, "last_inbound_at": None, "sends": []}
    )


def suppress(state: dict[str, Any], address: str, reason: str, at: str | None) -> None:
    record = person(state, address)
    record["suppressed"] = True
    record["suppressed_reason"] = reason
    record["suppressed_at"] = at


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


def approved_amounts(state: dict[str, Any], registry_prices: list[float]) -> set[float]:
    owner_prices = {p["amount"] for p in state["owner"]["approved_prices"] if not p.get("superseded_by")}
    return owner_prices | set(registry_prices)


def set_prices(state: dict[str, Any], amounts: list[float], product: str | None, source: str, at: str | None) -> None:
    """Record owner-approved prices. New prices for a product supersede its old ones, so a
    changed price takes effect on the very next send."""
    for old in state["owner"]["approved_prices"]:
        if not old.get("superseded_by") and (product is None or old.get("product") in (product, None)):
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
            found.append(float(item))
        elif isinstance(item, str):
            found.extend(money_amounts(item))

    walk(value)
    return found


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
