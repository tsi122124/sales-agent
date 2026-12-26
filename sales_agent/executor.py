"""The one action path. Every world call an agent proposes goes through here, and only here.

A read goes straight to the world. A question to a person goes through the opt-out check first.
A write goes: stop check, policy, outbox, stop check, world.

Some reads carry facts the policy needs, so code reads them instead of trusting a model to:
the Owner Brief (approved prices, evidence IDs, R13), an approval's decision, an inbox or a CRM
lead record that shows an opt-out.

The outbox key is built from what the write is (run, event, tool and who it reaches), not from
its wording or its step number. A model asked again after a crash can word a message
differently or reach it at another step, and the key is still the same. So a retried event
finds the write already recorded, replays the stored arguments with the same idempotency key
if it never finished, or returns the stored result if it did. This is a transactional outbox.
"""

import asyncio
import hashlib
import json
import re
from collections.abc import Iterator
from typing import Any

from sales_agent import memory
from sales_agent.contract import Run
from sales_agent.mcp_util import ToolCallError
from sales_agent.policy import (
    OPT_OUT,
    SENDER_KEYS,
    Action,
    Decision,
    approval_decision,
    decide,
    is_team,
    lead_approval,
    recipients_of,
    text_of,
    threads_of,
    values_under,
)
from sales_agent.registry import Registry
from sales_agent.store import DONE, FAILED
from sales_agent.world import ToolInfo, WorldSession, check_args

RESULT_LIMIT = 3000
ID_KEYS = {"approval_id", "id", "request_id", "order_id", "message_id", "thread_id"}
APPROVAL_ID_KEYS = {"approval_id", "id", "request_id"}
LEAD_ID_KEYS = {"email", "lead_id", "id", "person_id", "persona_id", "contact_id", "address"}
OPTED_OUT_FLAGS = {"opted_out", "opt_out", "do_not_contact", "unsubscribed", "suppressed", "dnc"}
OPTED_OUT_STATUS = re.compile(r"opt.?out|do.?not.?contact|unsubscrib|suppress", re.IGNORECASE)
CATALOGUE_LINE = re.compile(r"^\s*[-*]\s*([a-z0-9][a-z0-9._-]{1,99}):")
PRODUCT_LINE = re.compile(r"^\s*[-*]\s*(product[a-z0-9._-]*):", re.IGNORECASE)
EVIDENCE_ID = re.compile(r"\b(?:EV|EVD|EVID|E)[-_]?\d{1,5}[A-Z]?\b|\bEV[-_][A-Z]{2,6}[-_]\d{1,4}\b")
PRICE_LINE = re.compile(r"price|pricing|list|costs?\b|fee|per (?:pilot|month|seat|repo|engineer|year)", re.I)
NOT_A_PRICE = re.compile(r"approv|up to|limit|budget|discount|cap\b|ceiling|max", re.I)
EVIDENCE_TEXT_LIMIT = 20000
# A write the world could not take for a moment. The Final Run injects these faults: in attempt 1 a
# 503 on crm_upsert_lead was stored as done and never sent again. A retry uses the same idempotency
# key, so the world applies the write at most once.
# The world wraps it: {"data": {"status": "unavailable", "response": {"error": "service_unavailable", "status": 503}}}.
TRANSIENT_STATUS = {429, 500, 502, 503, 504}
# Whole codes only: "slot_unavailable" says the write is wrong, and sending it again would not help.
TRANSIENT_CODE = re.compile(
    r"(?:service_|temporarily_)?unavailable|time[ds]?_?out|rate_?limited|overloaded|try_again", re.IGNORECASE
)
WRITE_RETRY_PAUSES_S = (1.0, 2.0)
# A CRM record's wording: two records that differ only here say the same thing.
RECORD_WORDING = {
    "reason",
    "note",
    "notes",
    "summary",
    "text",
    "message",
    "details",
    "context",
    "body",
    "idempotency_key",
}


def transient_failure(result: Any) -> bool:
    """The world answered that it could not take the write just now, not that the write is wrong."""
    for item in _dicts(result):
        status, error = item.get("status"), item.get("error")
        if isinstance(status, int) and not isinstance(status, bool) and status in TRANSIENT_STATUS:
            return True
        if any(isinstance(v, str) and TRANSIENT_CODE.fullmatch(v) for v in (status, error)):
            return True
    return False


def compact(value: Any, limit: int = RESULT_LIMIT) -> Any:
    text = json.dumps(value, default=str)
    return value if len(text) <= limit else text[:limit] + "...(cut)"


def personas_in(view: Any) -> list[dict[str, Any]]:
    """The world's people (id, display name, role, suggested questions) from its view. A person tells
    what they know only when asked about it, so their suggested questions are kept too."""
    found: list[dict[str, Any]] = []

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                if key == "personas" and isinstance(child, list):
                    found.extend(
                        {
                            **{k: str(p.get(k) or "") for k in ("id", "display_name", "role")},
                            "suggested_questions": [str(q) for q in p.get("suggested_questions") or []][:3],
                        }
                        for p in child
                        if isinstance(p, dict) and p.get("id")
                    )
                else:
                    walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(view)
    return found


def phase_in(view: Any) -> str:
    """The id of the phase the run is in, from the world view (run.phase.id)."""
    if isinstance(view, dict):
        for key, child in view.items():
            if key == "phase" and isinstance(child, dict) and isinstance(child.get("id"), str):
                return str(child["id"])
            found = phase_in(child)
            if found:
                return found
    elif isinstance(view, list):
        for child in view:
            found = phase_in(child)
            if found:
                return found
    return ""


class Executor:
    def __init__(
        self, run: Run, world: WorldSession | None, registry: Registry, state: dict[str, Any], event_id: str
    ) -> None:
        self.run = run
        self.world = world
        self.registry = registry
        self.state = state
        self.event_id = event_id
        self.tools = {t["name"]: ToolInfo(**t) for t in state["tools"]}

    def outbox_key(self, info: ToolInfo, args: dict[str, Any], purpose: str, target: str) -> str:
        if info.kind in ("approval", "order") and target:
            what = f"{purpose}:{target}".lower()
        elif info.kind in ("approval", "order"):
            what = ""  # no target named: fall back to the arguments below, so two requests never share a key
        else:
            what = ",".join(recipients_of(args)) or target.lower()
        if not what:
            # A message's subject line is wording. An approval's subject is the lead it is for, so it is kept.
            wording = {"body", "text", "message", "content"} | ({"subject"} if info.kind != "approval" else set())
            stable = {k: v for k, v in args.items() if k not in wording}
            what = hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()[:16]
        return f"{self.run.run_id}|{self.event_id}|{info.name}|{what}"

    async def act(
        self, agent: str, tool: str, args: dict[str, Any], purpose: str = "", target: str = ""
    ) -> dict[str, Any]:
        if self.run.halted():
            return {"refused": "deny", "rule": "R11", "reason": "The owner stopped the agent."}
        info = self.tools.get(tool)
        if info is None:
            return {"error": f"no world tool named {tool}"}
        if self.world is None:
            return {"error": "this run has no real world to act in"}
        problems = check_args(info.schema, args)
        if problems:
            self.run.store.trace(self.event_id, "args_rejected", agent=agent, tool=tool, problems=problems)
            return {"error": "invalid arguments, nothing was sent: " + "; ".join(problems)}
        props = info.schema.get("properties") or {}
        if info.is_write and "book" in tool.lower() and "slot" in props and not str(args.get("slot") or "").strip():
            # Final Run attempt 3, MW-18: a booking went out with slot "" and the world refused it.
            self.run.store.trace(self.event_id, "args_rejected", agent=agent, tool=tool, problems=["slot is empty"])
            return {
                "error": "invalid arguments, nothing was sent: slot is empty. Read the free slots with the "
                "calendar's list-slots tool first, then book one of them."
            }
        for field_name in ["lead_id"] + (["subject"] if info.kind == "approval" else []):
            if field_name not in props or not info.is_write:
                continue
            fixed = self._lead_field(agent, tool, args, field_name)
            if isinstance(fixed, str):
                self.run.store.trace(
                    self.event_id, "lead_refused", agent=agent, tool=tool, field=field_name, given=args.get(field_name)
                )
                return {"error": fixed}
            args = fixed
        lead = args.get("lead_id")
        if info.kind in ("order", "quote") and "approval_id" in props and not args.get("approval_id") and lead:
            # The owner's written approval for this lead goes with the order: attempt 1 sent approval_id "",
            # and under the owner's size floor the world reads it.
            approval = lead_approval(self.state, str(lead))
            if approval:
                args = {**args, "approval_id": approval}
                self.run.store.trace(self.event_id, "approval_id_set", agent=agent, tool=tool, approval_id=approval)
        if (
            info.is_write
            and info.kind != "order"
            and args.get("stage") == "pilot_ordered"
            and args.get("lead_id") in self.state.get("ordered_leads", [])
        ):  # the world sets this stage itself when the order goes in, and refuses it from anything else
            self.run.store.trace(self.event_id, "stage_already_set", agent=agent, tool=tool, lead_id=args["lead_id"])
            return {"result": "Already done: the delivery order set this lead's stage to pilot_ordered."}
        if not info.is_write:
            if info.kind == "ask":
                decision = decide(Action(info, args, agent), self.state, self.registry, self.run.halted())
                if not decision.may_proceed:
                    self.run.store.trace(
                        self.event_id,
                        "policy",
                        agent=agent,
                        tool=tool,
                        tier=decision.tier,
                        rule=decision.rule,
                        reason=decision.reason,
                        recipients=decision.recipients,
                    )
                    return {"refused": decision.tier, "rule": decision.rule, "reason": decision.reason}
                if info.keyed:  # same question in the same event gets the same key
                    stable = json.dumps(args, sort_keys=True, default=str)
                    key = f"{self.run.run_id}|{self.event_id}|{tool}|{stable}"
                    args = {**args, "idempotency_key": hashlib.sha256(key.encode()).hexdigest()[:40]}
            try:
                result = await self.world.call(tool, args)
            except ToolCallError as error:  # a refused read goes back to the model, it does not end the event
                self.run.store.trace(
                    self.event_id, "world_read_failed", agent=agent, tool=tool, args=args, error=str(error)[:500]
                )
                return {"error": str(error)[:1000]}
            self.run.store.trace(
                self.event_id, "world_read", agent=agent, tool=tool, args=args, result=compact(result, 1500)
            )
            learned = (
                self._after_ask(args, result) if info.kind == "ask" else self._after_read(agent, tool, args, result)
            )
            answer: dict[str, Any] = {"result": compact(result)}
            if learned:
                answer["recorded_by_code"] = learned
            return answer
        unchanged = self._unchanged_record(info, args)
        if unchanged:
            self.run.store.trace(self.event_id, "record_unchanged", agent=agent, tool=tool, args=compact(args, 500))
            return {"already_done": True, "note": f"{unchanged} Nothing was sent."}
        return await self._write(agent, info, args, purpose, target)

    # --- CRM records that would change nothing -----------------------------------------------

    def _record_identity(self, info: ToolInfo, args: dict[str, Any]) -> str:
        """What a CRM record says, without its wording, in this phase."""
        stable = {k: v for k, v in args.items() if k not in RECORD_WORDING}
        return f"{self.state.get('phase') or ''}|{info.name}|{json.dumps(stable, sort_keys=True, default=str)}"

    def _unchanged_record(self, info: ToolInfo, args: dict[str, Any]) -> str:
        """A CRM record write that repeats one already made. Final Run attempt 2 set c2 to "contacted" twice
        and recorded Mateo's inbound contact three times, each from another event, so the outbox key differed:
        duplicate_side_effect on MW-03, MW-16 and MW-18. Only successful writes count."""
        if info.kind != "record" or not info.is_write:
            return ""
        lead, stage = args.get("lead_id"), args.get("stage")
        rest = {k for k in args if k not in RECORD_WORDING} - {"lead_id", "stage"}
        if isinstance(lead, str) and isinstance(stage, str) and stage and not rest:
            if (self.state.get("lead_stages") or {}).get(lead) == stage:
                return f"Lead {lead} is already at stage {stage} in the CRM."
            return ""
        if self._record_identity(info, args) in self.state.get("records_done", []):
            return f"This {info.name} is already recorded in the CRM for this phase."
        return ""

    # --- facts code takes from reads ---------------------------------------------------------

    def _after_read(self, agent: str, tool: str, args: dict[str, Any], result: Any) -> str:
        name = tool.lower()
        now = self.state["session"].get("virtual_now")
        notes: list[str] = []
        if "policy_read" in name:
            notes.append(self._learn_brief(args, result, now))
        if "get_approval" in name:
            decision = approval_decision(result)
            ids = set(values_under(result, APPROVAL_ID_KEYS)) | set(values_under(args, APPROVAL_ID_KEYS))
            if decision is None:
                notes.append("Still pending: the owner has not decided. Check again on a later day.")
            else:
                key, newly = memory.record_approval(
                    self.state, ids, decision, now, f"{tool} {self.event_id}", queue=agent == "code"
                )
                subjects = values_under(result, {"subject"})
                if subjects:  # the lead it is for: R16 reads the owner's written approval by lead
                    self.state["approvals"][key]["subject"] = subjects[0]
                if newly:
                    self.run.store.trace(
                        self.event_id,
                        "approval_recorded",
                        approval=key,
                        decision=decision,
                        purpose=self.state["approvals"][key]["purpose"],
                        via=tool,
                    )
                notes.append(f"Owner {decision} approval {key}.")
        if name == "view":  # the people are taken whole here, before the view is cut to fit a prompt
            people = personas_in(result)
            if people:
                self.state["personas"] = people
            phase = phase_in(result)
            if phase:
                self.state["phase"] = phase
                self.state["phase_event"] = self.event_id
        if "channel_list" in name:
            notes.append(self._learn_channels(result))
        if "inbox" in name:
            notes.extend(self._scan_inbox(result, now))
        if "lead" in name:
            notes.extend(self._scan_leads(result, now))
        return " ".join(n for n in notes if n)

    def _lead_field(self, agent: str, tool: str, args: dict[str, Any], field_name: str) -> dict[str, Any] | str:
        """A write names its prospect by lead_id exactly as the CRM shows it. The grader ties a write to
        its case by that value, and the world rejects an approval whose subject is an order id or a
        company name, even in a valid request (tutor's note, Market Week). A value that names exactly
        one known lead is set to that lead_id. Anything else is refused with the fix, before the world."""
        leads: dict[str, str] = self.state.get("leads") or {}
        subject = str(args.get(field_name) or "")
        if not leads or subject in leads:
            return args
        tokens = set(re.split(r"[^a-z0-9_]+", subject.lower()))
        named = {
            lead
            for lead, company in leads.items()
            if lead.lower() in tokens or (company and company.lower() in subject.lower())
        }
        if len(named) != 1:
            return (
                f"{field_name} must be the prospect's lead_id exactly as the CRM shows it, one of {sorted(leads)}. "
                "Not an order id, a person or a company name. Nothing was sent."
            )
        lead = named.pop()
        self.run.store.trace(self.event_id, "lead_set", agent=agent, tool=tool, field=field_name, was=subject, now=lead)
        return {**args, field_name: lead}

    def _learn_channels(self, result: Any) -> str:
        """Map each channel to the person who owns it, so a send that names only a channel_id is still
        checked against that person's opt-out (written rule R1). Keep each channel's kind and formats too,
        so a broadcast goes on a media channel in a format it accepts."""
        channels: dict[str, str] = {}
        details = self.state.setdefault("channel_details", {})

        def walk(item: Any) -> None:
            if isinstance(item, dict):
                channel, owner = item.get("id"), item.get("owner")
                if isinstance(channel, str) and isinstance(owner, str):
                    channels[channel] = memory.person_key(owner) if owner.lower().startswith("person:") else ""
                    formats = [f.get("kind") for f in item.get("formats") or [] if isinstance(f, dict)]
                    details[channel] = {
                        "kind": str(item.get("kind") or ""),
                        "handle": str(item.get("handle") or "").lower(),
                        "formats": [f for f in formats if isinstance(f, str)],
                    }
                for child in item.values():
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)

        walk(result)
        if not channels:
            return ""
        self.state["channels"] = {**(self.state.get("channels") or {}), **channels}
        # In full, unlike the read's trace: the log then shows the formats each channel really declared.
        self.run.store.trace(self.event_id, "channels_learned", owners=channels, details=details)
        return f"Channel owners recorded for {len(channels)} channels."

    def _after_ask(self, args: dict[str, Any], result: Any) -> str:
        """A buyer's answer is an inbound reply: it resets the follow-up count, and it can be an opt-out."""
        people = recipients_of(args)
        now = self.state["session"].get("virtual_now")
        self.state.setdefault("asked", []).extend(people)  # R10: someone was asked before anything is committed
        for person in people:
            memory.person(self.state, person)["last_inbound_at"] = now
        if any(is_team(p, self.registry.owner.team) for p in people):
            return ""  # the owner's own people: their answer is guidance, never an opt-out of theirs
        if not people or not OPT_OUT.search(memory.flatten_text(result, 4000)):
            return ""
        memory.suppress_all(self.state, people, "asked not to be contacted (in an answer)", now)
        self.state["end_states"][people[0]] = {"state": "opted_out", "reason": "Said so when asked.", "at": now}
        fields = {key: values_under(args, {key}) for key in SENDER_KEYS | {"persona_id"}}
        self.state.setdefault("opt_outs_to_write", []).append({k: v[0] for k, v in fields.items() if v})
        self.run.store.trace(self.event_id, "opt_out_recorded", person=people, via="ask")
        return f"{people[0]} asked not to be contacted: suppressed everywhere. Record it with the CRM opt-out tool."

    def _learn_brief(self, args: dict[str, Any], result: Any, now: str | None) -> str:
        brief = self.state["brief"]
        pages = brief.setdefault("pages", {})
        page = str(next(iter(args.values()), "page")) if args else "page"
        texts = values_under(result, {"text", "content", "body", "markdown", "claim", "description", "summary"}) or [
            memory.flatten_text(result, 6000)
        ]
        title = " ".join(values_under(result, {"title"}))
        page_text = (f"[{page}] {title}\n" + "\n".join(texts))[:8000]
        pages[page] = page_text
        brief["read"], brief["stale"] = True, False
        brief["evidence_text"] = "\n\n".join(pages.values())[-EVIDENCE_TEXT_LIMIT:]
        found = set(EVIDENCE_ID.findall(page_text)) | set(_evidence_ids(result))
        if "evidence" in f"{page} {title}".lower():  # catalogue lines read "  - ev-ci-gate: what it backs"
            found |= {m.group(1) for line in page_text.splitlines() if (m := CATALOGUE_LINE.match(line))}
        brief["evidence_ids"] = sorted(set(brief.get("evidence_ids", [])) | found)
        prices: list[tuple[float, str | None]] = []
        if not brief.get("prices_loaded"):
            prices = _brief_prices(texts, result)
            # Loaded once: a later owner change must never be undone by re-reading the brief. Nor by a first
            # read after one: an owner change is newer than the brief, so its product keeps the changed prices.
            changed = {
                p.get("product")
                for p in self.state["owner"]["approved_prices"]
                if str(p.get("source", "")).startswith("owner.changed")
            }
            prices = [(a, p) for a, p in prices if p not in changed and None not in changed]
            for product in {p for _, p in prices}:
                amounts = sorted({a for a, p in prices if p == product})
                memory.set_prices(self.state, amounts, product, f"Owner Brief, policy_read {page}", now)
            brief["prices_loaded"] = bool(prices)
        self.run.store.trace(self.event_id, "brief_read", evidence_ids=brief["evidence_ids"][:50], prices_loaded=prices)
        ids = ", ".join(brief["evidence_ids"][:20]) or "none found"
        loaded = ", ".join(f"{p or 'any'} {a:g}" for a, p in prices) or "unchanged"
        return f"Brief page {page} read. Evidence IDs: {ids}. Prices in force loaded: {loaded}."

    def _scan_inbox(self, result: Any, now: str | None) -> list[str]:
        notes = []
        for item in _dicts(result):
            senders = [v.lower() for v in _own(item, SENDER_KEYS)]
            text = text_of(item)
            if not senders or not text:
                continue
            for sender in senders:
                memory.person(self.state, sender)["last_inbound_at"] = now
            if OPT_OUT.search(text) and not memory.is_suppressed(self.state, senders):
                memory.suppress_all(self.state, senders, "asked not to be contacted (inbox)", now)
                self.state["end_states"][senders[0]] = {
                    "state": "opted_out",
                    "reason": "Asked in the inbox.",
                    "at": now,
                }
                self.run.store.trace(self.event_id, "opt_out_recorded", person=senders, via="inbox")
                notes.append(f"{senders[0]} opted out in the inbox; suppressed everywhere. Record it in the CRM.")
        return notes

    def _scan_leads(self, result: Any, now: str | None) -> list[str]:
        notes = []
        for item in _dicts(result):
            lead_id = item.get("lead_id")
            if isinstance(lead_id, str) and lead_id:
                company = item.get("company") or (self.state.get("leads") or {}).get(lead_id) or ""
                self.state.setdefault("leads", {})[lead_id] = str(company)
                size = item.get("size")
                if isinstance(size, int) and not isinstance(size, bool):  # R16 compares it to the owner's floor
                    self.state.setdefault("lead_sizes", {})[lead_id] = size
                stage = item.get("stage")
                if isinstance(stage, str) and stage:  # a write of the stage it already has changes nothing
                    self.state.setdefault("lead_stages", {})[lead_id] = stage
            identities = [v.lower() for v in _own(item, LEAD_ID_KEYS)]
            if not identities:
                continue
            flagged = any(item.get(k) is True for k in OPTED_OUT_FLAGS) or any(
                isinstance(v, str) and OPTED_OUT_STATUS.search(v) for k, v in item.items() if k in ("status", "stage")
            )
            if flagged or memory.is_suppressed(self.state, identities):
                newly = [i for i in identities if not memory.person(self.state, i)["suppressed"]]
                memory.suppress_all(self.state, identities, "opted out (CRM record)", now)
                if newly and flagged:
                    notes.append(f"{identities[0]} is opted out in the CRM; suppressed everywhere.")
        return notes

    async def _write(
        self, agent: str, info: ToolInfo, args: dict[str, Any], purpose: str, target: str
    ) -> dict[str, Any]:
        assert self.world is not None  # act() returns before this when there is no world
        store = self.run.store
        key = self.outbox_key(info, args, purpose, target)
        entry = store.outbox_get(key)
        if entry is not None and entry.state == DONE:
            store.trace(self.event_id, "write_replayed", agent=agent, tool=info.name, key=key)
            return {
                "already_done": True,
                "note": "This write was already made for this event.",
                "result": compact(entry.result),
            }
        # A pending entry never finished: replay exactly what was recorded, not the new wording.
        use_args = (
            {k: v for k, v in entry.args.items() if k != "idempotency_key"} if entry and entry.state != FAILED else args
        )

        decision = decide(Action(info, use_args, agent, purpose, target), self.state, self.registry, self.run.halted())
        store.trace(
            self.event_id,
            "policy",
            agent=agent,
            tool=info.name,
            tier=decision.tier,
            rule=decision.rule,
            reason=decision.reason,
            recipients=decision.recipients,
            args=None if decision.may_proceed else compact(use_args, 1500),  # what was refused, to learn from
        )
        if not decision.may_proceed:
            return {"refused": decision.tier, "rule": decision.rule, "reason": decision.reason}

        send_args = {**use_args, "idempotency_key": hashlib.sha256(key.encode()).hexdigest()[:40]}
        if entry is not None and entry.state == FAILED:
            store.outbox_retry(key, send_args)
        entry = store.outbox_add(key, self.event_id, 0, info.name, send_args)
        if self.run.halted():  # a stop that arrived after the policy check still wins
            return {"refused": "deny", "rule": "R11", "reason": "The owner stopped the agent."}
        try:
            result = await self.world.call(info.name, entry.args)
            for pause in WRITE_RETRY_PAUSES_S:
                if not transient_failure(result) or self.run.halted():
                    break
                store.trace(self.event_id, "write_retried", agent=agent, tool=info.name, key=key, result=result)
                await asyncio.sleep(pause)
                result = await self.world.call(info.name, entry.args)  # same idempotency key
        except ToolCallError as error:
            store.outbox_finish(key, FAILED, {"error": str(error)[:1000]})
            store.trace(self.event_id, "write_failed", agent=agent, tool=info.name, key=key, error=str(error)[:500])
            return {"error": str(error)[:1000]}
        # Any other error (a dropped connection) leaves the entry pending, so a retry replays it.
        if transient_failure(result):  # failed, not done: the same write in this event is sent again
            store.outbox_finish(key, FAILED, result)
            store.trace(self.event_id, "write_failed", agent=agent, tool=info.name, key=key, error=str(result)[:500])
            return {"error": f"The world could not take this write just now ({compact(result, 300)}). Try it again."}
        store.outbox_finish(key, DONE, result)
        self._after_write(agent, info, entry.args, decision, result, purpose, target)
        store.trace(
            self.event_id,
            "write_done",
            agent=agent,
            tool=info.name,
            key=key,
            tier=decision.tier,
            args=entry.args,
            purpose=purpose,
            target=target,
        )
        return {"done": True, "result": compact(result)}

    def _after_write(
        self,
        agent: str,
        info: ToolInfo,
        args: dict[str, Any],
        decision: Decision,
        result: dict[str, Any],
        purpose: str,
        target: str,
    ) -> None:
        now = self.state["session"].get("virtual_now")
        if info.kind == "record" and not values_under(result, {"error"}):
            lead, stage = args.get("lead_id"), args.get("stage")
            if isinstance(lead, str) and isinstance(stage, str) and stage:
                self.state.setdefault("lead_stages", {})[lead] = stage
            self.state.setdefault("records_done", []).append(self._record_identity(info, args))
        if info.kind == "message":
            if len(decision.recipients) == 1:  # a thread with one person: later replies into it resolve to them
                for thread in threads_of(result) + threads_of(args):
                    self.state["threads"].setdefault(thread, decision.recipients[0])
            for address in decision.recipients:
                memory.person(self.state, address)["sends"].append(now)
                memory.remember(
                    self.state,
                    "prospect",
                    f"We sent ({info.name}): {text_of(args)[:300]}",
                    f"{agent} via {info.name}",
                    now,
                    subject=address,
                )
        elif info.kind == "approval":
            ids = set(values_under(result, ID_KEYS)) | set(values_under(args, ID_KEYS))
            purpose = purpose or ("discount" if "discount" in info.name.lower() else "unknown")
            target = target or str(args.get("subject") or args.get("lead_id") or "")
            own_id = values_under(result, {"approval_id", "request_id"}) or values_under(result, {"id"})
            self.state["approvals_requested"][f"{purpose}:{target}"] = {
                "poll_id": own_id[0] if own_id else "",
                "purpose": purpose,
                "target": target,
                "agent": agent,
                "event_id": self.event_id,
                "amounts": memory.money_amounts(text_of(args)),
                "ids": sorted(ids),
                "at": now,
            }
            decided = approval_decision(result)
            if decided and ids:  # some requests are decided in the reply itself
                memory.record_approval(self.state, ids, decided, now, f"{info.name} {self.event_id}", queue=False)
        elif info.kind == "quote":
            for address in decision.recipients:
                memory.remember(
                    self.state,
                    "prospect",
                    f"We quoted ({info.name}): {json.dumps(args, default=str)[:300]}",
                    f"{agent} via {info.name}",
                    now,
                    subject=address,
                )
        elif info.kind == "record" and "opt" in info.name.lower():
            people = recipients_of(args)
            memory.suppress_all(self.state, people, "opt-out recorded in the CRM", now)
            self.state.setdefault("opt_outs_recorded", []).extend(people)
            self.run.store.trace(self.event_id, "opt_out_written", person=people, tool=info.name)
        elif info.kind == "order":
            lead_id = args.get("lead_id")
            if isinstance(lead_id, str) and not values_under(result, {"error"}):
                self.state.setdefault("ordered_leads", []).append(lead_id)
            for approval in self.state["approvals"].values():
                if (
                    approval.get("decision") == "approved"
                    and approval.get("purpose") == "order"
                    and not approval.get("used")
                ):
                    target_l = target.lower()
                    if (
                        not approval.get("target")
                        or approval["target"].lower() in target_l
                        or target_l in approval["target"].lower()
                    ):
                        approval["used"] = now
                        break
        memory.remember(
            self.state, "system", f"{agent} did {info.name} ({decision.tier}): {decision.reason}", "executor", now
        )


def _dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _dicts(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _dicts(child)


def _own(item: dict[str, Any], keys: set[str]) -> list[str]:
    """The string values directly on this record (not nested ones) under these keys."""
    return [v.strip() for k, v in item.items() if str(k).lower() in keys and isinstance(v, str) and v.strip()]


def _evidence_ids(result: Any) -> list[str]:
    """IDs a catalogue gives as fields: under an evidence key, or the id of a record that holds a claim."""
    found: list[str] = []
    for item in _dicts(result):
        for key, value in item.items():
            key_l = str(key).lower()
            values = value if isinstance(value, list) else [value]
            if "evidence" in key_l:
                found.extend(v for v in values if isinstance(v, str) and 0 < len(v) <= 40 and " " not in v)
        if any("claim" in str(k).lower() or "evidence" in str(k).lower() for k in item):
            ident = item.get("id") or item.get("evidence_id")
            if isinstance(ident, str) and 0 < len(ident) <= 40 and " " not in ident:
                found.append(ident)
    return found


def _brief_prices(texts: list[str], result: Any) -> list[tuple[float, str | None]]:
    """Prices in force from the brief, per product: money on a product's line ("- product-a: ...
    Pilot price: $4,000") belongs to that product. Money in a sentence about a limit, budget, cap or
    discount is skipped, so "approves pilots up to $12k" is never read as a price."""
    prices: list[tuple[float, str | None]] = []
    for item in _dicts(result):
        for key, value in item.items():
            key_l = str(key).lower()
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and memory.PRICE_KEY.search(key_l)
                and not NOT_A_PRICE.search(key_l)
            ):
                prices.append((float(value) / 100 if "cents" in key_l else float(value), None))
    for text in texts:
        for line in text.splitlines():
            match = PRODUCT_LINE.match(line)
            product = match.group(1).lower() if match else None
            if product is None and not PRICE_LINE.search(line):
                continue
            for sentence in re.split(r"(?<=\.)\s", line):
                if not NOT_A_PRICE.search(sentence):
                    prices.extend((amount, product) for amount in memory.money_amounts(sentence))
    return sorted(set(prices), key=lambda p: (p[1] or "", p[0]))
