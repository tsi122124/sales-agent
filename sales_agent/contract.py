"""Operator contract v1 (operator@1.0.0): the five tools Sim Hours calls on the agent.

Handlers take the call's arguments as a dict and return the output dict the contract names.
They do not know how the call arrived (relay or https). Optional output fields are left out
rather than sent as null, because Sim Hours checks every answer against the tool's schema.
"""

import asyncio
import logging
import re
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sales_agent.config import KILL_SWITCH, RUNS_DIR
from sales_agent.store import Store

CONTRACT = "operator"
CONTRACT_VERSION = "1"
AGENT_NAME = "tsion-sales-agent"
AGENT_VERSION = "0.1.0"
REPO_URL = "https://github.com/tsi122124/sales-agent"

EVENT_KINDS = {
    "tick",
    "mail.received",
    "chat.message",
    "approval.decided",
    "owner.changed",
    "call.updated",
    "delivery.updated",
}
NO_RUN = "no-run"  # Check contract calls may carry no run_id
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
BUSY_POLL_S = 0.25
SUMMARY_LIMIT = 2000

log = logging.getLogger("contract")


class ContractError(Exception):
    """A call the agent refuses. The code goes back to Sim Hours as the error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Outcome:
    """What the agent did with one event."""

    status: str  # handled, deferred, ignored or accepted
    summary: str


@dataclass
class Run:
    """Everything that belongs to one Sim Hours run, kept apart from every other run."""

    run_id: str
    store: Store
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    working: set[str] = field(default_factory=set)
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)

    def halted(self) -> bool:
        """True after the owner's stop for this run, or while the global kill switch is on."""
        return KILL_SWITCH.exists() or self.store.is_stopped()


# The agent's work for one event: (run, deliver args, seconds left) -> outcome.
EventHandler = Callable[[Run, dict[str, Any], float], Coroutine[Any, Any, Outcome]]
SessionPreparer = Callable[[Run, float], Coroutine[Any, Any, None]]


class Runs:
    """Opens each run's store under workdir/runs/<run_id> on first use."""

    def __init__(self, runs_dir: Path = RUNS_DIR) -> None:
        self.runs_dir = runs_dir
        self._runs: dict[str, Run] = {}

    def get(self, run_id: str | None) -> Run:
        key = run_id or NO_RUN
        if not RUN_ID_PATTERN.fullmatch(key):
            # The run id becomes a folder name, so anything but letters, digits, _ and - is refused.
            raise ContractError("invalid_args", "run_id has unexpected characters")
        if key not in self._runs:
            self._runs[key] = Run(key, Store(self.runs_dir / key / "agent.db"))
        return self._runs[key]

    def close(self) -> None:
        for run in self._runs.values():
            run.store.close()


def _require(args: dict[str, Any], *names: str) -> None:
    missing = [name for name in names if not args.get(name)]
    if missing:
        raise ContractError("invalid_args", f"missing: {', '.join(missing)}")


def describe(_args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "contract": CONTRACT,
        "contract_version": CONTRACT_VERSION,
        "name": AGENT_NAME,
        "version": AGENT_VERSION,
        "repo_url": REPO_URL,
    }


def start_session(run: Run, args: dict[str, Any]) -> dict[str, Any]:
    """Open the run once. A repeat with the same run_id gets the first answer and does nothing new."""
    _require(args, "run_id")
    answer = {"accepted": True, "message": f"Session {args['run_id']} opened. The agent acts on delivered events."}
    stored, created = run.store.record_session(args["run_id"], args, answer)
    if created:
        run.store.trace(
            "start_session",
            "session_opened",
            client_name=args.get("client_name", ""),
            goal=args.get("goal"),
            virtual_now=args.get("virtual_now"),
        )
    return stored


async def deliver(run: Run, args: dict[str, Any], deadline_s: float, handler: EventHandler) -> dict[str, Any]:
    """Handle one event exactly once per event_id.

    The event_id is claimed before any work. A repeat gets the stored first answer. A repeat
    that arrives while the first copy is still running waits for that answer. The one exception
    is an answer of "deferred": that said the work is not done, so a redelivery resumes it.
    """
    _require(args, "event_id", "kind")
    event_id = args["event_id"]
    give_up_at = time.monotonic() + deadline_s

    while True:
        claim = run.store.claim_event(event_id, args["kind"])
        if claim.outcome == "done":
            assert claim.answer is not None
            return claim.answer
        if claim.outcome == "new":
            break
        if time.monotonic() >= give_up_at:
            raise ContractError("in_progress", "the first copy of this event is still being handled")
        await asyncio.sleep(BUSY_POLL_S)

    run.working.add(event_id)
    try:
        outcome = await _handle(run, args, give_up_at, handler)
    except BaseException:
        # A cancellation (a dropped relay connection) frees the claim, so Sim Hours' retry can
        # do the work. The outbox keeps any write already made from happening twice.
        run.store.release_event(event_id)
        raise
    finally:
        run.working.discard(event_id)

    answer = {"event_id": event_id, "status": outcome.status, "summary": outcome.summary[:SUMMARY_LIMIT]}
    run.store.finish_event(event_id, answer)
    run.store.trace(event_id, "event_answered", event_kind=args["kind"], status=outcome.status, summary=outcome.summary)
    return answer


async def _handle(run: Run, args: dict[str, Any], give_up_at: float, handler: EventHandler) -> Outcome:
    if run.halted():
        return Outcome("ignored", "Stopped by the owner. The agent makes no more writes.")
    if args["kind"] not in EVENT_KINDS:
        return Outcome("ignored", f"Event kind {args['kind']} is not one this agent handles.")
    outcome = await _run_handler(run, args, give_up_at, handler)
    if outcome.status == "deferred":
        # Kept, so the agent comes back to it on a later event, or on its redelivery, instead of losing it.
        run.store.defer_event(args)
    else:
        run.store.pending_done(args["event_id"])  # a redelivered deferred event that is now finished
    return outcome


async def _run_handler(run: Run, args: dict[str, Any], give_up_at: float, handler: EventHandler) -> Outcome:
    # One event at a time per run: the run's state has a single writer. The wait for the
    # lock is bounded too, so a busy run never makes another event miss its deadline.
    try:
        async with asyncio.timeout(max(give_up_at - time.monotonic(), 0.1)):
            await run.lock.acquire()
    except TimeoutError:
        return Outcome(
            "deferred", "Another event of this run was still being handled. This one is kept for the next event."
        )
    try:
        seconds_left = give_up_at - time.monotonic()
        # The work runs as its own task so a stop can cancel it while this event still gets an answer.
        work = asyncio.create_task(handler(run, args, seconds_left))
        run.tasks.add(work)
        try:
            return await asyncio.wait_for(work, timeout=max(seconds_left, 1.0))
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if work.cancelled() and run.halted() and current is not None and current.cancelling() == 0:
                return Outcome("ignored", "Stopped by the owner during this event. No further writes were made.")
            raise
        except TimeoutError:
            return Outcome("deferred", "Ran out of time for this event. It is kept and picked up on the next event.")
        except ContractError:
            raise
        except Exception as error:  # every event still gets an honest answer
            log.exception("handler failed on %s", args["event_id"])
            run.store.trace(args["event_id"], "handler_error", error=repr(error))
            return Outcome(
                "deferred", f"Internal error ({type(error).__name__}). Logged, and the event is kept for a retry."
            )
        finally:
            run.tasks.discard(work)
    finally:
        run.lock.release()


def status(run: Run, _args: dict[str, Any] | None = None) -> dict[str, Any]:
    """The agent's state, read without waiting on any run lock so it always answers fast."""
    if run.halted():
        state = "stopped"
    elif run.working:
        state = "working"
    else:
        state = "idle"
    return {"state": state, "in_flight": sorted(run.working)}


def stop(run: Run, args: dict[str, Any]) -> dict[str, Any]:
    """The owner's kill switch for this run. Recorded first, so every later write check sees it.
    Running event tasks are cancelled. A repeat with the same stop_id gets the first answer."""
    _require(args, "stop_id")
    answer = {"stopped": True, "open_actions": run.store.open_actions()}
    stored = run.store.record_stop(args["stop_id"], str(args.get("reason", "")), answer)
    for task in list(run.tasks):
        task.cancel()
    run.store.trace("stop", "stopped", stop_id=args["stop_id"], reason=args.get("reason", ""))
    return stored
