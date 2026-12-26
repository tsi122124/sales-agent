"""The agent's work for delivered events.

Each call first finishes any events an earlier call had to defer, oldest first, then the
new one. This first version records each event in the run's checkpoint and traces it, and
takes no action in the world. The lead agent and specialists come next, behind process().
"""

from typing import Any

from sales_agent.contract import Outcome, Run


async def process(run: Run, args: dict[str, Any]) -> str:
    """Do the work for one event and return a one-line summary."""
    state, _version = run.store.load_state()
    seen = state.setdefault("events_seen", {})
    seen[args["kind"]] = seen.get(args["kind"], 0) + 1
    state["virtual_now"] = args.get("virtual_now", state.get("virtual_now"))
    run.store.save_state(state)
    run.store.trace(args["event_id"], "event_recorded", event_kind=args["kind"], virtual_now=args.get("virtual_now"))
    return f"Recorded {args['kind']}. No world action in this version."


async def handle_event(run: Run, args: dict[str, Any], _seconds_left: float) -> Outcome:
    for pending in run.store.pending_events():
        if pending["event_id"] == args["event_id"]:
            continue
        try:
            await process(run, pending)
        except Exception:
            run.store.pending_failed(pending["event_id"])
            raise
        run.store.pending_done(pending["event_id"])
        run.store.trace(pending["event_id"], "deferred_event_finished", by_event=args["event_id"])
    return Outcome("handled", await process(run, args))
