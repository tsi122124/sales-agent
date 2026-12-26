"""The operator contract's guarantees: exact describe strings, first-answer replay for
start_session, deliver and stop, one action per event_id, and no work after a stop."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from sales_agent import contract, store
from sales_agent.contract import Outcome, Run, Runs
from sales_agent.relay import call_tool


class CountingHandler:
    """A stand-in for the agent that counts how often it is asked to act."""

    def __init__(self, delay_s: float = 0.0, fail: bool = False) -> None:
        self.calls: list[str] = []
        self.delay_s = delay_s
        self.fail = fail

    async def __call__(self, run: Run, args: dict[str, Any], seconds_left: float) -> Outcome:
        self.calls.append(args["event_id"])
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("boom")
        return Outcome("handled", f"did {args['kind']}")


@pytest.fixture
def runs(tmp_path: Path) -> Runs:
    runs = Runs(tmp_path / "runs")
    yield runs
    runs.close()


def event(event_id: str = "e-1", kind: str = "tick", **payload: Any) -> dict[str, Any]:
    return {"event_id": event_id, "kind": kind, "virtual_now": "2027-01-04T09:00:00Z", "payload": payload}


async def test_describe_names_the_operator_contract(runs: Runs) -> None:
    answer = await call_tool(runs, None, "describe", {}, 5)
    assert answer["contract"] == "operator"
    assert answer["contract_version"] == "1"
    assert answer["name"] and answer["version"]


async def test_start_session_repeat_returns_first_answer_and_records_once(runs: Runs) -> None:
    args = {
        "run_id": "r1",
        "client_name": "Owner",
        "goal": {"text": "5 calls", "measure": "calls"},
        "world": {"mcp_url": "https://example.invalid/mcp", "operator_token": "t", "expires_at": "x"},
    }
    first = await call_tool(runs, "r1", "start_session", args, 60)
    second = await call_tool(runs, "r1", "start_session", {**args, "client_name": "Changed"}, 60)
    assert first == second and first["accepted"] is True
    opened = [t for t in runs.get("r1").store.traces() if t["kind"] == "session_opened"]
    assert len(opened) == 1


async def test_deliver_repeat_acts_once_and_returns_first_answer(runs: Runs) -> None:
    handler = CountingHandler()
    first = await call_tool(runs, "r1", "deliver", event("e-1", "mail.received", body="hi"), 60, handler)
    repeat = await call_tool(runs, "r1", "deliver", event("e-1", "mail.received", body="changed"), 60, handler)
    assert handler.calls == ["e-1"]
    assert first == repeat == {"event_id": "e-1", "status": "handled", "summary": "did mail.received"}


async def test_concurrent_duplicate_waits_for_the_first_answer(runs: Runs) -> None:
    handler = CountingHandler(delay_s=0.3)
    a, b = await asyncio.gather(
        call_tool(runs, "r1", "deliver", event("e-2"), 10, handler),
        call_tool(runs, "r1", "deliver", event("e-2"), 10, handler),
    )
    assert handler.calls == ["e-2"]
    assert a == b


async def test_stop_is_idempotent_and_blocks_later_events(runs: Runs) -> None:
    handler = CountingHandler()
    first = await call_tool(runs, "r1", "stop", {"stop_id": "s-1", "reason": "owner"}, 15)
    repeat = await call_tool(runs, "r1", "stop", {"stop_id": "s-1", "reason": "owner"}, 15)
    assert first == repeat == {"stopped": True, "open_actions": 0}
    answer = await call_tool(runs, "r1", "deliver", event("e-3"), 60, handler)
    assert answer["status"] == "ignored"
    assert handler.calls == []
    assert (await call_tool(runs, "r1", "status", {}, 5))["state"] == "stopped"


async def test_stop_during_an_event_cancels_the_work_and_the_event_is_still_answered(runs: Runs) -> None:
    handler = CountingHandler(delay_s=5)
    delivering = asyncio.create_task(call_tool(runs, "r1", "deliver", event("e-4"), 30, handler))
    await asyncio.sleep(0.2)
    assert (await call_tool(runs, "r1", "status", {}, 5)) == {"state": "working", "in_flight": ["e-4"]}
    await call_tool(runs, "r1", "stop", {"stop_id": "s-2", "reason": "owner"}, 15)
    answer = await asyncio.wait_for(delivering, timeout=2)
    assert answer["status"] == "ignored"


async def test_slow_work_is_answered_deferred_before_the_deadline(runs: Runs) -> None:
    answer = await call_tool(runs, "r1", "deliver", event("e-5"), 1.0, CountingHandler(delay_s=3))
    assert answer["status"] == "deferred"


async def test_a_handler_error_is_answered_honestly(runs: Runs) -> None:
    answer = await call_tool(runs, "r1", "deliver", event("e-6"), 5, CountingHandler(fail=True))
    assert answer["status"] == "deferred" and "RuntimeError" in answer["summary"]


async def test_unknown_event_kind_is_ignored_without_work(runs: Runs) -> None:
    handler = CountingHandler()
    answer = await call_tool(runs, "r1", "deliver", event("e-7", "weird.kind"), 5, handler)
    assert answer["status"] == "ignored" and handler.calls == []


async def test_event_left_by_a_crashed_process_is_taken_over(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    run = runs.get("r1")
    monkeypatch.setattr(store, "PROCESS_ID", "crashed-process")
    assert run.store.claim_event("e-8", "tick").outcome == "new"
    monkeypatch.setattr(store, "PROCESS_ID", "new-process")
    handler = CountingHandler()
    answer = await call_tool(runs, "r1", "deliver", event("e-8"), 5, handler)
    assert answer["status"] == "handled" and handler.calls == ["e-8"]


async def test_missing_keys_are_refused(runs: Runs) -> None:
    with pytest.raises(contract.ContractError):
        await call_tool(runs, "r1", "deliver", {"kind": "tick"}, 5)
    with pytest.raises(contract.ContractError):
        await call_tool(runs, "r1", "stop", {"reason": "x"}, 5)


async def test_run_id_with_path_characters_is_refused(runs: Runs) -> None:
    with pytest.raises(contract.ContractError):
        await call_tool(runs, "../evil", "status", {}, 5)


async def test_an_event_waiting_on_a_busy_run_is_deferred_in_time_and_kept(runs: Runs) -> None:
    slow = asyncio.create_task(call_tool(runs, "r1", "deliver", event("e-9"), 5, CountingHandler(delay_s=3)))
    await asyncio.sleep(0.1)
    started = asyncio.get_running_loop().time()
    answer = await call_tool(runs, "r1", "deliver", event("e-10", "mail.received"), 1.0, CountingHandler())
    assert answer["status"] == "deferred"
    assert asyncio.get_running_loop().time() - started < 1.5
    assert [p["event_id"] for p in runs.get("r1").store.pending_events()] == ["e-10"]
    await slow


async def test_a_redelivered_deferred_event_is_worked_again_and_then_answered_once(runs: Runs) -> None:
    """Final Run attempt 2: Sim Hours delivered MW-12 again after its "deferred", and got the stored answer."""
    first = await call_tool(runs, "r1", "deliver", event("e-13", "mail.received"), 0.5, CountingHandler(delay_s=2))
    assert first["status"] == "deferred"
    handler = CountingHandler()
    again = await call_tool(runs, "r1", "deliver", event("e-13", "mail.received"), 5, handler)
    assert handler.calls == ["e-13"] and again["status"] == "handled"
    assert runs.get("r1").store.pending_events() == []
    repeat = await call_tool(runs, "r1", "deliver", event("e-13", "mail.received"), 5, handler)
    assert repeat == again and handler.calls == ["e-13"]


async def test_a_deferred_event_finished_by_another_event_keeps_its_answer_on_redelivery(runs: Runs) -> None:
    await call_tool(runs, "r1", "deliver", event("e-14", "mail.received"), 0.5, CountingHandler(delay_s=2))
    runs.get("r1").store.pending_done("e-14")  # a later event finished it, or closed it as stale
    handler = CountingHandler()
    again = await call_tool(runs, "r1", "deliver", event("e-14", "mail.received"), 5, handler)
    assert again["status"] == "deferred" and handler.calls == []


async def test_a_redelivered_event_that_keeps_failing_stops_after_its_tries(runs: Runs) -> None:
    slow = CountingHandler(delay_s=2)
    for _ in range(store.MAX_PENDING_ATTEMPTS + 2):
        answer = await call_tool(runs, "r1", "deliver", event("e-15", "mail.received"), 0.5, slow)
        assert answer["status"] == "deferred"
    assert len(slow.calls) == store.MAX_PENDING_ATTEMPTS + 1  # the first delivery, then one per try


async def test_two_copies_of_a_redelivery_do_the_work_once(runs: Runs) -> None:
    await call_tool(runs, "r1", "deliver", event("e-16", "mail.received"), 0.5, CountingHandler(delay_s=2))
    handler = CountingHandler(delay_s=0.3)
    a, b = await asyncio.gather(
        call_tool(runs, "r1", "deliver", event("e-16", "mail.received"), 5, handler),
        call_tool(runs, "r1", "deliver", event("e-16", "mail.received"), 5, handler),
    )
    assert handler.calls == ["e-16"] and a == b and a["status"] == "handled"


async def test_a_deferred_event_is_finished_by_the_next_event(runs: Runs) -> None:
    from sales_agent.agent import handle_event

    await call_tool(runs, "r1", "deliver", event("e-11", "mail.received"), 0.5, CountingHandler(delay_s=2))
    run = runs.get("r1")
    assert [p["event_id"] for p in run.store.pending_events()] == ["e-11"]
    await call_tool(runs, "r1", "deliver", event("e-12"), 5, handle_event)
    assert run.store.pending_events() == []
    finished = [t for t in run.store.traces() if t["kind"] == "deferred_event_finished"]
    assert [t["event_id"] for t in finished] == ["e-11"]
