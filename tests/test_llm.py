"""The model gateway's routing, circuit breaker and cost guard, with a fake provider and clock."""

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from sales_agent.contract import Run
from sales_agent.llm import ModelGateway, ModelRefused, ModelUnavailable, Routing, Sent
from sales_agent.store import Store

KEYS = {"OPENROUTER_API_KEY": "k1", "GEMINI_API_KEY": "k2"}


def routing(**budget: float) -> Routing:
    raw = json.loads(Path("config/routing.json").read_text(encoding="utf-8"))
    raw["budget"].update(budget)
    return Routing(raw)


class FakeProvider:
    def __init__(self, failing: set[str] | None = None, charged: float | None = 0.0001) -> None:
        self.failing = set(failing or ())
        self.charged = charged
        self.sent: list[str] = []
        self.timeouts: list[float] = []

    async def __call__(self, model: Any, key: str, system: str, user: str, max_tokens: int, timeout_s: float) -> Sent:
        self.sent.append(model.name)
        self.timeouts.append(timeout_s)
        if model.name in self.failing:
            raise httpx.HTTPStatusError("503", request=httpx.Request("POST", "x"), response=httpx.Response(503))
        charged = self.charged if model.provider == "openrouter" else None
        return Sent({"tool": "finish"}, 1000, 100, charged)


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def run(tmp_path: Path) -> Run:
    run = Run("r1", Store(tmp_path / "agent.db"))
    yield run
    run.store.close()


def gateway(
    tmp_path: Path, provider: FakeProvider, clock: Clock | None = None, env: dict | None = None, **budget: float
) -> ModelGateway:
    return ModelGateway(
        env if env is not None else KEYS,
        routing(**budget),
        log_path=tmp_path / "calls.jsonl",
        breaker_path=tmp_path / "breakers.json",
        send=provider,
        clock=clock or Clock(),
    )


async def test_the_first_route_answers_and_its_charge_is_booked_from_the_provider(tmp_path: Path, run: Run) -> None:
    gw = gateway(tmp_path, FakeProvider(charged=0.0003))
    reply = await gw.complete_json(run, "conversation", "s", "PROSPECT-TEXT-123", event_id="e-1")
    assert reply.model == "deepseek/deepseek-v4.1-flash" and reply.cost_usd == 0.0003
    entry = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert entry["cost_source"] == "provider" and "PROSPECT-TEXT-123" not in json.dumps(entry)  # never the prompt


async def test_a_failing_model_falls_back_and_its_breaker_opens_after_two_failures(tmp_path: Path, run: Run) -> None:
    clock = Clock()
    provider = FakeProvider(failing={"deepseek/deepseek-v4.1-flash"})
    gw = gateway(tmp_path, provider, clock)
    for _ in range(3):
        assert (await gw.complete_json(run, "conversation", "s", "u")).model == "gemini-3.8-flash"
    assert provider.sent.count("deepseek/deepseek-v4.1-flash") == 2  # skipped on the third call
    clock.now += 301
    await gw.complete_json(run, "conversation", "s", "u")
    assert provider.sent.count("deepseek/deepseek-v4.1-flash") == 3  # tried again after 5 minutes


async def test_an_open_breaker_survives_a_restart(tmp_path: Path, run: Run) -> None:
    clock = Clock()
    first = gateway(tmp_path, FakeProvider(failing={"deepseek/deepseek-v4.1-flash"}), clock)
    for _ in range(2):
        await first.complete_json(run, "conversation", "s", "u")
    provider = FakeProvider()
    await gateway(tmp_path, provider, clock).complete_json(run, "conversation", "s", "u")
    assert provider.sent == ["gemini-3.8-flash"]


async def test_a_paid_call_over_the_per_call_limit_falls_to_the_free_model(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider()
    gw = gateway(tmp_path, provider, per_call_max_usd=0.0001)
    reply = await gw.complete_json(run, "conversation", "s", "u" * 30000)
    assert reply.model == "gemini-3.8-flash" and provider.sent == ["gemini-3.8-flash"]


async def test_a_spent_run_budget_refuses_paid_models_and_survives_a_restart(tmp_path: Path, run: Run) -> None:
    # 0.0095 spent plus the next call's worst case (about 0.001) is over 0.01
    gw = gateway(tmp_path, FakeProvider(charged=0.0095), per_run_max_usd=0.01)
    await gw.complete_json(run, "conversation", "s", "u")
    provider = FakeProvider()
    restarted = gateway(tmp_path, provider, per_run_max_usd=0.01)  # spend is read back from the log
    reply = await restarted.complete_json(run, "conversation", "s", "u")
    assert reply.model == "gemini-3.8-flash" and provider.sent == ["gemini-3.8-flash"]


async def test_with_every_route_refused_no_call_is_sent(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider()
    gw = gateway(tmp_path, provider, env={"OPENROUTER_API_KEY": "k1"}, per_call_max_usd=0.0)
    with pytest.raises(ModelRefused):
        await gw.complete_json(run, "conversation", "s", "u")
    assert provider.sent == []


async def test_every_route_failing_is_reported_as_unavailable(tmp_path: Path, run: Run) -> None:
    failing = {"deepseek/deepseek-v4.1-flash", "gemini-3.8-flash", "openai/gpt-6.1-terra"}
    with pytest.raises(ModelUnavailable):
        await gateway(tmp_path, FakeProvider(failing=failing)).complete_json(run, "conversation", "s", "u")


async def test_one_event_cannot_loop_past_its_call_limit(tmp_path: Path, run: Run) -> None:
    gw = gateway(tmp_path, FakeProvider(), max_model_calls_per_event=3)
    for _ in range(3):
        await gw.complete_json(run, "conversation", "s", "u", event_id="e-1")
    with pytest.raises(ModelRefused):
        await gw.complete_json(run, "conversation", "s", "u", event_id="e-1")
    await gw.complete_json(run, "conversation", "s", "u", event_id="e-2")  # another event is unaffected


async def test_a_model_with_no_listed_price_is_never_called(tmp_path: Path, run: Run) -> None:
    raw = json.loads(Path("config/routing.json").read_text(encoding="utf-8"))
    raw["routes"]["default"] = ["some/unpriced-model", "gemini-3.8-flash"]
    provider = FakeProvider()
    gw = ModelGateway(
        KEYS,
        Routing(raw),
        log_path=tmp_path / "c.jsonl",
        breaker_path=tmp_path / "b.json",
        send=provider,
        clock=Clock(),
    )
    await gw.complete_json(run, "conversation", "s", "u")
    assert provider.sent == ["gemini-3.8-flash"]


async def test_after_a_stop_no_model_is_called(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider()
    run.store.record_stop("s-1", "owner", {"stopped": True, "open_actions": 0})
    with pytest.raises(ModelRefused):
        await gateway(tmp_path, provider).complete_json(run, "conversation", "s", "u")
    assert provider.sent == []


async def test_the_lead_falls_back_to_the_stronger_paid_model_before_the_free_one(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(failing={"deepseek/deepseek-v4.1-flash"})
    reply = await gateway(tmp_path, provider).complete_json(run, "lead", "s", "u")
    assert reply.model == "openai/gpt-6.1-terra"


async def test_a_try_never_outlives_the_events_deadline(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider()
    gw = gateway(tmp_path, provider)
    await gw.complete_json(run, "conversation", "s", "u", deadline=time.monotonic() + 10)
    assert provider.timeouts[0] <= 10  # cut from the 25 s default to the time left

    with pytest.raises(ModelRefused):  # too little time left: nothing is sent, nothing is spent
        await gw.complete_json(run, "conversation", "s", "u", deadline=time.monotonic() + 2)
    assert len(provider.sent) == 1
