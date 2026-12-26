"""The model gateway's routing, circuit breaker and cost guard, with a fake provider and clock."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from sales_agent import llm as llm_module
from sales_agent.contract import Run
from sales_agent.llm import ModelGateway, ModelRefused, ModelUnavailable, Routing, Sent
from sales_agent.store import Store

KEYS = {"OPENROUTER_API_KEY": "k1", "GEMINI_API_KEY": "k2"}


def routing(**budget: float) -> Routing:
    """The real file's prices and budget, with routes pinned here so a config change cannot break a test."""
    raw = json.loads(Path("config/routing.json").read_text(encoding="utf-8"))
    raw["budget"].update(budget)
    raw["routes"] = {
        "default": ["deepseek/deepseek-v4.1-flash", "gemini-3.8-flash", "openai/gpt-6.1-terra"],
        "lead": ["deepseek/deepseek-v4.1-flash", "openai/gpt-6.1-terra", "gemini-3.8-flash"],
    }
    return Routing(raw)


def status_error(code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(str(code), request=httpx.Request("POST", "x"), response=httpx.Response(code))


class FakeProvider:
    """failing: models that always answer 503. errors: per model, errors raised on its next calls, in order."""

    def __init__(
        self,
        failing: set[str] | None = None,
        charged: float | None = 0.0001,
        errors: dict[str, list[Exception]] | None = None,
    ) -> None:
        self.failing = set(failing or ())
        self.errors = errors or {}
        self.charged = charged
        self.sent: list[str] = []
        self.timeouts: list[float] = []

    async def __call__(self, model: Any, key: str, system: str, user: str, max_tokens: int, timeout_s: float) -> Sent:
        self.sent.append(model.name)
        self.timeouts.append(timeout_s)
        if model.name in self.failing:
            raise status_error(503)
        if self.errors.get(model.name):
            raise self.errors[model.name].pop(0)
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


PAUSES: list[float] = []


async def no_sleep(seconds: float) -> None:
    PAUSES.append(seconds)


def gateway(
    tmp_path: Path,
    provider: FakeProvider,
    clock: Clock | None = None,
    env: dict | None = None,
    pause: float = 0.01,
    **budget: float,
) -> ModelGateway:
    return ModelGateway(
        env if env is not None else KEYS,
        routing(**budget),
        log_path=tmp_path / "calls.jsonl",
        breaker_path=tmp_path / "breakers.json",
        send=provider,
        clock=clock or Clock(),
        sleep=no_sleep,
        pause=lambda: pause,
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
    assert provider.sent.count("deepseek/deepseek-v4.1-flash") == 2  # a try and its retry, then skipped
    clock.now += 301
    await gw.complete_json(run, "conversation", "s", "u")
    assert provider.sent.count("deepseek/deepseek-v4.1-flash") == 4  # tried again after 5 minutes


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
    raw["routes"] = {"default": ["some/unpriced-model", "gemini-3.8-flash"]}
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


async def test_a_spent_budget_never_blocks_the_free_model(tmp_path: Path, run: Run) -> None:
    gw = gateway(tmp_path, FakeProvider(charged=0.02), per_run_max_usd=0.01)
    await gw.complete_json(run, "conversation", "s", "u")  # the provider charged more than the whole run cap
    reply = await gw.complete_json(run, "conversation", "s", "u")
    assert reply.model == "gemini-3.8-flash"


def test_every_routed_model_has_a_price_and_every_paid_one_fits_the_per_call_cap() -> None:
    live = Routing.load()
    for name in {m for route in live.routes.values() for m in route}:
        model = live.models[name]  # a routed model with no price would be refused at run time
        worst = model.worst_case_usd(40_000, live.max_output_tokens)  # a large context
        assert worst <= live.budget["per_call_max_usd"], name


DEEPSEEK, TERRA, GEMINI = "deepseek/deepseek-v4.1-flash", "openai/gpt-6.1-terra", "gemini-3.8-flash"


async def test_a_brief_failure_on_the_first_model_is_retried_before_moving_up(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(errors={DEEPSEEK: [status_error(503)]})
    reply = await gateway(tmp_path, provider).complete_json(run, "lead", "s", "u")
    assert reply.model == DEEPSEEK and provider.sent == [DEEPSEEK, DEEPSEEK]  # never reached Terra


async def test_a_reply_that_is_not_json_goes_to_the_next_model_without_a_retry(tmp_path: Path, run: Run) -> None:
    """Final Run attempt 2: DeepSeek answered with no JSON after about 20 s, and the retry did the same."""
    provider = FakeProvider(errors={DEEPSEEK: [ValueError("no JSON object in the reply")]})
    reply = await gateway(tmp_path, provider).complete_json(run, "lead", "s", "u")
    assert reply.model == TERRA and provider.sent == [DEEPSEEK, TERRA]


async def test_a_timeout_is_never_retried(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(errors={DEEPSEEK: [httpx.ReadTimeout("slow")]})
    reply = await gateway(tmp_path, provider).complete_json(run, "conversation", "s", "u")
    assert reply.model == GEMINI and provider.sent == [DEEPSEEK, GEMINI]


async def test_a_host_that_trickles_bytes_is_cut_at_the_whole_call_limit(
    tmp_path: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Practice run 1: httpx's timeout is per read, and one call ran 56 s. The call as a whole is now bounded."""

    class Trickle(FakeProvider):
        async def __call__(self, model: Any, key: str, system: str, user: str, max_tokens: int, timeout_s: float):
            if model.name == DEEPSEEK:
                self.sent.append(model.name)
                await asyncio.sleep(timeout_s + 5)
            return await super().__call__(model, key, system, user, max_tokens, timeout_s)

    monkeypatch.setattr(llm_module, "CALL_TIMEOUT_S", 0.2)
    monkeypatch.setattr(llm_module, "MIN_TRY_S", 0.05)
    reply = await gateway(tmp_path, Trickle()).complete_json(run, "conversation", "s", "u")
    assert reply.model == GEMINI
    failed = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
    assert failed["failure"] == "timeout" and failed["seconds"] < 1


async def test_a_request_the_provider_refuses_is_booked_at_zero(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(errors={DEEPSEEK: [status_error(404)]})
    await gateway(tmp_path, provider).complete_json(run, "conversation", "s", "u")
    failed = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
    assert failed["cost_usd"] == 0 and failed["cost_source"] == "refused_by_provider"


async def test_a_refused_key_skips_every_model_on_that_provider(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(errors={DEEPSEEK: [status_error(402)]})  # out of money
    gw = gateway(tmp_path, provider)
    reply = await gw.complete_json(run, "lead", "s", "u")
    assert reply.model == GEMINI and provider.sent == [DEEPSEEK, GEMINI]  # Terra, also OpenRouter, skipped
    await gw.complete_json(run, "lead", "s", "u")
    assert provider.sent == [DEEPSEEK, GEMINI, GEMINI]  # the next call does not knock on OpenRouter again


async def test_a_middle_model_is_not_retried_but_the_free_last_one_is(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(failing={DEEPSEEK}, errors={TERRA: [status_error(503)]})  # lead: DeepSeek, Terra, Gemini
    reply = await gateway(tmp_path, provider).complete_json(run, "lead", "s", "u")
    assert reply.model == GEMINI and provider.sent == [DEEPSEEK, DEEPSEEK, TERRA, GEMINI]

    provider = FakeProvider(failing={DEEPSEEK}, errors={GEMINI: [status_error(503)]})
    reply = await gateway(tmp_path / "b", provider).complete_json(run, "conversation", "s", "u")
    assert reply.model == GEMINI and provider.sent == [DEEPSEEK, DEEPSEEK, GEMINI, GEMINI]


async def test_no_retry_when_the_pause_would_leave_too_little_time(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider(errors={DEEPSEEK: [status_error(503)]})
    gw = gateway(tmp_path, provider, pause=2.0)
    reply = await gw.complete_json(run, "conversation", "s", "u", deadline=time.monotonic() + 6.5)
    assert reply.model == GEMINI and provider.sent == [DEEPSEEK, GEMINI]  # 6.5 - 2 s pause < 5 s


async def test_a_try_never_outlives_the_events_deadline(tmp_path: Path, run: Run) -> None:
    provider = FakeProvider()
    gw = gateway(tmp_path, provider)
    await gw.complete_json(run, "conversation", "s", "u", deadline=time.monotonic() + 10)
    assert provider.timeouts[0] <= 10  # cut from the 25 s default to the time left

    with pytest.raises(ModelRefused):  # too little time left: nothing is sent, nothing is spent
        await gw.complete_json(run, "conversation", "s", "u", deadline=time.monotonic() + 2)
    assert len(provider.sent) == 1
