"""The one door every model call goes through: routing, a circuit breaker and a cost guard.

Routing (config/routing.json) names the models to try, in order, per agent. The order comes
from my own Week 2 call log, not from rankings I could not verify.

Before each try, in order:
1. The stop. After the owner's stop no model is called (R11).
2. The key. A model whose provider has no key is skipped.
3. The circuit breaker. A model that failed twice in a row is skipped for 5 minutes, so a
   provider that is down does not cost every step a slow failure. Its state is kept on disk,
   so a restart does not forget an outage.
4. The cost guard. A model with no listed price is never called (fail closed). The call's
   worst case (estimated prompt tokens plus the output cap, at list price) must fit under the
   per-call limit, and spend plus calls in flight plus this worst case must stay under the
   run, day and total limits. A refused paid model falls through to a free one.
5. The loop guard. One event may make at most max_model_calls_per_event calls.
6. The event's deadline. Each try's timeout is cut to the time left, and no try starts with
   under MIN_TRY_S left, so a fallback never runs past the moment the event must be answered.

A failed try is sorted by kind, and the kind decides what happens next (the Retry pattern:
retry only faults that are likely to pass, a bounded number of times, after a random pause):
- transient (429, 5xx, a dropped connection): retried once after a 0.5 to 1.5 s pause, but only
  on the route's first model or a free one. A retry there costs far less than moving up to a
  stronger model. A middle model is not retried, since moving on is cheaper than paying for it twice.
- malformed (a reply with no valid JSON): never retried, the next model is tried. In Final Run
  attempt 2 DeepSeek answered with no JSON after about 20 s, twice in a row on the same step: the
  same prompt to the same model gave the same truncated reply, and the retry cost the event's time.
- timeout: never retried. A second wait would use up the event's whole deadline.
- blocked (401, 402, 403): the key is refused, so every model on that provider would fail the
  same way. The provider is skipped for open_seconds and the call goes to the next provider.
- rejected (any other 4xx): this model cannot take this request. The next model is tried.
Every failure counts toward the model's circuit breaker, retries included.

Every try, sent, refused or failed, is appended to workdir/model_calls.jsonl with run, event,
agent, model, tokens, cost and where the cost came from, never the prompt, because prompts
carry prospects' text. Spend is read back from that file, so a restart does not reset it.
"""

import asyncio
import json
import logging
import random
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

import httpx

from sales_agent.config import ROOT
from sales_agent.contract import Run

log = logging.getLogger("llm")

ROUTING_FILE = ROOT / "config" / "routing.json"
SPEND_LOG = ROOT / "workdir" / "model_calls.jsonl"
BREAKER_FILE = ROOT / "workdir" / "breakers.json"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CALL_TIMEOUT_S = 25.0
MIN_TRY_S = 5.0  # a try with less time than this left would be cut off, and a paid one wasted
CHARS_PER_TOKEN = 3  # real tokenizers average about 4 for English; 3 overestimates, the safe side
RETRY_PAUSE_S = (0.5, 1.5)  # random, so many clients retrying at once do not hit the provider together
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
KEY_REFUSED_STATUS = {401, 402, 403}
# TimeoutError is the whole-call limit below. httpx's own timeout limits each read, not the call,
# and a slow host trickling bytes ran one call to 56 s in the first practice run.
SEND_ERRORS = (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError)


def failure_kind(error: Exception) -> str:
    """transient, malformed, timeout, blocked or rejected: see the module docstring for what each leads to."""
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return "timeout"
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in KEY_REFUSED_STATUS:
            return "blocked"
        return "transient" if status in RETRYABLE_STATUS else "rejected"
    if isinstance(error, httpx.TransportError):
        return "transient"  # the connection dropped or was refused
    if isinstance(error, httpx.HTTPError):
        return "rejected"
    return "malformed"  # ValueError, KeyError, IndexError: the reply came back but holds no usable JSON


class ModelRefused(Exception):
    """No call was sent: a stop, no key, an open breaker, the budget, or the loop guard."""


class ModelUnavailable(Exception):
    """Every route that was tried failed."""


@dataclass(frozen=True)
class Model:
    name: str
    provider: str
    key_env: str
    usd_per_m_input: float
    usd_per_m_output: float
    # Extra request fields for this model, such as {"reasoning": {"effort": "low"}}: at its default
    # effort a reasoning model can think for over a minute before answering, past our deadline.
    request: dict[str, Any] = field(default_factory=dict)

    @property
    def is_free(self) -> bool:
        return self.usd_per_m_input == 0 and self.usd_per_m_output == 0

    def worst_case_usd(self, prompt_chars: int, max_output_tokens: int) -> float:
        tokens_in = prompt_chars / CHARS_PER_TOKEN
        return (tokens_in * self.usd_per_m_input + max_output_tokens * self.usd_per_m_output) / 1_000_000

    def cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.usd_per_m_input + tokens_out * self.usd_per_m_output) / 1_000_000


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class Sent:
    """What a provider returned: the parsed JSON, tokens, and the charge if it reported one."""

    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    charged_usd: float | None


Send = Callable[[Model, str, str, str, int, float], Awaitable[Sent]]


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data


class Routing:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.budget: dict[str, float] = raw["budget"]
        self.breaker: dict[str, float] = raw["breaker"]
        self.max_output_tokens = int(raw["max_output_tokens"])
        self.routes: dict[str, list[str]] = raw["routes"]
        self.models: dict[str, Model] = {}
        for name, spec in raw["models"].items():
            provider = spec["provider"]
            self.models[name] = Model(
                name,
                provider,
                raw["providers"][provider]["key_env"],
                float(spec["usd_per_m_input"]),
                float(spec["usd_per_m_output"]),
                dict(spec.get("request") or {}),
            )

    @classmethod
    def load(cls, path: Path = ROUTING_FILE) -> "Routing":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def route_for(self, agent: str) -> list[str]:
        return self.routes.get(agent, self.routes["default"])


class Breakers:
    """Per-model failure streaks, kept on disk so an outage survives a restart."""

    def __init__(self, path: Path, failures_to_open: int, open_seconds: float, clock: Callable[[], float]) -> None:
        self.path = path
        self.failures_to_open = failures_to_open
        self.open_seconds = open_seconds
        self.clock = clock
        self.state: dict[str, dict[str, float]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state), encoding="utf-8")

    def is_open(self, model: str) -> bool:
        return self.state.get(model, {}).get("open_until", 0.0) > self.clock()

    def success(self, model: str) -> None:
        if model in self.state:
            self.state.pop(model)
            self._save()

    def failure(self, model: str) -> None:
        entry = self.state.setdefault(model, {"failures": 0, "open_until": 0.0})
        entry["failures"] += 1
        if entry["failures"] >= self.failures_to_open:
            entry["open_until"] = self.clock() + self.open_seconds
            entry["failures"] = 0
        self._save()


class ModelGateway:
    def __init__(
        self,
        env: dict[str, str],
        routing: Routing | None = None,
        log_path: Path = SPEND_LOG,
        breaker_path: Path = BREAKER_FILE,
        send: Send | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        pause: Callable[[], float] = lambda: random.uniform(*RETRY_PAUSE_S),
    ) -> None:
        self.env = env
        self.routing = routing or Routing.load()
        self.log_path = log_path
        self.send = send or send_http
        self.clock = clock
        self.sleep = sleep
        self.pause = pause
        self._blocked_until: dict[str, float] = {}  # provider -> when its key may be tried again
        self.breakers = Breakers(
            breaker_path,
            int(self.routing.breaker["failures_to_open"]),
            float(self.routing.breaker["open_seconds"]),
            clock,
        )
        self._reserved = 0.0
        self._reserved_by_run: dict[str, float] = {}
        self._calls_per_event: dict[str, int] = {}
        self._lock = threading.Lock()

    # --- the spend ledger -----------------------------------------------------------------

    def spent(self, run_id: str) -> tuple[float, float, float]:
        """(this run, today in UTC, all runs) in USD, read from the log so restarts keep it."""
        if not self.log_path.exists():
            return 0.0, 0.0, 0.0
        today = datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%d")
        run = day = total = 0.0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            cost = float(entry.get("cost_usd", 0.0))
            total += cost
            if entry.get("run") == run_id:
                run += cost
            if str(entry.get("time", "")).startswith(today):
                day += cost
        return run, day, total

    def _record(self, **entry: Any) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry["time"] = datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def _budget_refusal(self, run_id: str, worst: float) -> str:
        if worst == 0:
            return ""  # a free model spends nothing, so a spent budget must not block it
        budget = self.routing.budget
        if worst > budget["per_call_max_usd"]:
            return f"worst case {worst:.4f} USD is over the per-call limit"
        run, day, total = self.spent(run_id)
        with self._lock:
            in_flight, run_in_flight = self._reserved, self._reserved_by_run.get(run_id, 0.0)
        if run + run_in_flight + worst > budget["per_run_max_usd"]:
            return "the run's budget is spent"
        if day + in_flight + worst > budget["per_day_max_usd"]:
            return "today's budget is spent"
        if total + in_flight + worst > budget["total_max_usd"]:
            return "the total budget is spent"
        return ""

    def _warn_if_near_limit(self, run_id: str) -> None:
        budget, share = self.routing.budget, self.routing.budget["warn_at_share"]
        run, day, total = self.spent(run_id)
        for name, value, limit in (
            ("run", run, budget["per_run_max_usd"]),
            ("day", day, budget["per_day_max_usd"]),
            ("total", total, budget["total_max_usd"]),
        ):
            if value >= share * limit:
                log.warning(
                    "model spend for the %s is %.4f USD, %.0f%% of its %.2f USD limit",
                    name,
                    value,
                    100 * value / limit,
                    limit,
                )

    # --- one call ---------------------------------------------------------------------------

    async def complete_json(
        self,
        run: Run,
        agent: str,
        system: str,
        user: str,
        max_tokens: int | None = None,
        event_id: str = "",
        deadline: float | None = None,
    ) -> Reply:
        """deadline is a time.monotonic() value: the latest moment a reply is still useful."""
        cap = max_tokens or self.routing.max_output_tokens
        if event_id:
            event_key = f"{run.run_id}|{event_id}"
            count = self._calls_per_event.get(event_key, 0)
            if count >= self.routing.budget["max_model_calls_per_event"]:
                raise ModelRefused("this event reached its model call limit")
            self._calls_per_event[event_key] = count + 1

        tried: list[str] = []
        refusals: list[str] = []
        for position, name in enumerate(self.routing.route_for(agent)):
            base = {"run": run.run_id, "event": event_id, "agent": agent, "model": name}
            model = self.routing.models.get(name)
            if model is None:
                refusals.append(f"{name}: no listed price")
                self._record(**base, status="refused", reason="no listed price", cost_usd=0.0)
                continue
            key = self.env.get(model.key_env)
            if not key:
                refusals.append(f"{name}: no key")
                continue
            if self._blocked_until.get(model.provider, 0.0) > self.clock():
                refusals.append(f"{name}: {model.provider} refused our key")
                self._record(**base, status="refused", reason="provider refused our key", cost_usd=0.0)
                continue

            retries_left = 1 if position == 0 or model.is_free else 0
            attempt = 0
            while True:
                attempt += 1
                if run.halted():
                    raise ModelRefused("the owner stopped the agent")
                time_left = CALL_TIMEOUT_S if deadline is None else deadline - time.monotonic()
                if time_left < MIN_TRY_S:
                    refusals.append(f"{name}: not enough time left before the event's deadline")
                    return self._give_up(tried, refusals)
                if self.breakers.is_open(name):
                    refusals.append(f"{name}: breaker open")
                    self._record(**base, status="refused", reason="breaker open", cost_usd=0.0)
                    break
                worst = model.worst_case_usd(len(system) + len(user), cap)
                refusal = self._budget_refusal(run.run_id, worst)
                if refusal:
                    refusals.append(f"{name}: {refusal}")
                    self._record(**base, status="refused", reason=refusal, cost_usd=0.0)
                    break

                result = await self._try_once(
                    run, model, key, system, user, cap, min(CALL_TIMEOUT_S, time_left), worst, base, attempt
                )
                if isinstance(result, Reply):
                    return result
                tried.append(f"{name} try {attempt}: {result}")
                if result == "blocked":
                    self._blocked_until[model.provider] = self.clock() + float(self.routing.breaker["open_seconds"])
                    break
                if result != "transient" or retries_left == 0:
                    break
                pause = self.pause()
                if deadline is not None and deadline - time.monotonic() - pause < MIN_TRY_S:
                    break  # no time for a useful retry: let the next model have what is left
                retries_left -= 1
                await self.sleep(pause)

        return self._give_up(tried, refusals)

    @staticmethod
    def _give_up(tried: list[str], refusals: list[str]) -> NoReturn:
        if tried:
            raise ModelUnavailable("; ".join(tried + refusals))
        raise ModelRefused("; ".join(refusals) or "no route")

    async def _try_once(
        self,
        run: Run,
        model: Model,
        key: str,
        system: str,
        user: str,
        cap: int,
        timeout_s: float,
        worst: float,
        base: dict[str, Any],
        attempt: int,
    ) -> Reply | str:
        """One request to one model: a Reply, or the kind of failure."""
        with self._lock:
            self._reserved += worst
            self._reserved_by_run[run.run_id] = self._reserved_by_run.get(run.run_id, 0.0) + worst
        started = time.monotonic()
        try:
            sent = await asyncio.wait_for(self.send(model, key, system, user, cap, timeout_s), timeout_s)
        except SEND_ERRORS as error:
            kind = failure_kind(error)
            self.breakers.failure(model.name)
            # A paid call that failed on the way back may still have been charged: book the worst case.
            # A 4xx is the provider refusing the request before any work, which is never charged.
            refused = isinstance(error, httpx.HTTPStatusError) and 400 <= error.response.status_code < 500
            booked = 0.0 if refused else worst
            detail = error.response.text[:300] if isinstance(error, httpx.HTTPStatusError) else ""
            self._record(
                **base,
                status="failed",
                attempt=attempt,
                failure=kind,
                reason=(repr(error)[:200] + (f" body: {detail}" if detail else "")),
                cost_usd=round(booked, 8),
                cost_source="refused_by_provider" if refused else ("worst_case" if worst else "none"),
                seconds=round(time.monotonic() - started, 2),
            )
            return kind
        finally:
            with self._lock:
                self._reserved -= worst
                self._reserved_by_run[run.run_id] -= worst

        self.breakers.success(model.name)
        if sent.charged_usd is not None:
            cost, source = sent.charged_usd, "provider"
        else:
            cost, source = model.cost_usd(sent.input_tokens, sent.output_tokens), "price_list"
        self._record(
            **base,
            status="sent",
            attempt=attempt,
            input_tokens=sent.input_tokens,
            output_tokens=sent.output_tokens,
            cost_usd=round(cost, 8),
            cost_source=source,
            seconds=round(time.monotonic() - started, 2),
        )
        self._warn_if_near_limit(run.run_id)
        return Reply(sent.data, model.name, sent.input_tokens, sent.output_tokens, cost)


def openrouter_body(model: Model, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    """The request body. Sampling settings come only from the model's own request in routing.json:
    with require_parameters, one parameter a model does not support (GPT-6.x and Mistral 5 Flash
    take no temperature) leaves OpenRouter no endpoint, and it answers 404."""
    return {
        **model.request,
        "model": model.name,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        # OpenRouter serves a model through many hosts at different prices. These make our listed
        # price a ceiling OpenRouter enforces, and skip any host that cannot do every parameter sent.
        "provider": {
            "max_price": {"prompt": model.usd_per_m_input, "completion": model.usd_per_m_output},
            "require_parameters": True,
            "sort": "price",
        },
    }


async def send_http(model: Model, key: str, system: str, user: str, max_tokens: int, timeout_s: float) -> Sent:
    """Send one JSON-mode request to the model's provider."""
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        if model.provider == "gemini":
            response = await http.post(
                GEMINI_URL.format(model=model.name),
                headers={"x-goog-api-key": key},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {
                        "maxOutputTokens": max_tokens,
                        "temperature": 0.2,
                        "responseMimeType": "application/json",
                    },
                },
            )
            response.raise_for_status()
            body = response.json()
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            usage = body.get("usageMetadata", {})
            # Thinking tokens are billed as output.
            tokens_out = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
            return Sent(parse_json(text), int(usage.get("promptTokenCount", 0)), tokens_out, None)
        response = await http.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}"},
            json=openrouter_body(model, system, user, max_tokens),
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        charged = usage.get("cost")
        choice = body["choices"][0]
        try:
            data = parse_json(choice["message"]["content"] or "")
        except ValueError as error:
            # finish_reason "length" says the output cap cut the reply off: kept as evidence in the call log.
            raise ValueError(f"{error} (finish_reason: {choice.get('finish_reason')})") from None
        return Sent(
            data,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            None if charged is None else float(charged),
        )
