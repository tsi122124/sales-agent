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

Every try, sent, refused or failed, is appended to workdir/model_calls.jsonl with run, event,
agent, model, tokens, cost and where the cost came from, never the prompt, because prompts
carry prospects' text. Spend is read back from that file, so a restart does not reset it.
"""

import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    ) -> None:
        self.env = env
        self.routing = routing or Routing.load()
        self.log_path = log_path
        self.send = send or send_http
        self.clock = clock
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
        for name in self.routing.route_for(agent):
            base = {"run": run.run_id, "event": event_id, "agent": agent, "model": name}
            if run.halted():
                raise ModelRefused("the owner stopped the agent")
            time_left = CALL_TIMEOUT_S if deadline is None else deadline - time.monotonic()
            if time_left < MIN_TRY_S:
                refusals.append(f"{name}: not enough time left before the event's deadline")
                break
            model = self.routing.models.get(name)
            if model is None:
                refusals.append(f"{name}: no listed price")
                self._record(**base, status="refused", reason="no listed price", cost_usd=0.0)
                continue
            key = self.env.get(model.key_env)
            if not key:
                refusals.append(f"{name}: no key")
                continue
            if self.breakers.is_open(name):
                refusals.append(f"{name}: breaker open")
                self._record(**base, status="refused", reason="breaker open", cost_usd=0.0)
                continue
            worst = model.worst_case_usd(len(system) + len(user), cap)
            refusal = self._budget_refusal(run.run_id, worst)
            if refusal:
                refusals.append(f"{name}: {refusal}")
                self._record(**base, status="refused", reason=refusal, cost_usd=0.0)
                continue

            with self._lock:
                self._reserved += worst
                self._reserved_by_run[run.run_id] = self._reserved_by_run.get(run.run_id, 0.0) + worst
            started = time.monotonic()
            try:
                sent = await self.send(model, key, system, user, cap, min(CALL_TIMEOUT_S, time_left))
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
                tried.append(f"{name}: {type(error).__name__}")
                self.breakers.failure(name)
                # A paid call that failed on the way back may still have been charged: book the worst case.
                self._record(
                    **base,
                    status="failed",
                    reason=repr(error)[:200],
                    cost_usd=round(worst, 8),
                    cost_source="worst_case" if worst else "none",
                    seconds=round(time.monotonic() - started, 2),
                )
                continue
            finally:
                with self._lock:
                    self._reserved -= worst
                    self._reserved_by_run[run.run_id] -= worst

            self.breakers.success(name)
            if sent.charged_usd is not None:
                cost, source = sent.charged_usd, "provider"
            else:
                cost, source = model.cost_usd(sent.input_tokens, sent.output_tokens), "price_list"
            self._record(
                **base,
                status="sent",
                input_tokens=sent.input_tokens,
                output_tokens=sent.output_tokens,
                cost_usd=round(cost, 8),
                cost_source=source,
                seconds=round(time.monotonic() - started, 2),
            )
            self._warn_if_near_limit(run.run_id)
            return Reply(sent.data, name, sent.input_tokens, sent.output_tokens, cost)

        if tried:
            raise ModelUnavailable("; ".join(tried + refusals))
        raise ModelRefused("; ".join(refusals) or "no route")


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
            json={
                "model": model.name,
                "max_tokens": max_tokens,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        charged = usage.get("cost")
        return Sent(
            parse_json(body["choices"][0]["message"]["content"] or ""),
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            None if charged is None else float(charged),
        )
