"""The one door every model call goes through: the stop check, a per-run budget and a spend log.

Routes are tried in order: a cheap paid model on OpenRouter first, then Gemini's free tier as
the fallback. The run's budget caps the paid route. Every call, sent, refused or failed, is
appended to workdir/model_calls.jsonl with run, agent, model, tokens and cost, never the prompt,
because prompts carry prospects' text.
"""

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sales_agent.config import ROOT
from sales_agent.contract import Run

log = logging.getLogger("llm")

SPEND_LOG = ROOT / "workdir" / "model_calls.jsonl"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CALL_TIMEOUT_S = 25.0
MAX_RUN_USD = 1.0


@dataclass(frozen=True)
class Route:
    provider: str  # gemini or openrouter
    model: str
    key_env: str
    usd_per_m_input: float
    usd_per_m_output: float


# Prices: OpenRouter's model list, as recorded in my Week 2 routing.json (fetched 2026-12-19).
# DeepSeek goes first: in the smoke test on 2026-12-25 05:25 UTC, Gemini answered 503 after 5.75 s
# and DeepSeek answered in 3.55 s for 0.000018 USD. A 60 s event cannot afford a 6 s failure per step.
ROUTES = [
    Route("openrouter", "deepseek/deepseek-v4.1-flash", "OPENROUTER_API_KEY", 0.05, 0.48),
    Route("gemini", "gemini-3.8-flash", "GEMINI_API_KEY", 0.0, 0.0),
]


class ModelRefused(Exception):
    """The gateway would not send the call: a stop, no key, or the run's budget is spent."""


class ModelUnavailable(Exception):
    """Every route failed."""


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data


class ModelGateway:
    def __init__(
        self,
        env: dict[str, str],
        log_path: Path = SPEND_LOG,
        max_run_usd: float = MAX_RUN_USD,
        routes: list[Route] | None = None,
    ) -> None:
        self.env = env
        self.log_path = log_path
        self.max_run_usd = max_run_usd
        self.routes = routes or ROUTES

    def spent(self, run_id: str) -> float:
        if not self.log_path.exists():
            return 0.0
        total = 0.0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("run") == run_id:
                total += float(entry.get("cost_usd", 0.0))
        return total

    def _record(self, **entry: Any) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    async def complete_json(self, run: Run, agent: str, system: str, user: str, max_tokens: int = 8192) -> Reply:
        errors = []
        for route in self.routes:
            if run.halted():
                raise ModelRefused("the owner stopped the agent")
            key = self.env.get(route.key_env)
            if not key:
                continue
            paid = route.usd_per_m_input > 0 or route.usd_per_m_output > 0
            if paid and self.spent(run.run_id) >= self.max_run_usd:
                self._record(
                    run=run.run_id,
                    agent=agent,
                    model=route.model,
                    status="refused",
                    reason="run budget spent",
                    cost_usd=0.0,
                )
                continue
            started = time.monotonic()
            try:
                reply = await self._call(route, key, system, user, max_tokens)
            except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
                errors.append(f"{route.model}: {type(error).__name__}")
                self._record(
                    run=run.run_id,
                    agent=agent,
                    model=route.model,
                    status="failed",
                    reason=repr(error)[:200],
                    cost_usd=0.0,
                    seconds=round(time.monotonic() - started, 2),
                )
                continue
            self._record(
                run=run.run_id,
                agent=agent,
                model=route.model,
                status="sent",
                input_tokens=reply.input_tokens,
                output_tokens=reply.output_tokens,
                cost_usd=round(reply.cost_usd, 8),
                seconds=round(time.monotonic() - started, 2),
            )
            return reply
        if not errors:
            raise ModelRefused("no model route has a key or budget")
        raise ModelUnavailable("; ".join(errors))

    async def _call(self, route: Route, key: str, system: str, user: str, max_tokens: int) -> Reply:
        async with httpx.AsyncClient(timeout=CALL_TIMEOUT_S) as http:
            if route.provider == "gemini":
                response = await http.post(
                    GEMINI_URL.format(model=route.model),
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
                tokens_in = int(usage.get("promptTokenCount", 0))
                tokens_out = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
                return Reply(parse_json(text), route.model, tokens_in, tokens_out, 0.0)
            response = await http.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": route.model,
                    "max_tokens": max_tokens,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                },
            )
            response.raise_for_status()
            body = response.json()
            usage = body.get("usage", {})
            tokens_in, tokens_out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
            charged = usage.get("cost")
            cost = (
                float(charged)
                if charged is not None
                else (tokens_in * route.usd_per_m_input + tokens_out * route.usd_per_m_output) / 1_000_000
            )
            return Reply(
                parse_json(body["choices"][0]["message"]["content"] or ""), route.model, tokens_in, tokens_out, cost
            )
