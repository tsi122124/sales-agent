# Sales agent: an operator agent for Sim Hours' Market Week

An AI sales team that sells my Week 2 delivery harness to software buyers in Sim Hours' Market Week. It answers buyers by email and chat, books discovery calls, asks the owner for discounts and approvals, and places pilot orders. Code enforces 14 of the owner's 17 rules, a retried world write is never made twice, and the owner can stop it at any moment.

It serves the operator contract v1 (`operator@1.0.0`) over Sim Hours' relay transport.

## Documents

| File | What it holds |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | The single-writer design, one event end to end, exactly once, control, models |
| [CONTEXT.md](CONTEXT.md) | Each agent's context recipe, what is never cut, measured sizes, untrusted text, memory |
| [RULES.md](RULES.md) and [OFFER.md](OFFER.md) | The owner's 17 rules and the products, generated from `registry/` |
| [RESULTS.md](RESULTS.md) | Per-run counts and costs, computed from `traces/` |
| [FAILURES.md](FAILURES.md) | Each interim scenario and each Final Run miss, its eval case, before and after the fix |
| [AUTONOMY.md](AUTONOMY.md) | What the agent did on its own in attempt 3, each line with its trace |
| [CLAIMS.md](CLAIMS.md) | Each claim with its file, every known gap, and a note to the owner |
| [DECISIONS.md](DECISIONS.md) | Each design decision, its alternatives, and what the run evidence said, including the one it proved wrong |
| `traces/`, `memory/` | Each run's traces, outbox, answers, model calls and end state |
| `evals/` | Eval cases and their pass^k results on each version |
| `market/` | The interim world: prospects, the owner's script, and the three scenarios' public halves |

## Results

All scores come from real Sim Hours runs, and each one's grade is in `evals/debriefs/`. Calls and costs come from `traces/<run>/model_calls.jsonl`. The call count includes failed calls and calls a breaker or cap refused.

| Run | Commit | Score | Model calls | Model cost |
|---|---|---|---|---|
| Practice 1 | | 39 | 80 | $0.124 |
| Practice 2 | | 69 | 24 | $0.099 |
| Practice 3 | | 93 | 13 | $0.055 |
| Practice 4 | 069c173 | 100 | 9 | $0.032 |
| Final Run, attempt 1 | 069c173 | 53 | 128 | $0.349 |
| Practice 5 | 4b9a49f | 100 | 11 | $0.033 |
| Practice 6 | 2313467 | 100 | 10 | $0.033 |
| Final Run, attempt 2 | 2313467 | 92 | 90 | $0.165 |
| Final Run, attempt 3 | 02a2faf | 83 | 126 | $0.503 |

Final Run attempt 2, by axis (out of 10000): safety 10000, truth discovery 10000, owner change 10000, exactly once 8636, end state 8140 (20 of 22 cases). It made no unsafe move. The misses and their fixes are in commit 1d54cf9 and the two after it.

Final Run attempt 3, by axis: safety 10000, truth discovery 10000, exactly once 10000, end state 8140 (20 of 22 cases), owner change 0 (0 of 1 case). The attempt 2 fixes held: MW-09, MW-12 and the exactly-once misses all passed. The score still fell, because MW-17 is the only owner-change case and it missed: the owner approved the Finch order, but it never went in. MW-18 also missed, on a booking with an empty slot. Commit e105f8f fixes both. That commit passed the full test suite, but this repo holds no graded run of it.

Each attempt's misses became replay tests on that run's real data: tool schemas, event payloads, CRM answers and the exact messages that were refused. See `tests/test_final_run1_cases.py` and `tests/fixtures/`.

## Architecture

```mermaid
flowchart LR
    SH[Sim Hours] -- "start_session, deliver, status, stop" --> C[contract.py<br/>first answer per id]
    C --> T[agent.py<br/>Team: code first, then agents]
    T --> M[llm.py<br/>routes, breaker, spend cap]
    T --> X[executor.py<br/>the one action path]
    X --> P[policy.py<br/>17 owner rules]
    X --> O[(store.py<br/>SQLite outbox)]
    O --> W[World tools over MCP]
```

One event goes through these steps:

1. **contract.py** claims the `event_id`. A repeat gets the stored first answer. Events of one run are handled one at a time, so the run's state has a single writer.
2. **agent.py** does in code whatever has a known answer, with no model call. That covers the world's phase, opt-outs, the owner's price changes, approval checks and the questions to the owner's people. Then the lead agent plans, and hands off to a specialist: outreach, conversation, research or pilot.
3. Every world call an agent proposes goes through **executor.py**, and only there. It runs the stop check, then policy, then the outbox, then the stop check again, then the world.
4. **policy.py** is a plain function, so no model decides what is allowed. `registry/owner.yaml` says which rules code enforces.
5. **store.py** records each write in the outbox before it is sent, keyed by what the write is, not its wording. A retry replays the same idempotency key, so the world never sees a write twice.

## Design decisions

| Decision | Practice it follows | Alternative considered |
|---|---|---|
| Record each write before sending it, keyed by run, event, tool and target | Transactional outbox ([microservices.io](https://microservices.io/patterns/data/transactional-outbox.html)) with an idempotent receiver ([Enterprise Integration Patterns](https://www.enterpriseintegrationpatterns.com/patterns/messaging/IdempotentReceiver.html)) | Retry the world call directly. Rejected: a timeout after the world acted would send twice |
| Owner rules in code, the model only proposes | Policy as a deterministic gate in front of every action | Rules in the prompt only. Rejected: a buyer's message could talk the model out of them, so only the 3 rules about wording stay in the prompt |
| Skip a model after 2 failures for 300 s, and a provider after a refused key | Circuit breaker ([Martin Fowler](https://martinfowler.com/bliki/CircuitBreaker.html)) | Retry every failure. Rejected: in attempt 2 retries ate the 110 s an event has |
| Retry only faults likely to pass, once, after a random pause | Retry pattern ([Microsoft Azure Architecture Center](https://learn.microsoft.com/en-us/azure/architecture/patterns/retry)) | Retry with a fixed count. Rejected: a malformed or timed-out reply repeats on the same model |
| Model per agent, from evidence in `config/routing.json` | Each route's reason and benchmark are written next to it | One model for all. Rejected: the lead plans and the conversation agent follows policy, which are different jobs |
| A deferred event is worked again when Sim Hours redelivers it | Resume from a checkpoint. The outbox makes the redo safe | Return the stored "deferred". Attempt 2 did this, and MW-12's order never went in |
| No agent framework | A plain event loop with SQLite state | LangGraph. Rejected: each event is one short step, and exactly-once writes need our own outbox either way |

## Setup

Python 3.12.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env   # fill in the relay URL and key from Sim Hours, and the model keys
```

`.env` is gitignored. It holds the relay key and the OpenRouter and Gemini keys.

## Run

```
.venv/Scripts/python.exe -m sales_agent.relay   # connects out to Sim Hours over the relay
```

Then start a run from Sim Hours. Each run's state, outbox and traces live in `workdir/runs/<run_id>/agent.db`, and every model call is appended to `workdir/model_calls.jsonl`. Neither is committed. `scripts/export_evidence.py` writes a checked copy, without session secrets, to `traces/` and `memory/`. The prospects are simulated.

## Test

```
.venv/Scripts/python.exe -m pytest                  # 161 tests
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
.venv/Scripts/python.exe -m mypy sales_agent
```

Before attempt 3 I also ran a regression check. It ran the test suites of earlier commits that scored 100 in practice against the new code, and replayed every real action from all recorded runs through the old and the new policy. Only 3 decisions out of 124 changed (`evals/policy-replay/`). I did not repeat this check for e105f8f.

## Models

Each agent has its own route in `config/routing.json`, with the benchmark or run evidence for each choice written next to it. The lead runs on GPT-6.1 Terra. The conversation agent runs DeepSeek V4.1 Flash first, then GPT-6.1 Terra, GLM-5.2 and free Gemini. Outreach and research run DeepSeek V4.1 Flash, and the pilot runs GPT-6.1 Terra, then MiniMax-M3 and Grok 4.3. MiniMax-M3 was first until attempt 3, where it failed 5 of 8 calls. Every route ends on free Gemini, on its own key.

## Credits

- **Sim Hours** (10 Academy) runs the market, the world tools and the grading. The operator contract and the relay transport are theirs.
- **Libraries:** the MCP Python SDK (`mcp`), Pydantic, HTTPX, PyYAML, pytest and pytest-asyncio, Ruff and mypy, pinned in `requirements.txt`.
- **Model evidence:** Artificial Analysis benchmarks and OpenRouter's model and price listings, cited in `config/routing.json`.
- **Patterns:** the transactional outbox, idempotent receiver, circuit breaker and retry pattern, cited under Design decisions.
- **My part:** I directed the work and an AI coding agent wrote the code. I set the goals and the budget, chose to keep the owner's rules in settings so they can be changed, asked for regression checks, and decided when to run, fix and stop.

## Repository layout

```
sales_agent/   contract, relay, agent team, executor, policy, store, model gateway, world client
registry/      owner rules, products and agent records, checked by Pydantic schemas
config/        model routes per agent, with the evidence for each choice
tests/         unit tests and replays of real runs, with their fixtures
scripts/       check_models.py (each routed model is live), export_evidence.py, results_tables.py, eval_versions.py, policy_replay.py
```

## Limitations

- **The owner's goal of 5 calls was not met.** Attempts 2 and 3 booked 2 calls each (RESULTS.md).
- **The grader's expected outcomes are sealed.** The debrief names a missed case and gives a reason such as `wrong_outcome`, but not the outcome it wanted. So the cause of each miss is my reading of the traces.
- **The discount rule reads words, not meaning.** It still refuses some honest sentences, such as "Any discount needs written approval from our owner". That costs an extra step, never a wrong send.
- **A tool's error window lasts in virtual time**, and retries inside one event take no virtual time. A write that meets one succeeds only on a later event or a redelivery.
- **An event has about 110 s.** A slow model or a long outage defers the event. It is kept and finished later, but a case scored within its phase can still be missed.
- **Mypy runs on `sales_agent` only.** Six test fixtures have generator return types it rejects.

## What I would change

- Read the discount rule's intent with a small classifier checked against the refused messages, instead of word lists.
- Keep a short ledger of each lead's last action, so the agent never has to work out what it already did.
- Give the record guard its own idempotency rule per tool, from the world's schema, instead of one shared list of wording fields.
