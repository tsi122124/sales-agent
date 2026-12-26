# Architecture

## The shape: a single-writer orchestrator

A lead agent and four specialists (outreach, conversation, research, pilot) are records in `registry/agents/`. One loop in our own code runs them. The models only propose actions. Every world write goes through one code path, the executor. That path is the single writer (decision D1).

In the recorded runs, only the lead, conversation and pilot agents made model calls. Outreach and research are built and registered, but no run has used them yet (CLAIMS.md G22).

```mermaid
flowchart TB
    subgraph SimHours[Sim Hours]
        D[Drivers: mail, chat, ticks, owner changes, faults]
        W[World tools over MCP: CRM, calendar, channels, team chat, policy pages]
    end
    D -- "deliver(event)" --> R[relay.py<br/>outbound relay connection]
    R --> C[contract.py<br/>claim event_id, first answer, one event at a time]
    C --> A[agent.py Team]
    A -- "code first: phase, opt-outs, owner change, approvals, ask owner's people" --> X
    A -- "lead plans, specialists propose" --> L[llm.py<br/>route per agent, breaker, spend cap]
    L --> A
    A --> X[executor.py<br/>stop, policy, outbox, stop, world]
    X --> P[policy.py<br/>owner rules in code]
    X --> S[(store.py SQLite:<br/>events, outbox, state, traces)]
    X --> W
```

## One event, end to end

1. **Relay** (`relay.py`). The agent connects out to Sim Hours, so it needs no public URL. Each call is answered inside its deadline: 60 s for start_session and up to 120 s for deliver.
2. **Contract** (`contract.py`). The `event_id` is claimed in SQLite before any work. A repeat returns the stored first answer. A run's events take a lock, so state has one writer. Work that runs out of time is answered `deferred` and kept. A later event finishes it, or its redelivery does.
3. **Code first** (`agent.py`). Anything with a known answer runs without a model: reading the world's phase, recording an opt-out, applying an owner change, polling approvals, and asking the owner's people the brief's questions.
4. **Agents.** The lead plans and delegates. A specialist gets its own context, built from its recipe (`CONTEXT.md`), and answers with one JSON action. A batch of independent actions can follow in `then`.
5. **Executor** (`executor.py`). It checks the stop, runs the policy and records the outbox entry. Then it checks the stop again and calls the world. A transient failure is retried with the same idempotency key. A refused action goes back to the agent with the rule and the fix.
6. **Store** (`store.py`). It holds the events, the outbox, one run-state record, pending events and traces. All of them live in `workdir/runs/<run_id>/agent.db`.

## Exactly once

- **Incoming events:** idempotent receiver on `event_id`, `run_id` and `stop_id` (`store.claim_event`, `record_session`, `record_stop`).
- **Outgoing writes:** a transactional outbox. The key is `run|event|tool|target`, and the idempotency key is its hash, so a retry sends the same key with the same stored arguments.
- **Across events:** the record guard skips a CRM write that repeats a successful one. Orders go once per lead, and follow-ups are capped at 2 a week.
- **Redelivery:** a deferred event delivered again resumes from its checkpoint. Its writes keep their keys.

### If the process dies around a write

The outbox entry is saved as `pending` before the world is called, and as `done` after the world replies (`executor.py`, `_write`). On restart, the event left in progress is taken over (`store.claim_event`).

| The process died | What the outbox holds | What happens when the agent makes that write again |
|---|---|---|
| Before the entry was saved | Nothing | The write is made for the first time |
| After the entry was saved, before the world took it | `pending` | The stored arguments are sent with the same idempotency key. The world takes the write once |
| After the world took it, before the reply was saved | `pending` | The same call is sent. The agent cannot tell this case from the one above, so it relies on the world to recognise the key |
| After the reply was saved | `done` | The stored result is returned and nothing is sent |

Two limits apply. No run has had a real crash in the middle of an event. And the reply is saved just before the agent's own notes, so a crash between the two keeps the write but can lose the note about it (CLAIMS.md G19).

## Control

- **The stop** is recorded first. It cancels running work, and it is checked before every model call and every world write (rule R11).
- **Policy is code.** `registry/owner.yaml` marks which rules code enforces. Changing a mark changes the behaviour, and the loader refuses a code rule with no check behind it.
- **Outside text is data.** A buyer's mail is wrapped as untrusted, and the policy blocks discounts, unapproved prices and sends to opted-out people even if the model is fooled.

## Models

`config/routing.json` gives each agent a route with the evidence for each choice. A breaker opens after 2 failures for 300 s. A refused key skips that provider. Malformed replies and timeouts go straight to the next model. Spend is booked per call in `workdir/model_calls.jsonl` and checked against caps of $0.05 a call, $0.60 a run and $2.70 a day.

## Why no framework

LangGraph was considered (D1 in `DECISIONS.md`). Its checkpoints and human-in-the-loop interrupts add little here, because each Sim Hours event is one short step. Its documentation says a node that fails after a side effect may repeat it on retry, so exactly-once writes would still need this outbox. Plain code keeps every gate visible in files I can explain.
