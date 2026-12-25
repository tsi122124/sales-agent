# Sales agent (TRP2 Week 3: the operator agent)

An operator agent that sells my Week 2 delivery harness. It runs in Sim Hours' market week behind the operator contract v1 (`operator@1.0.0`).

## Status

Work in progress. This version has the front door and its safety guarantees. It does not act in the world yet:

- The five contract tools: `describe`, `start_session`, `deliver`, `status`, `stop`
- First-answer replay for `start_session` (by run_id), `deliver` (by event_id) and `stop` (by stop_id)
- One event at a time per run, with a bounded wait so no event misses its deadline
- Deferred events are kept and finished by a later event
- A stop cancels running work, and every later event is answered `ignored` with no work
- A transactional outbox and a checkpoint table, ready for the agent's world writes

The lead agent, specialists, registries and policy come next.

## Setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env   # then fill in the relay URL and key
```

## Run

```
.venv/Scripts/python.exe -m sales_agent.relay   # connects out to Sim Hours over the relay transport
.venv/Scripts/python.exe -m pytest              # the contract tests
```

Each run's state lives in `workdir/runs/<run_id>/agent.db` (not committed).

## Framework

None. This is a plain event loop in Python, with SQLite for state. LangGraph was considered and not used: the agent is event-driven, so each event is one short step, and exactly-once writes need our own outbox either way.
