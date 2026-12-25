# Sales agent (TRP2 Week 3: the operator agent)

An operator agent that sells my Week 2 delivery harness. It runs in Sim Hours' market week behind the operator contract v1 (`operator@1.0.0`).

## Status

Work in progress, before the first market run.

- **Front door:** the five contract tools, first-answer replay by run_id, event_id and stop_id, one event at a time per run, deferred events kept and finished later, and a stop that cancels running work
- **Registries** (`registry/`): owner with 12 rules, 2 products, 5 agent records (lead, research, outreach, conversation, pilot), checked by Pydantic schemas. A bad entry is never loaded
- **World tools are discovered at run time** with `tools/list`. A tool whose schema has `idempotency_key` is a write
- **One action path** (`executor.py`): stop check, policy, transactional outbox, stop check, world. The outbox key comes from what a write is, not its wording, so a retry never sends twice
- **Policy in code** (`policy.py`): opt-out by person across products, 2 follow-ups a week, approved prices only (read fresh), discounts and pilot orders wait for the owner, figures must come from a claim, hand-offs need a reason, nothing after a stop
- **Context recipes** per agent with a size budget, measured and traced. Rules, owner notes and commitments are never cut. Outside mail is wrapped as untrusted
- **Memory** in three scopes with source, time and superseded_by, plus a commitments ledger
- **Model gateway** (`llm.py`): stop check before every call, a per-run budget, a spend log

Not yet run against the real market. Results, traces and evals come from that run.

## Setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env   # then fill in the relay URL and key, and the model keys
```

## Run

```
.venv/Scripts/python.exe -m sales_agent.relay   # connects out to Sim Hours over the relay transport
.venv/Scripts/python.exe -m pytest              # 36 tests
.venv/Scripts/python.exe -m ruff check sales_agent tests
.venv/Scripts/python.exe -m mypy sales_agent --ignore-missing-imports
```

Each run's state lives in `workdir/runs/<run_id>/agent.db` (not committed).

## Framework

None. This is a plain event loop in Python, with SQLite for state. LangGraph was considered and not used: the agent is event-driven, so each event is one short step, and exactly-once writes need our own outbox either way.
