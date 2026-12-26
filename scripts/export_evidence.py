"""Copy a run's evidence from workdir/ into the repo, so every figure in the docs has a file behind it.

For each run it writes:
- traces/<label>/traces.jsonl      every step the agent traced, in order
- traces/<label>/outbox.jsonl      every world write: its key, tool, arguments, state and the world's answer
- traces/<label>/answers.jsonl     the answer to each delivered event
- traces/<label>/model_calls.jsonl that run's model calls: agent, model, status, tokens, cost, seconds (no prompts)
- traces/<label>/summary.json      the counts RESULTS.md quotes, computed from the files above
- memory/<label>.json              the run's memory and state at its end

The databases are opened read-only, so a run still in progress is never touched. Nothing is written
if any output looks like a secret (a token, a webhook secret or an API key).

Run: python -m scripts.export_evidence
"""

import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WORKDIR = ROOT / "workdir"
# label, run_id, the commit the worker ran. Practice 1 to 3 ran on uncommitted work in progress.
RUNS = [
    ("practice-1", "01a2b004-10c4-72b4-8827-1f491564df84", "uncommitted"),
    ("practice-2", "01a2b0ee-501b-7488-97d2-96917af771d3", "uncommitted"),
    ("practice-3", "01a2b17c-2258-752f-95f7-e0b9ca5fa200", "uncommitted"),
    ("practice-4", "01a2b1b6-bf74-7792-bb97-2351c1734659", "069c173"),
    ("final-attempt-1", "01a2b1c7-49ef-71f5-9ba5-0fec565a0f4b", "069c173"),
    ("practice-5", "01a2b28a-bc6c-778e-aaa4-d8d960f6b4b8", "4b9a49f"),
    ("practice-6", "01a2b2bb-634f-77f7-914e-e1c1120c4a39", "2313467"),
    ("final-attempt-2", "01a2b2ca-f9ea-71f7-936c-20f5a95f022b", "2313467"),
    ("final-attempt-3", "01a2b36d-de47-7156-b379-f37fb96788b8", "02a2faf"),
]
# A secret's shape. The brief names the field operator_token in its text, so the name alone is no secret.
SECRET = re.compile(
    r"operator_token\W{1,4}[A-Za-z0-9_-]{8}|whsec_|Bearer\s+\w|sk-or-|AIza[0-9A-Za-z_-]{10}", re.IGNORECASE
)
# The state keeps the world's tool list, which is the world's, not the agent's memory.
NOT_MEMORY = {"tools"}


def rows(db: sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    cursor = db.execute(sql)
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def parsed(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) and value[:1] in "{[" else value


def summary(traces: list[dict[str, Any]], outbox: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by_kind[t["kind"]].append(t["data"])
    done = [o for o in outbox if o["state"] == "done"]
    world_refused = [o for o in done if '"error": "' in json.dumps(o["result"])]
    cost_by_agent: Counter[str] = Counter()
    for c in calls:
        cost_by_agent[c["agent"]] += c.get("cost_usd") or 0.0
    return {
        "events_answered": dict(Counter(d["status"] for d in by_kind["event_answered"])),
        "world_writes_done": len(done),
        "world_writes_the_world_refused": len(world_refused),
        "world_writes_by_tool": dict(Counter(o["tool"] for o in done)),
        "messages_sent": sum(1 for o in done if o["tool"] in ("world_channel_send", "mail_send")),
        "policy_refusals_by_rule": dict(
            Counter(d["rule"] for d in by_kind["policy"] if d.get("tier") in ("deny", "approval"))
        ),
        "policy_allowed": sum(1 for d in by_kind["policy"] if d.get("tier") in ("allow", "notify")),
        "opt_outs_written": len(by_kind["opt_out_written"]),
        "pilot_orders_placed": sum(
            1 for o in done if o["tool"] == "crm_submit_delivery_order" and o not in world_refused
        ),
        "repeats_replayed_not_resent": len(by_kind["write_replayed"]),
        "repeats_skipped_record_unchanged": len(by_kind["record_unchanged"]),
        "writes_retried_after_a_transient_failure": len(by_kind["write_retried"]),
        "deferred_events_finished_later": len(by_kind["deferred_event_finished"]),
        "stale_events_closed": len(by_kind["stale_event_closed"]),
        "owner_people_asked_at_start_session": [d.get("owner_people_asked") for d in by_kind["session_prepared"]],
        "model_calls": dict(Counter(c["status"] for c in calls)),
        "model_cost_usd": round(sum(c.get("cost_usd") or 0.0 for c in calls), 4),
        "model_cost_usd_by_agent": {k: round(v, 4) for k, v in sorted(cost_by_agent.items())},
    }


def export(label: str, run_id: str, commit: str, all_calls: list[dict[str, Any]]) -> dict[str, str]:
    db = sqlite3.connect(f"file:{WORKDIR / 'runs' / run_id / 'agent.db'}?mode=ro", uri=True)
    traces = [
        {"seq": r["id"], "event_id": r["event_id"], "kind": r["kind"], "data": parsed(r["data"]), "at": r["at"]}
        for r in rows(db, "SELECT id, event_id, kind, data, at FROM traces ORDER BY id")
    ]
    outbox = [
        {**r, "args": parsed(r["args"]), "result": parsed(r["result"])}
        for r in rows(db, "SELECT key, event_id, tool, args, state, result, created_at FROM outbox ORDER BY created_at")
    ]
    answers = [
        {**r, "answer": parsed(r["answer"])}
        for r in rows(db, "SELECT event_id, kind, state, answer, created_at FROM events ORDER BY created_at")
    ]
    state_row = db.execute("SELECT state FROM run_state").fetchone()
    db.close()
    state = {k: v for k, v in json.loads(state_row[0]).items() if k not in NOT_MEMORY} if state_row else {}
    calls = [c for c in all_calls if c["run"] == run_id]
    head = {"run_id": run_id, "commit": commit}
    files = {
        f"traces/{label}/traces.jsonl": "\n".join(json.dumps(t, ensure_ascii=False) for t in traces) + "\n",
        f"traces/{label}/outbox.jsonl": "\n".join(json.dumps(o, ensure_ascii=False) for o in outbox) + "\n",
        f"traces/{label}/answers.jsonl": "\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n",
        f"traces/{label}/model_calls.jsonl": "\n".join(json.dumps(c, ensure_ascii=False) for c in calls) + "\n",
        f"traces/{label}/summary.json": json.dumps({**head, **summary(traces, outbox, calls)}, indent=1) + "\n",
        f"memory/{label}.json": json.dumps({**head, "state": state}, indent=1, ensure_ascii=False) + "\n",
    }
    return files


def secret_values() -> set[str]:
    """The real secrets: each run's world token and every key in .env. None of them may appear in an output."""
    values: set[str] = set()
    for db_path in (WORKDIR / "runs").glob("*/agent.db"):
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for (args,) in db.execute("SELECT args FROM sessions"):
            token = (json.loads(args).get("world") or {}).get("operator_token")
            if isinstance(token, str) and len(token) >= 8:
                values.add(token)
        db.close()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            _, _, value = line.partition("=")
            if len(value.strip()) >= 8:
                values.add(value.strip())
    return values


def main() -> int:
    calls_file = WORKDIR / "model_calls.jsonl"
    all_calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    files: dict[str, str] = {}
    for label, run_id, commit in RUNS:
        if (WORKDIR / "runs" / run_id / "agent.db").exists():
            files.update(export(label, run_id, commit, all_calls))
    known = secret_values()
    leaks = [path for path, text in files.items() if SECRET.search(text) or any(v in text for v in known)]
    if leaks:
        print("Not written: these look like they hold a secret:", ", ".join(leaks), file=sys.stderr)
        return 1
    for path, text in files.items():
        out = ROOT / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(f"Wrote {len(files)} files for {len(files) // 6} runs. Checked against {len(known)} known secret values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
