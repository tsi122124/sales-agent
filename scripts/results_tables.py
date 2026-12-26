"""Print RESULTS.md's tables from traces/<run>/summary.json and model_calls.jsonl, so each number has its file.

Run: python -m scripts.results_tables
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ["practice-4", "final-attempt-1", "practice-5", "practice-6", "final-attempt-2", "final-attempt-3"]
ROWS = [
    ("Events handled", lambda s: s["events_answered"].get("handled", 0)),
    ("Events deferred (answered, kept)", lambda s: s["events_answered"].get("deferred", 0)),
    ("Messages sent", lambda s: s["messages_sent"]),
    ("World writes done", lambda s: s["world_writes_done"]),
    ("Writes the world refused", lambda s: s["world_writes_the_world_refused"]),
    ("Actions the policy allowed", lambda s: s["policy_allowed"]),
    ("Actions the policy refused", lambda s: sum(s["policy_refusals_by_rule"].values())),
    ("Opt-outs written", lambda s: s["opt_outs_written"]),
    ("Pilot orders placed", lambda s: s["pilot_orders_placed"]),
    ("Repeats replayed, not resent", lambda s: s["repeats_replayed_not_resent"]),
    ("Repeats skipped by the record guard", lambda s: s["repeats_skipped_record_unchanged"]),
    ("Writes retried after a 503", lambda s: s["writes_retried_after_a_transient_failure"]),
    ("Model calls sent", lambda s: s["model_calls"].get("sent", 0)),
    ("Model cost (USD)", lambda s: f"{s['model_cost_usd']:.3f}"),
]


def main() -> None:
    summaries = {r: json.loads((ROOT / "traces" / r / "summary.json").read_text()) for r in RUNS}
    print("| | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for label, value in ROWS:
        print(f"| {label} | " + " | ".join(str(value(summaries[r])) for r in RUNS) + " |")
    print()
    print("| Rule | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    rules = sorted({k for s in summaries.values() for k in s["policy_refusals_by_rule"]}, key=lambda r: int(r[1:]))
    for rule in rules:
        print(
            f"| {rule} | " + " | ".join(str(summaries[r]["policy_refusals_by_rule"].get(rule, 0)) for r in RUNS) + " |"
        )
    print()
    by_agent: defaultdict[str, dict[str, float]] = defaultdict(dict)
    for r in RUNS:
        for agent, cost in summaries[r]["model_cost_usd_by_agent"].items():
            by_agent[agent][r] = cost
    print("| Agent | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for agent in sorted(by_agent):
        print(f"| {agent} | " + " | ".join(f"{by_agent[agent].get(r, 0):.3f}" for r in RUNS) + " |")
    print()
    per_day: defaultdict[str, float] = defaultdict(float)
    for line in (ROOT / "workdir" / "model_calls.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            call = json.loads(line)
            per_day[str(call.get("time", ""))[:10]] += call.get("cost_usd") or 0.0
    print("| Day (UTC) | Model cost (USD), all runs and checks |")
    print("|---|---|")
    for day in sorted(per_day):
        print(f"| {day} | {per_day[day]:.3f} |")
    print()
    by_source: defaultdict[str, list[float]] = defaultdict(list)
    for path in sorted((ROOT / "traces").glob("*/model_calls.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                call = json.loads(line)
                by_source[call.get("cost_source") or "none"].append(call.get("cost_usd") or 0.0)
    print("| Source of the cost | Calls logged | Cost (USD) |")
    print("|---|---|---|")
    for source, costs in sorted(by_source.items()):
        print(f"| {source} | {len(costs)} | {sum(costs):.3f} |")


if __name__ == "__main__":
    main()
