"""Run the policy in this code tree on every real action the runs recorded, and write each decision.

Run it in the old and the new tree, then compare the two files (evals/policy-replay/).
It uses each run's final state (CLAIMS.md G9). Run: python -m scripts.policy_replay workdir out.json
"""

import json
import pathlib
import sqlite3
import sys

from sales_agent import memory
from sales_agent.policy import Action, decide
from sales_agent.registry import load_registry
from sales_agent.world import ToolInfo

reg = load_registry()
out = []
for db_path in sorted(pathlib.Path(sys.argv[1]).glob("runs/*/agent.db")):
    db = sqlite3.connect(db_path)
    row = db.execute("select state from run_state").fetchone()
    if not row:
        continue
    state = memory.ensure(json.loads(row[0]))
    tools = {t["name"]: ToolInfo(**t) for t in state.get("tools", [])}
    if not tools:
        continue
    for tid, ev, kind, data in db.execute(
        "select id,event_id,kind,data from traces where kind in ('write_done','policy') order by id"
    ):
        d = json.loads(data)
        args = d.get("args")
        if not isinstance(args, dict) or d.get("tool") not in tools:
            continue
        if kind == "policy" and d.get("tier") in ("allow", "notify"):
            continue
        args = {k: v for k, v in args.items() if k != "idempotency_key"}
        action = Action(tools[d["tool"]], args, d.get("agent", "x"), d.get("purpose", ""), d.get("target", ""))
        dec = decide(action, json.loads(json.dumps(state)), reg, False)
        out.append(
            {
                "run": db_path.parent.name[:8],
                "id": tid,
                "event": ev,
                "was": kind if kind == "write_done" else f"refused {d.get('rule')}",
                "tool": d["tool"],
                "now": f"{dec.tier} {dec.rule}",
            }
        )
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=0))
print(len(out), "actions")
