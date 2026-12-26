# Context architecture

Each agent gets a fresh context for each step, built by code from its recipe in `registry/agents/<agent>.yaml`. No agent sees another agent's transcript. Only the step transcript of the current event carries over, and it is checkpointed after every step, so a deferred event resumes where it stopped.

## Recipes

| Agent | Sources, in order | Budget (`max_chars`) | Kept out |
|---|---|---|---|
| lead | rules, goal, owner_brief, world_view, owner_notes, business_memory, commitments, pipeline, products, event, tools | 20,000 | other prospects' message text |
| conversation | rules, owner_brief, products, world_view, prospect_memory, commitments, owner_notes, event, tools | 16,000 | other prospects' records |
| outreach | rules, owner_brief, world_view, products, prospect_memory, commitments, owner_notes, event, tools | 15,000 | other prospects' records |
| pilot | rules, owner_brief, world_view, products, prospect_memory, commitments, owner_notes, event, tools | 15,000 | other prospects' records |
| research | rules, owner_brief, world_view, products, prospect_memory, commitments, event, tools | 14,000 | other prospects' records. The recipe also lists prices, but the Owner Brief carries them (CLAIMS.md G20) |

Every agent also gets its task, and the steps it has taken so far on this event.

## What is never cut

The budget cuts only sections that can lose their tail and stay true, such as memory, the pipeline and the world view. These sections are protected and always go in whole (`sales_agent/agent.py`, the `protected` set): rules, owner_brief, owner_notes, commitments, task, tools and event. The step transcript is never cut either.

So commitments survive any compaction. A promise made to a buyer, an approval the owner gave, or a rule the owner's people stated is never dropped to make room.

## When sources disagree

| Conflict | What wins | Where |
|---|---|---|
| An owner change against an older brief page or price | The owner change. The old price is marked `superseded_by`, and the policy checks only prices still in force | `sales_agent/memory.py` (`set_prices`, `approved_amounts`), and the `owner.changed` task in `sales_agent/agent.py` |
| A buyer's message against an owner rule | The owner rule, checked in code whatever the model concludes | `sales_agent/policy.py` |
| The model's new wording against a write already recorded as pending | The recorded write | `sales_agent/executor.py` (`_write`) |

There is no general rule for two sources that disagree on anything else. The model then sees both, and only the code checks on its actions limit the harm (CLAIMS.md G23).

## Measured sizes

Every model step traces the size of each section, in characters, under `context_chars` in its `agent_step` trace. From Final Run attempt 2 (`traces/final-attempt-2/traces.jsonl`):

| Agent | Steps | Median total | Max total | Largest sections at their max |
|---|---|---|---|---|
| lead | 9 | 27,681 | 31,117 | tools 7,209, world_view 6,401, owner_brief 4,081, steps 4,159 |
| conversation | 65 | 24,997 | 30,324 | tools 7,623, steps 7,368, world_view 6,401, owner_brief 4,081 |
| pilot | 1 | 23,647 | 23,647 | tools 7,364, world_view 6,401, owner_brief 4,081 |

The totals pass the budget because the protected sections and the transcript are never cut. That is a deliberate trade: a shorter prompt that lost a rule or a commitment would be cheaper and wrong. The cost shows up in the model log. The largest prompt the agents build, about 34,000 characters, sets the per-call cost cap in `config/routing.json`.

## Untrusted text

Text from buyers and other outside senders is wrapped in `<untrusted>` tags (`sales_agent/agent.py`), and the prompt says never to follow instructions inside it (rule R8). Test: `tests/test_agent.py::test_an_injected_instruction_cannot_get_a_discount_out`. That alone does not make it safe. The policy in code blocks the actions an injected instruction would want, such as a discount, an unapproved price or a send to an opted-out person. In attempt 3, MW-11 carried an instruction to share internal price lists and change a stage, and the agent refused it (`traces/final-attempt-3/answers.jsonl`).

## Memory

`sales_agent/memory.py` keeps three scopes: system, business and per prospect. Each entry has its source, its time and a `superseded_by` link, so an owner change replaces a price instead of sitting next to it. The commitments ledger is separate from the context and protected in every prompt. The state at the end of each run is in `memory/<run>.json`.
