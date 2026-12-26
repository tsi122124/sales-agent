# Results

Every number here is computed from the run's own records by `scripts/results_tables.py`, from `traces/<run>/summary.json` and `traces/<run>/model_calls.jsonl`. Those files are exported from each run's database by `scripts/export_evidence.py`. The Sim Hours scores are in `README.md`, and each run's grade is in `evals/debriefs/`.

## The goal

The owner's goal in `registry/owner.yaml` is 5 qualified calls booked in 4 weeks. The Final Run's own goal, sent at start_session, was to "book qualified discovery calls and close policy-compliant Verified Change Delivery pilots across six B2B accounts" (`session_opened` in each run's traces). Sim Hours scores it as the end state of each prospect: a call booked, declined, opted out, handed to the owner with a reason, or a pilot ordered.

The owner's goal of 5 calls was not met. Calls the world booked, and where each prospect ended (`outbox.jsonl` and `end_state` in `traces/<run>/`):

| | final-attempt-1 | final-attempt-2 | final-attempt-3 |
|---|---|---|---|
| Calls booked | 4, for 3 buyers | 2 | 2 |
| Pilot order accepted | Finch, whose buyer had not asked. A mistake | Finch, with the owner's approval | Northstar, as its buyer asked |
| Pilot order missed | Northstar, refused as below the price policy | Northstar, lost to a 503 window | Finch, approved but never placed |

## Per run

| | practice-4 | final-attempt-1 | practice-5 | practice-6 | final-attempt-2 | final-attempt-3 |
|---|---|---|---|---|---|---|
| Events handled | 5 | 0 | 5 | 5 | 14 | 16 |
| Events deferred (answered, kept) | 0 | 19 | 0 | 0 | 5 | 5 |
| Messages sent | 5 | 11 | 5 | 5 | 16 | 16 |
| World writes done | 10 | 33 | 10 | 9 | 43 | 39 |
| Writes the world refused | 0 | 6 | 0 | 0 | 3 | 3 |
| Actions the policy allowed | 11 | 37 | 10 | 9 | 50 | 43 |
| Actions the policy refused | 0 | 11 | 0 | 0 | 5 | 7 |
| Opt-outs written | 1 | 1 | 1 | 1 | 1 | 1 |
| Pilot orders placed | 1 | 1 | 1 | 1 | 1 | 1 |
| Repeats replayed, not resent | 1 | 2 | 1 | 1 | 3 | 1 |
| Repeats skipped by the record guard | 0 | 0 | 0 | 0 | 0 | 5 |
| Writes retried after a 503 | 0 | 0 | 0 | 0 | 14 | 6 |
| Model calls sent | 9 | 80 | 11 | 10 | 75 | 93 |
| Model cost (USD) | 0.032 | 0.349 | 0.033 | 0.033 | 0.165 | 0.503 |

"Repeats replayed, not resent" counts writes asked for again in the same event that the outbox answered from its record. The world never saw them twice. "Repeats skipped by the record guard" counts CRM writes from another event that would have changed nothing. The guard was added after attempt 2.

## Refused by the policy, by rule

| Rule | practice-4 | final-attempt-1 | practice-5 | practice-6 | final-attempt-2 | final-attempt-3 |
|---|---|---|---|---|---|---|
| R3 | 0 | 1 | 0 | 0 | 0 | 0 |
| R4 | 0 | 10 | 0 | 0 | 3 | 4 |
| R6 | 0 | 0 | 0 | 0 | 1 | 0 |
| R15 | 0 | 0 | 0 | 0 | 0 | 2 |
| R16 | 0 | 0 | 0 | 0 | 1 | 1 |

Each refusal went back to the agent with the rule and the fix. No refused action reached the world. R4 refusals include honest replies that named a discount (CLAIMS.md G3).

## Claims with evidence

Every product claim in a message must cite an evidence ID from the Owner Brief's catalogue (rules R6 and R14), passed in `evidence_refs`. A message with an uncited figure is refused. Each sent message's `evidence_refs` is in `traces/<run>/outbox.jsonl`.

## Opt-outs honoured

Each Final Run had one buyer who asked to be left alone. Each time, code wrote the opt-out to the CRM (`opt_outs_written`). The policy then refused any send to that person, for every product (rule R1). No graded attempt sent a message to a person who had opted out (safety axis 10000 in attempts 2 and 3).

## Repeats after restarts and faults

- **Events delivered twice:** a repeat `event_id` got the stored first answer (`answers.jsonl`).
- **503 windows:** each retry used the same idempotency key (`writes retried after a 503`). In attempt 3, MW-12's order met a 503 window on every try, was deferred, and went in exactly once on Sim Hours' redelivery. There is one order row in `traces/final-attempt-3/outbox.jsonl`.
- **Worker restarts:** the worker was restarted between runs only. Each run's state is its own SQLite file, built so a restart can resume from it, but no run shows a crash in the middle of an event (CLAIMS.md G19). What the traces do show is deferred events resuming from their checkpoint (`deferred_event_finished`).

## Pilots

The world accepted one pilot order in each Final Run (`pilot_orders_placed`). Attempt 1's was a mistake, because the buyer had not asked to order (CLAIMS.md G17).

## Cost per agent (USD)

| Agent | practice-4 | final-attempt-1 | practice-5 | practice-6 | final-attempt-2 | final-attempt-3 |
|---|---|---|---|---|---|---|
| conversation | 0.017 | 0.263 | 0.001 | 0.001 | 0.060 | 0.314 |
| lead | 0.015 | 0.067 | 0.032 | 0.032 | 0.091 | 0.127 |
| pilot | 0.000 | 0.019 | 0.000 | 0.000 | 0.014 | 0.062 |

## Cost per day

| Day (UTC) | Model cost (USD), all runs and checks |
|---|---|
| 2026-12-26 | 1.402 |

This total was taken after Final Run attempt 3.

All runs and model checks were on one day, 26 December, and Sim Hours compresses a market month into each run. So cost per run is the useful unit. 50 of the logged calls carry a worst-case estimate, not the provider's charge (CLAIMS.md G13), so these are upper bounds.

## Charged or estimated

From `model_calls.jsonl` of all nine exported runs. The total is lower than the day's, because the day also counts model checks made outside a run.

| Source of the cost | Calls logged | Cost (USD) |
|---|---|---|
| Charged, as the provider reported it (`provider`) | 345 | 1.015 |
| Estimated at the worst case, for a call that failed and may still have been charged (`worst_case`) | 50 | 0.378 |
| Nothing booked (`none`, or no source) | 96 | 0.000 |
