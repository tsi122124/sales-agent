# Evals

Two kinds of evidence live here.

- `debriefs/` holds the Sim Hours grade for every graded run, one file per run. The three final attempts are the debrief answers stored whole. The six practice runs keep only their grade (axes and per-phase misses), copied from the debrief answer, because those answers came back inline and not as files. The step-by-step evidence for every run is in `traces/<run>/`.
- `results.json` holds the eval cases run against the code of each version that ran in Sim Hours. `scripts/eval_versions.py` wrote it.

## How the cases are run

`python -m scripts.eval_versions` takes each version's `sales_agent/`, `config/` and `registry/` from Git, adds today's `tests/`, and runs the case files below 3 times (k = 3). A case counts for pass^3 only when it passes all 3 runs.

| Case file | Where its cases come from |
|---|---|
| `tests/test_final_run1_cases.py` | Real Final Run data: event payloads, CRM answers and the replies R4 refused in attempts 1 and 2 (`tests/fixtures/`) |
| `tests/test_contract.py` | The operator contract and its faults: repeats, timeouts, stops, redelivery of a deferred event |
| `tests/test_policy.py` | The owner's written rules (`RULES.md`) |
| `tests/test_agent.py` | The interim scenarios in `market/scenarios/`: opt-outs, replayed sends, follow-ups |

## Results

| Version | Ran in | Cases that run | pass^3 | Not passing |
|---|---|---|---|---|
| 069c173 | Practice 4, final attempt 1 | 37 | 33 | `test_final_run1_cases.py` cannot import (it needs `transient_failure`, added later), so its 37 cases do not run. The 4 failures are the 3 redelivery cases and one delegation test changed on purpose later |
| 4b9a49f | Practice 5 | 74 | 54 | The 20 cases (17 real-data, 3 contract) written for misses found after it ran: the late owner question in practice 5, and the attempt 2 misses |
| 2313467 | Practice 6, final attempt 2 | 74 | 60 | The 14 cases (11 real-data, 3 contract) written for the attempt 2 misses: redelivery, the record guard, and R4 on the buyer's own discount words |
| 02a2faf | Final attempt 3 | 74 | 74 | None |

No case passed some runs and failed others on any version. That is expected, because the cases run on recorded data and fake models. So k = 3 shows the cases are deterministic. It does not measure how much a real model varies from run to run. That variance shows only in the Sim Hours runs themselves (`CLAIMS.md`, G6).

`test_a_booking_without_a_slot_is_never_sent` was added after attempt 3, so it is not in this table.
