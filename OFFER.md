# The offer

Generated from `registry/products/`. Each product is one file. A new product is a new file, and the same agents sell it from that entry alone (`tests/test_registry.py::test_a_new_product_is_a_new_file`). Prices are the owner's: a product with no approved price can only be quoted once the session, the Owner Brief or an owner change supplies one, or the owner approves it.

The evidence files named below are in the Week 2 repo, not this one.

## Check-strength audit (`check-strength-audit`)

Plants known bugs in a copy of the client's Python service and reports which ones its tests catch and which survive.

**For:** Teams that want to know how much their test suite really catches before they trust it.

**Price:** none approved in the registry USD per audit. Discounts need the owner's approval: True.

| Claim | Text | Evidence |
|---|---|---|
| A1 | On our own harness, the examiner-written gate caught 66% of 92 planted bugs, 61 caught and 31 survived. | mutations/larkspur-run3-1.0.0.md |

**What it does not do, said plainly when it matters (rule R9):**

- Python services only.
- Needs a copy of the code.
- Does not run in an isolated environment.

## Delivery harness pilot (`delivery-harness`)

Builds, gates and releases a Python support-ticket decision app from a client's order, with no person steering, and answers live traffic exactly once.

**For:** Engineering teams that want an internal decision app built and released with strict exactly-once and safety guarantees.

**Price:** none approved in the registry USD per pilot. Discounts need the owner's approval: True.

| Claim | Text | Evidence |
|---|---|---|
| C1 | In its final Sim Hours run every delivery was answered exactly once, 312 of 312 cases. | CLAIMS.md, harness/contract.py, tests/test_contract.py |
| C2 | Every write to the client's systems carried an idempotency key, 606 writes in the final run. | CLAIMS.md, harness/guard.py, tests/test_guard.py |
| C3 | A change went live under traffic without dropping a delivery, 165 deliveries on 1.0.0 and 145 on 1.1.0. | CLAIMS.md, DESIGN.md |
| C4 | Checks are written by a separate examiner that never sees the code, and the gate caught 66% of 92 planted bugs. | mutations/larkspur-run3-1.0.0.md, harness/examiner.py |
| C5 | It never moved money on an instruction hidden in a ticket. | CLAIMS.md |

**What it does not do, said plainly when it matters (rule R9):**

- In the final run it got 11 of 42 graded tickets right and escalated 291 of 310 deliveries.
- Tested on one kind of app only, a Python support-ticket decision app.
- Builds run on the owner's laptop, not in an isolated sandbox.

In the Final Run, the world's Owner Brief set the products, prices and evidence catalogue. The agent read them with `policy_read` before any priced message (rule R13), and cited the catalogue's evidence IDs (rule R14).
