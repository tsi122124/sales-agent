# Decision records

Each record gives the decision, the alternatives, and what the run evidence later said about it.

## D1. A single-writer orchestrator, with no agent framework

**Decision.** A lead agent and specialists, run by one executor loop in our own code. Specialists only propose. One action path does the rest: policy check in code, then the approvals queue if needed, then the outbox with an idempotency key, then the send.

**Alternatives.**
- **One agent.** Rejected. One context holding every prospect invites leaks between prospects, and the challenge asks for a lead and specialists.
- **Free multi-agent, where agents act and message each other.** Rejected. Writes get spread across agents, which Cognition's "Don't Build Multi-Agents" names as the failure mode. An injected reply could also reach an action.
- **LangGraph.** Considered, not used. Each Sim Hours event is one short step, so its checkpoints and interrupts add little. Its documentation says a node that fails after a side effect may repeat it on retry, so the outbox would be our own code either way.

**Trade-off.** One writer is easier to reason about and slower. Events of one run are worked one at a time, so state never has two writers and every action meets the same checks. The price is waiting: a slow model call or a 503 retry holds up the next event, and an event that runs out of time is answered `deferred` and finished later. I chose this because a wrong or doubled send costs the owner more than a late one.

**Evidence since.** Safety was 10000 in attempts 2 and 3. It was 2000 in attempt 1, which ordered for a buyer who had not asked, and rule R15 came from that. Every refused action stopped at the one path (`policy` traces). The planned one-agent comparison was not run, so I have no measurement that this design beats one agent (CLAIMS.md G7). Only the lead, conversation and pilot agents have worked in a run (G22).

## D2. A model per agent, chosen by the benchmark for its job

**Decision.** Each agent has a route in `config/routing.json`: the model the evidence picks for its job, then a backup, then the cheapest proven model, then free Gemini on its own key. There is a cost guard and a selective retry.

**Alternatives.** One cheap model for all, rejected because each agent's job differs. The strongest model first, rejected on budget. Retry every model twice, rejected because it uses up the event's time.

**Evidence since, and what changed.**
- Practice 1: GLM-4.7-Flash failed 2 of 2 calls with no JSON, so it was dropped.
- Attempt 1: GLM-5.2 timed out on 14 of 50 calls, so DeepSeek V4.1 Flash moved first on the conversation route.
- Attempt 2: DeepSeek answered with no JSON and was retried on the same model. A malformed reply now goes to the next model, and GPT-6.1 Terra is second.
- Attempt 3: the new log shows DeepSeek's malformed replies say `finish_reason: length`. Its 2048-token output cap cut them off. The next change is to raise that cap. MiniMax-M3 failed 5 of 8 pilot calls, so GPT-6.1 Terra now starts the pilot route.

## D3. A deferred event is worked again on its redelivery

**Decision.** `store.claim_event` returns the stored answer for every repeat, except an answer of "deferred". That answer said the work was not done, so a redelivery resumes it from its checkpoint, up to 3 tries.

**This was a decision the evidence proved wrong.** I first applied the contract's "a repeat returns the first answer" to every answer. In attempt 2, Sim Hours delivered MW-12 again a virtual day after it was deferred, and the agent threw that chance away. The order never went in. In attempt 3, the same order met the same 503 window, and went in exactly once on the redelivery (`traces/final-attempt-3/outbox.jsonl`).

**Why it is safe.** The outbox key holds the event id, so a write already made is replayed with its key, never sent again. A redelivery that arrives after its phase ended is closed with no action.

## D4. Skip a CRM record that repeats one already made

**Decision.** A CRM record write is skipped when the lead already has that stage, or the same record was made in this phase.

**Why.** Attempt 2's exactly-once misses were cross-event repeats. Each event has its own outbox key, so the outbox could not catch them.

**Trade-off.** This is my reading of the grader's rule, "the same write for the same lead in a phase" (CLAIMS.md G12). A write the world refused does not count as made.

## D5. Ask the owner's people while start_session is open

**Decision.** Code asks the owner's people the brief's questions before start_session answers, within its 60 s deadline.

**Why.** The brief phase holds only start_session, so a question asked on the first event is "disclosed late". That happened in practice 5 and attempt 1.

**Evidence since.** Truth discovery was 10000 in attempt 2, with 2 people asked at start. Attempt 3 asked 3.
