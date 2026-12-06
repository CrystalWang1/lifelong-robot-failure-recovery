# Stage 2 Research Plan

## Motivation
Stage 1 showed that validated LLM recovery advice can be consolidated into a lightweight XGBoost student. It also showed a limitation: one global student is being asked to remember old skills, generalize to new states, and choose the recovery action.

Stage 2 separates these functions.

## Core hypothesis
An explicit validated recovery KB combined with a learned value function and recovery search will scale more gracefully than repeated global classifier retraining.

## Research questions
- RQ1: Can explicit KB retrieval reproduce the four Stage 1 skills without retraining?
- RQ2: Can a value model generalize better than exact/nearest retrieval?
- RQ3: Does KB + value reduce forgetting as the skill library grows?
- RQ4: Can search compose multi-step recoveries?
- RQ5: Can selective LLM escalation reduce teacher dependence?

## Baselines
1. Frozen Stage 1 global XGBoost student.
2. Exact KB retrieval.
3. Nearest-neighbor KB retrieval.
4. KB + value model.
5. KB + value + search.
6. KB + value + search + selective LLM expansion.

## Metrics
Verified task success, correct recovery action, old-skill retention, teacher escalation, local recovery rate, recovery latency, number of recovery steps, KB size, number of retraining events, unresolved failures, and value calibration.

## Experimental progression
### Phase A — KB only
Import the frozen Stage 1 validated KB. Test exact match, nearest neighbor, similarity threshold, and abstention.

### Phase B — Value model
Create `(state, skill, outcome)` data and train `V(s,a)=P(success|s,a)`.

### Phase C — Candidate ranking
Retrieve a small candidate set from the KB and rank candidates by value.

### Phase D — Multi-step recovery
Search over sequences such as:
`SEARCH_AND_REOBSERVE → REPLAN_ARM_TO_OBSERVED_OBJECT → REACQUIRE_OBJECT`.

### Phase E — LLM expansion
Escalate only if all known recovery values are below a threshold or all known attempts fail. Teacher proposals must still be execution-validated before entering permanent memory.

## Stage 1 artifacts to import
Bring over only the frozen four-skill model, frozen validated KB, feature definition, action ontology, execution/verification utilities, and UR5e workcell. Do not copy the historical Stage 1 experiment directory.

## Stage 2 success criterion
Before Stage 3, demonstrate at least 6–10 distinct recovery skills, low old-skill degradation, calibrated value estimates, multi-step search, lower teacher dependence than Stage 1, and an advantage over Stage 1 on a scaling benchmark.
