# Stage 2 — KB + Value + Search for Lifelong Robot Recovery

This repository continues Stage 1 while keeping the Stage 1 repository frozen.

## Core principle
**KB remembers. Value generalizes. Search composes. LLM discovers. Execution validates.**

## Research question
Can a robot retain validated recovery knowledge in an explicit knowledge base, estimate the probability that each known recovery will succeed, search over recovery strategies, and invoke a foundation model only when known recoveries are insufficient?

## Starting benchmark
1. TRANSIENT_ACTUATOR_JAM → RETRY_MOTION
2. POST_PLAN_TARGET_DISPLACEMENT → REPLAN_ARM_TO_OBSERVED_OBJECT
3. TRANSIENT_IK_FAILURE → RETRY_ARM_IK
4. POST_GRASP_OBJECT_LOSS → REACQUIRE_OBJECT

## Repository layout
- `configs/` experiment configuration
- `data/` KB snapshots and episode outcomes
- `docs/` research plan and architecture
- `experiments/` runnable experiments
- `models/` value/policy models
- `results/` summaries and plots
- `src/` reusable Stage 2 modules
- `tests/` unit/integration tests

## Experimental sequence
1. Exact KB retrieval.
2. Nearest-neighbor KB retrieval.
3. Learned value model: `V(state, skill)=P(success)`.
4. KB + value ranking.
5. Search over short recovery sequences.
6. Selective LLM expansion only when known recovery value is low.

The first runnable experiment should be `experiments/01_kb_retrieval_baseline.py`.
