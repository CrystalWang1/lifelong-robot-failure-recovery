# ML-CARP V1.5 — Capability reasoning and verified composite replay

Additive simulation-only patch requiring working V1.4.6 and all its
dependencies. Extract into C:\robot_research\ML-CARP. No preceding source
files or Stage 1–7 GitHub source are modified.

## New architecture

The LLM receives measured observations, abstract failure history, semantic
capability descriptions and hypotheses. It does NOT receive adapter skill
names, their low-level contracts, or reference candidate sequences. It
proposes up to three semantic mechanisms and optional supporting
capabilities, e.g. ALIGN_GRASP_ORIENTATION + CORRECT_BASE_ALIGNMENT.
Hypotheses are tentative labels, not proven causes.

The local grounder maps available capabilities to live registered skills.
Some concepts have multiple implementations (e.g. INCREASE_APPROACH_CLEARANCE
can map to HIGH or HIGHER). It expands up to 12 distinct installed-skill
intents, then uses V146 ordering/completion and original independent
validation. Frozen model scoring, V145 uncalibrated geometry heuristic,
execution guards and coordinator remain unchanged. Candidate-free semantic
proposals are not proof of new primitive skill invention. Unsupported ideas
(up to two short strings) are recorded for research only, never executed.

The new composite library is an explicit offline promotion tool. It runs
the complete original V146 or V15 verifier, requires a successful
collision-free automatic candidate-free mission, and promotes only a
fully executed, verified, retained, LLM-derived sequence in a successful
episode. Each record stores exact action order, live contract snapshot,
scope, observation/state, originating request and hashes of evidence files.
No change to original model or 100-record experience memory. Library file
is separate, bounded to 100 records and written atomically; trusted local
operator use (not a signed security boundary or hardware certificate).
Do not run concurrent promotion processes.

Library-only replay matches exact scenario, seed, backend, cell, observed
state, recorded observation keys and values (absolute numeric tolerance
1e-4, same nonnumeric types/values), current effective contracts, excluded
actions and remaining budget. It then validates and scores exact stored
paths afresh. At most three matches. No LLM call, no recompilation or
permission bypass. Unknown contexts do not match; no fallback to LLM in
library-only mode. Same-seed reuse is a controlled demonstration, not a
claim of generalization. No second library attempt after a failed grasp.
The runtime stores a registry snapshot and hash in its dataset for audit.

## 1. Tests

    .\.venv\Scripts\python.exe -m unittest test_v15.Tests -v

Expected: 10 tests. Full regression:

    .\.venv\Scripts\python.exe -m unittest test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Expected: 121 tests passed. Mock API and mock robot integration, including
V146 dataset promotion, V15 discovery and exact replay. No live Ollama,
PyBullet or hardware validation by the development workspace.

## 2. Promote the actual successful V146 recovery

The user's dataset_v146_intent1 has reported all four recovery steps verified,
one successful full placement, zero collisions, and a novel LLM-derived
selected path. Do not delete this original dataset or its memory file.

    .\.venv\Scripts\python.exe carp_v15_library.py dataset_v146_intent1 `
        --library composite_skills_v15.json

This reruns verify_v146 on the original dataset and attempts to register its
exact ordered path. A failed audit or ineligible execution must not promote.
Repeating promotion of identical evidence is idempotent.

## 3. Demonstrate exact reuse, without an LLM

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v15.py `
        --iam-root $iam `
        --dataset dataset_v15_reuse1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --arbitration-mode intent-only `
        --provider library `
        --skill-library composite_skills_v15.json

    .\.venv\Scripts\python.exe verify_v15.py dataset_v15_reuse1

Use correct IAM path and a new empty dataset directory. Default memory file
is fresh in each dataset. Expected target result (not guaranteed):
mission_success true, collisions 0, library_selections 1,
library_reuse_success 1 and llm_calls 0. A mismatch or runtime guard
failure is a safe failure, not a successful skill reuse.

## 4. Test capability-level LLM discovery

    .\.venv\Scripts\python.exe -u iam_carp_v15.py `
        --iam-root $iam `
        --dataset dataset_v15_discovery1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --assist-rounds 2 `
        --arbitration-mode intent-only `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v15.py dataset_v15_discovery1

V15 uses hidden candidate context only. Hybrid arbitration remains available
for automatic discovery via --arbitration-mode hybrid, using a separate
dataset. A conventional plan can win in hybrid mode; it is not credited to
the LLM. For manual mode use exact request_id with proposals and ideas.

Example model output (not a prescribed answer):

{"proposals":[{"hypothesis":"orientation_mismatch","mechanism":"ALIGN_GRASP_ORIENTATION","supports":["CORRECT_BASE_ALIGNMENT"]}],"new_capability_ideas":[]}

The LLM is not asked to provide skill order or robot-specific actions.
The grounder determines concrete skills and V146 determines sequencing.
A successful V15 discovery can be promoted using the same promotion command,
replacing dataset_v146_intent1 with dataset_v15_discovery1.

## Evidence

ASSIST_CAPABILITIES records hypothesis, semantic proposals, non-executable
ideas and exact grounding expansions. ASSIST_RAW_ALTERNATIVES in V15
records grounded skill intents, NOT the raw LLM content. ASSIST_ARBITRATION
records all resulting paths and original model/advisory score evidence.
ASSIST_SELECTED adds library_ids, when applicable. The verifier replays
capability grounding, compiler, ranking with logged score evidence, and
registry matching against the captured snapshot; confirms actual plan,
execution outcomes, memory and coordinator joins. It does not independently
recompute XGBoost predictions or certify physical safety.

Metrics:
- raw_llm_capability_proposals
- grounded_intents
- unimplemented_capability_ideas_logged
- llm_derived_selections (indices refer to grounded intents)
- library_selections
- library_reuse_success
- llm_calls, mission_success, collisions, verified_assisted_actions

A stored composite is a reusable abstraction over already supported skills,
not a newly invented actuator primitive. Capability generalization,
calibrated geometry scoring, durable validation across diverse contexts,
novel primitive implementation, and physical hardware remain future work.
