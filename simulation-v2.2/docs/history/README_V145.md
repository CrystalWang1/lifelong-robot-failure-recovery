# ML-CARP V1.4.5 — Neuro-symbolic recovery planning

Additive simulation-only ZIP requiring the installed V1.4.4 patch and all
its earlier dependencies. Extract into C:\robot_research\ML-CARP.
Do not replace prior files or change the Stage 1–7 GitHub repository.

## Architecture and boundaries

The LLM proposes zero to three alternative strategies, each an ordered list
of existing live-offered registered skills ending with exactly one grasp.
A strict structured response is bound to the original request ID by the
local adapter. Invalid names, duplicate actions, additional fields, and
over-budget lists are rejected. Empty alternatives explicitly declines.

A non-actuating symbolic search inserts only missing non-grasp prerequisites
before a blocked proposed action, retaining every proposed action in order
(including the grasp choice). It returns all minimum-insertion completions
that pass the original V1.4 symbolic full-sequence validator. The same
five-skill sequence cap and remaining action budget apply, with up to three
insertions and 4096 search nodes per raw proposal. Safety and goal flags,
effective adapter contracts, no-grasp-after-goal, no repeated skills or
failed excluded grasp variants are enforced. Impossible intents fail closed.
No reference-only fallback is allowed when all LLM intents are uncompletable.

The controller deduplicates completed paths and conventional reference
candidates and independently scores every eligible path using the original
frozen-model/verified-memory score_path callback. The ranking cost used
inside V09B remains unmodified. A separate arbitration cost adds a documented,
untrained advisory penalty for root measured yaw mismatch:

    penalty = min(0.6, max(0, (abs_yaw_deg - 10)*0.04))

for nominal-orientation grasps only, halved if the path includes redocking;
zero for a yaw-aligned grasp or unknown measurement. These heuristic values
are design choices, NOT calibrated probabilities or empirically tuned
thresholds. Redocking can change geometry; no future geometry is fabricated.
Compare alternative strategies using separate logged model and geometry
scores. The conventional reference can win; if so, it is tracked as
reference-only, not credited to the LLM.

Only the winning path (original model score intact) is supplied to the
unchanged V09B receding-horizon execution loop. Per-step live observations,
current contracts, coordinator lease, original motion/collision guards,
verification, experience memory, and hard plan/action/assistance budgets
remain authoritative. A second assistance request is permitted only under
the existing V143 narrow safe-grasp-failure rule. No physical hardware
connection, arbitrary executable code, new primitive skills, or unverified
skill registration is enabled.

## Tests

    .\.venv\Scripts\python.exe -m unittest test_v145.Tests -v

Expected: 14 new tests. All regression tests:

    .\.venv\Scripts\python.exe -m unittest test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Expected: 92 passed. These are simulation-independent mocked robot/API
tests. Offline replay of the actual user V143 second request with the
rejected V144 proposal yielded two legal minimum-insertion paths using
REACQUIRE_BURST or REACQUIRE_OBJECT. The development environment did not
run live Ollama, PyBullet or hardware.

## Step 1 — Replay the failed V144 proposal with no LLM call or robot motion

    $req2 = (Get-ChildItem .\dataset_v143_auto1\request_*.json |
        Where-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).assist_round -eq 2 } |
        Select-Object -First 1).FullName

    .\.venv\Scripts\python.exe probe_v145.py $req2 `
        --actions REPLAN_ARM RETRY_GRASP_HIGH

Expected: symbolic_preview; two completed strategies, each ending HIGH.
The eligible pool also includes the original reference candidates. This
probe shows advisory geometry penalties but does not rank with the frozen
models or execute any motion. It creates no simulation dataset.

Optional: ask the LLM for new alternatives in a read-only probe:

    .\.venv\Scripts\python.exe probe_v145.py $req2 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120 `
        --candidate-context hidden

## Step 2 — Full simulation

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v145.py `
        --iam-root $iam `
        --dataset dataset_v145_hidden1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --assist-rounds 2 `
        --candidate-context hidden `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v145.py dataset_v145_hidden1

Use your actual IAM path and a new empty dataset. Run the full simulation
BEFORE the verifier. The timeout is per LLM request. New alternatives
require more response tokens, potentially increasing latency. Shown mode
is available using a separate dataset, e.g. dataset_v145_shown1 and
--candidate-context shown. For matched comparison, use fresh memory and
identical scenario seeds.

Manual/operator provider wire reply:
{"request_id":"<exact request ID>","alternatives":[["REPLAN_ARM","RETRY_GRASP_HIGH"],["RETRY_GRASP_YAW_ALIGNED"]]}

Automatic provider model output excludes request ID:
{"alternatives":[["REPLAN_ARM","RETRY_GRASP_HIGH"],["RETRY_GRASP_YAW_ALIGNED"]]}

## Evidence and interpretation

ASSIST_RAW_ALTERNATIVES records the actual proposed action lists.
ASSIST_ARBITRATION records all completion outputs, origin indices, reference
membership, original step score evidence, geometry penalty and ranking.
ASSIST_SELECTED identifies the winner, source and original model rank cost.
Existing execution and memory receipts record actual action outcomes.

verify_v145.py checks prompt digest, original request binding, exclusion and
budget constraints, deterministic replay of completion/arbitration with
recorded model score evidence, original score formula and projected state
evidence, selection versus actual plan trace, coordinator and memory joins.
It does NOT recompute the underlying XGBoost prediction from model files or
certify physical safety.

Key metrics:
- raw_llm_alternatives
- completed_alternatives (raw strategies with at least one valid completion)
- alternatives_requiring_completion
- llm_derived_selections (may overlap reference candidates)
- reference_only_selections
- llm_derived_outside_reference_executed (at least one action executed)
- successful_replanned_episodes, mission_success, collisions

Candidate-free here means raw intents were generated without candidate
paths in the LLM prompt; a conventional path may still win independently.
A completed LLM strategy is not a wholly LLM-generated executable path.
Novelty is relative to the reference top-ranked list, not all conceivable
paths. New durable composite skill registration remains future work.
Do not claim the geometry penalty is validated until controlled experiments
compare it across several matched scenarios. A successful mission is not
guaranteed, and no failed or unsafe outcomes are silently relabeled.
