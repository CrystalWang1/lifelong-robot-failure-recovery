# ML-CARP V1.4.6 — Unordered intent compilation

Additive simulation-only patch requiring working V1.4.5 and dependencies.
Extract into C:\robot_research\ML-CARP. No prior files or Stage 1–7 GitHub
source changed.

## Motivation

In the user's V145 hidden-candidate simulation (seed 2300000), the model
returned ["RETRY_GRASP_YAW_ALIGNED","REDOCK_BASE"]. The diagnostic choice
was promising, but V145 interpreted the list as fixed execution order and
correctly rejected grasp-then-redock. Zero recovery actions executed, zero
collisions, and the mission safely stopped.

V146 changes the LLM contract: each alternative is an UNORDERED SET of
installed, currently offered skill names, containing exactly one intended
grasp and zero or more supporting skills. The existing structured JSON
format is unchanged, but its meaning is explicit in the prompt. Each set
must have unique skills; duplicate sets (even in a different order) are
rejected. No execution order is taken from the LLM. The compiler considers
every permutation of the requested non-grasp supports, places the intended
grasp last, and uses V145 bounded prerequisite completion for each order.
Return all globally minimum-insertion valid completions. Each requested
skill is preserved; no grasp substitution, deletion, multiple grasps,
repeated actions, or unregistered actions. Impossible intents fail closed.

Limits: at most three intents, each at most five skills (including
insertions), at most 24 support permutations and 4096 completion nodes per
permutation per intent, at most three inserted prerequisites, and unchanged
remaining hard step/plan/assistance budgets. Each compiled path passes the
original V14 path validator. Frozen score and V145 geometry heuristic are
unchanged. The actual executor, protected coordinator lease, live skill
checks, collision filter, memory receipts and safe-failure-only second
round remain unchanged. This compiler does NOT certify physical feasibility
or allow arbitrary generated code or new primitive/composite registrations.

## Arbitration modes

- hybrid (default): rank compiled LLM intents and conventional reference
  paths together, as V145 did.
- intent-only: rank only compiled LLM intents; retain the conventional
  reference list for exact membership comparisons, not execution selection.
  Useful as a controlled research ablation. Does not bypass any safety
  check. Neither mode invokes conventional reference fallback if all
  LLM intents are uncompletable.

Both modes support hidden/shown candidate context as before. In hidden
mode, the complete reference candidate paths are not sent to the model.
"Outside reference" measures novelty relative to the bounded reference
list, not all possible plans. A compiler-derived sequence is not a
wholly model-generated executable sequence.

## 1. Tests

    .\.venv\Scripts\python.exe -m unittest test_v146.Tests -v

Expected: 19 V146 tests passed. Full mock regression:

    .\.venv\Scripts\python.exe -m unittest test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Expected: 111 tests passed. These use mock APIs and mock robot with actual
symbolic controller and coordinator logic. No live Ollama, PyBullet or
physical hardware was used in development.

## 2. Replay the actual V145 rejected intent

PowerShell:

    $req = (Get-ChildItem .\dataset_v145_hidden1\request_*.json |
        Select-Object -First 1).FullName

    .\.venv\Scripts\python.exe probe_v146.py $req `
        --actions RETRY_GRASP_YAW_ALIGNED REDOCK_BASE `
        --arbitration-mode intent-only

Expected two minimum-insertion symbolic sequences:

    REDOCK_BASE -> REACQUIRE_BURST -> REPLAN_ARM -> RETRY_GRASP_YAW_ALIGNED
    REDOCK_BASE -> REACQUIRE_OBJECT -> REPLAN_ARM -> RETRY_GRASP_YAW_ALIGNED

Both are verified offline against the actual logged V145 request. The probe
does not rank using the frozen model, execute motion, or create a dataset.

## 3. Full candidate-free simulation, intent-only test

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v146.py `
        --iam-root $iam `
        --dataset dataset_v146_intent1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --assist-rounds 2 `
        --candidate-context hidden `
        --arbitration-mode intent-only `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v146.py dataset_v146_intent1

Use the correct IAM path, an empty dataset directory, and fresh memory for
matched comparisons. Run actual simulation before invoking verifier.

A hybrid test uses --arbitration-mode hybrid with another empty dataset
(e.g. dataset_v146_hybrid1). The new model response may choose a different
intent than the previous run. No live success claim is made.

## Evidence

- ASSIST_RAW_ALTERNATIVES records original, unordered LLM intent arrays.
- ASSIST_ARBITRATION stores all compiler outputs, reordered completions,
  source membership, frozen model score evidence, and advisory penalty.
- ASSIST_SELECTED and executed action receipts identify the actual winner.
- intents_with_reordered_completions: raw intents yielding at least one
  valid path with changed order.
- reordered_intent_selections: selected paths whose LLM source intent was
  reordered. A reference-only selection has no LLM source indices.
- alternatives_requiring_completion: raw intents whose minimum insertion
  count is nonzero, separate from reordering.
- llm_derived_outside_reference_executed: LLM-derived paths outside the
  reference list with at least one real action executed, not necessarily
  mission success.
- As before, mission_success, collisions, verified_assisted_actions and
  retained outcomes measure actual results. Check multiple matched seeds
  and distinguish safe failure from successful recovery.

verify_v146.py replays deterministic compilation and arbitration from
original intents and logged model score evidence, verifies mode consistency,
and checks all existing safety, execution and memory joins. It does not
recompute XGBoost predictions or certify physical safety. The geometry
heuristic remains uncalibrated. No physical hardware or durable composite
skill generation is enabled by this patch.
