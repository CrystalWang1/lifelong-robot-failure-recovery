# ML-CARP V2.2 — Selective LLM-Assisted Capability Discovery Evaluation

Additive experiment/audit layer for the saved and installed V2.1 runtime.
Extract into C:\robot_research\ML-CARP. It does not change the runtime,
frozen models, learned-memory schema, registered skills, coordinator,
native guards, or GitHub Stage 1–7 repository. Simulation only.

## Research objective

V2.1 actual pilot: 18 audited missions, 6/9 successful per arm, zero collisions,
zero LLM calls, three distinct locally synthesized composites, two reused
across scenes. This demonstrates independence of LLM inference, but cannot
establish when general LLM reasoning adds value.

V2.2 preregisters matched scene seeds and compares three conditions:

A local_only: V2.1 explicit local provider, no LLM, no cross-mission library.
B llm_frozen: V2.1 auto provider, empty immutable library, optional LLM
  consultation and the same independent local fallback.
C llm_continual: same auto policy as B, with verified discoveries accumulated
  during training and a frozen learned library throughout test.

All arms have identical native models, per-mission fresh adaptive memory,
safety, eligible repair policy, effect checks and budgets. Every scene is
run once per arm. Arm order rotates. No forced failures, selection of
successful seeds, actuator changes, or fabricated observations.

Default consultation-policy consult-first is deliberately an experimental
ablation: B and C can consult an LLM even when local alternatives exist,
except C can use an eligible verified library path first. This gives the
LLM a genuine opportunity to contribute. A malformed, unavailable or
declined automatic reply may still fall back to independent local recovery.
For normal operation use local-first (the V2.1 strategy), or run a second
V2.2 experiment with --consultation-policy local-first for a selective-policy
comparison. A zero-call selective run is a legitimate result, not proof of
incremental LLM value. No additional actuator primitive has been added.

Contrasts:
- B-A: effect of allowing consultation under the chosen policy with
  no persistent composites.
- C-B: effect of continual library acquisition under the same LLM policy.
- C-A: combined difference.
There is no fourth local-only continual arm in this pilot, so C-B is not
an isolated estimate of LLM-specific knowledge accumulation as opposed to
local capability learning. V2.1 separately evaluated local continual learning.

## 1. Tests

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe -m unittest test_v22 -v

Ten V2.2 tests plus full selected regression suite (198 passed):

    .\.venv\Scripts\python.exe -m unittest test_v22.Tests test_v21.Tests test_v21.RecoveryTests test_v20.Tests test_v19.Tests test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Tests use the actual V2.1 software loop and mocked robot/sensor/LLM receipts;
full three-arm acquisition and held-out reuse, arm isolation, rotated
schedule, rejection fallback, novelty attribution, tampering and failed
run reporting are tested. Live Ollama/PyBullet/hardware were not run here.

## 2. Fresh-seed pilot (27 missions)

Run in PowerShell with existing IAM and Ollama installations:

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u continual_v22.py `
        --iam-root $iam `
        --experiment experiment_v22_compare1 `
        --families yaw dock perception `
        --seed-base 2300500 `
        --train-per-family 2 `
        --test-per-family 1 `
        --consultation-policy consult-first `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_continual_v22.py experiment_v22_compare1

Six training scenes and three test scenes, each run three times. Seeds
2300500–2300508 are new candidate seeds relative to the V1.9–V2.1 pilot
2300100–2300108; the runner checks the available frozen-model fold lists.
Check all other prior experiments to confirm true novelty; absent fold files
are reported. All libraries begin empty; only C promotes after a verified
collision-free successful mission. No promotions during test.

For a more stable evaluation set --train-per-family 3 --test-per-family 3
and a new seed base such as 2300600 (54 missions); do not reuse the pilot
directory. The small pilot is not sufficient for strong statistical claims.

## 3. Optional operational-mode comparison

Use the same pilot seeds and a DIFFERENT directory, e.g.
experiment_v22_selective1, and change --consultation-policy local-first.
This is a matched development comparison, not independent holdout evidence.
Both model-enabled arms now consult only when no locally completable
alternative is available and no eligible learned composite is routed.
A known robust perception failure can still stop; no threshold is relaxed.

## 4. Interpretation and audit outputs

- summary_continual_v22.json: per-arm train/test and per-family totals,
  paired contrasts and actual status of each model call. A success-rate
  difference of zero is a valid result. If the baseline never calls the
  LLM, relative call reduction is null rather than 100%.
- skill_catalog_v22.json: verified acquired records by origin and actual
  test reuse. The source record's execution_origin distinguishes LLM,
  local diagnostic, and shared compiler provenance.
- verified_llm_paths in the trial ledger: every fully executed and verified
  LLM-derived successful selected path is compared with an independently
  reconstructed bounded local intent/completion pool at the same recorded
  state. llm_incremental_path_successes counts successful paths absent
  from that pool; llm_shared_path_successes counts those also available
  locally. This addresses deduplication bias in source indices. It is NOT
  proof of causal necessity, overall superiority, novelty to all symbolic
  planners, or a new primitive. Compare matched mission outcomes as well.
- records_outside_source_local_pool and reused_records_outside_source_local_pool
  link the preceding source attribution to promoted IDs and verified reuse.
- llm_failure_recovered_missions counts successful collision-free missions
  with at least one rejected/unavailable/declined LLM result (not a causal
  attribution to the failure or a proof of LLM contribution).
- cycle_time_s is simulator-reported cycle time. elapsed_wall_s includes
  child process and verification elapsed time measured by the experiment
  host; it is observational timing, not simulated motion time or an
  independently reconstructible timing metric.
- complete_and_verified means all planned runs and promotion ledger entries
  audited, not that all missions succeeded.
- Native safety unchanged: safe stops and failed recoveries remain included.
  All physical deployment requires separate perception and actuator validation.

The two comparison scripts run the previously tested iam_carp_v21.py and
verify_v21.py unchanged, and reuse the verified V2.1 promotion routine.
No source from prior releases is overwritten.
