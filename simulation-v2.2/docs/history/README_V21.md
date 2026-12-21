# ML-CARP V2.1 — Autonomous Recovery and Adaptive Capability Repair

Additive simulation release. Requires the installed V2.0 and earlier ML-CARP
files. Extract into C:\robot_research\ML-CARP. Only new V2.1 files are added.
No existing native safety logic, frozen model weights, memory schema, skill
contracts, coordinator authority, or Stage 1–7 GitHub files are changed.
Do not use this experimental simulation release on physical hardware.

## Why this release

V2.0 demonstrated two distinct acquired composites and cross-seed reuse, but
the perception profile still failed. The recorded seed 2300102 intervention
shows successful redock and then a failed nine-frame consensus: five samples,
four misses, one inlier. The actual cause of bad localization is not established.
The seed 2300108 continual arm failed single-frame reacquisition; its frozen arm
stopped after an invalid LLM response. These scenes are development regressions,
not fresh holdout data.

The local planner now runs independently of the LLM and can retain verified
locally synthesized capabilities. An invalid LLM response is not credited as
a discovery, and does not necessarily cause a mission failure.

## Policy

1. Native loop and coordinator still enforce all live feasibility, freshness,
   execution, post-state and verification boundaries. The simulation defaults
   to assistance at step zero; later thresholds delay the added policy.
2. In auto mode, first try a compatible learned composite (same task/family,
   cell, backend, failure and live contract restrictions). In local-first mode
   skip the LLM when bounded local semantic alternatives have a symbolically
   completable path. This is a feasibility-based consultation heuristic,
   not a guarantee of mission success or calibrated confidence. Otherwise
   consult the configured LLM. A configured local-only provider never calls it.
3. Optional consult-first mode performs an LLM call when no eligible library
   match exists, for a comparison experiment. The LLM still receives
   candidate-free capability concepts, not actuator commands. Invalid,
   unavailable or declined automatic replies may fall back to independent
   local capabilities. Human/operator explicit rejection or refusal stops.
4. For a reported perception failure with no visible target, require the
   installed REACQUIRE_BURST consensus capability before executing a grasp
   under the assisted policy. A retained, safe failed REACQUIRE_OBJECT with
   no visible/reachable/trajectory state can trigger ONE fresh replan only
   if REACQUIRE_BURST is still live, authority and state are unchanged, and
   budgets allow. Exclude the failed action. Repaired plans must include
   robust consensus. Existing bounded safe grasp repair is retained.
5. If REACQUIRE_BURST itself fails, STOP. Do not weaken the three-inlier,
   15 mm criterion, exceed the nine samples or reuse an exhausted skill.
   No new viewpoint movement, extended measurement budget, or detector
   primitive is implemented. Those require separate adapter and sensing
   validation. In particular, seed 2300102 may still fail as it did in V2.0.
6. At most two assisted rounds, ten total action steps and six plans.
   Promotion requires a verified, wholly successful selected composite,
   collision-free successful mission, correct source, and a replayable
   audit. A repaired successful suffix can be retained with its own
   observed context; the failed prefix is NEVER labeled successful.
   Continual experiment freezes both libraries throughout testing.

The artifact includes explicit execution_origin, model call provenance,
local proposals, selection, exclusion and repair events, raw intervention
records where present, and separate local, LLM and library success metrics.
The assistance_source memory tag still records the routed provider/transport,
while execution_origin and index attribution identify the actual discovery
source. The existing V2.0 provider prompt/profile is reused.

## 1. Regression tests

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe -m unittest test_v21 -v

20 new tests; full regression passed 188 tests in development:

    .\.venv\Scripts\python.exe -m unittest test_v21.Tests test_v21.RecoveryTests test_v20.Tests test_v19.Tests test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Tests exercise the original loop/coordinator with mocked robot actions and model
responses: no-model recovery and library reuse, invalid/rejected/unavailable/
declined response fallback, safe single-frame failure repaired by robust burst,
failed consensus stop, missing robust alternative, unsafe state, changed state,
hard budget and audit tampering. No live PyBullet, Ollama or robot run here.

## 2. Two targeted regressions — no LLM required

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    foreach ($seed in @(2300102, 2300108)) {
        .\.venv\Scripts\python.exe -u iam_carp_v21.py `
            --iam-root $iam `
            --dataset "dataset_v21_local_$seed" `
            --scenario perception `
            --seed $seed `
            --provider local `
            --assist-after 0 `
            --assist-rounds 2
        .\.venv\Scripts\python.exe verify_v21.py "dataset_v21_local_$seed"
    }

Use fresh dataset names. Inspect mission_success, collisions, llm_calls,
local_requests, safe_failed_perception_replan_triggers,
successful_perception_repairs, request_diagnostics and perception_interventions.
A failed robust measurement remains a legitimate safe stop. For a direct
comparison use the same seeds with consult-first and a different dataset name:

    .\.venv\Scripts\python.exe -u iam_carp_v21.py `
        --iam-root $iam `
        --dataset dataset_v21_consult_2300108 `
        --scenario perception `
        --seed 2300108 `
        --provider ollama `
        --consultation-policy consult-first `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v21.py dataset_v21_consult_2300108

Do not force the actual provider to fail or claim that live malformed-response
recovery has occurred unless the logs show it. Controlled failures were tested
in mock regression tests.

## 3. Paired multi-family continual-learning pilot

    .\.venv\Scripts\python.exe -u continual_v21.py `
        --iam-root $iam `
        --experiment experiment_v21_multi1 `
        --families yaw dock perception `
        --seed-base 2300100 `
        --train-per-family 2 `
        --test-per-family 1 `
        --consultation-policy local-first `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_continual_v21.py experiment_v21_multi1

Same paired 18-mission schedule as V1.9/V2.0, for development comparison.
Both arms start with identical empty libraries, only the continual training
arm promotes. Source and trial conditions are replayed by the verifier.
A future run with a new name and --seed-base 2300300 provides candidate fresh
seeds, subject to checking other experiments/frozen model folds. An optional
consult-first replication with the same seeds and a distinct directory
compares consultation regimes, not independently sampled generalization.

Metrics:
- summary_continual_v21.json and skill_catalog_v21.json
- Mission success, collisions, local and model call counts, autonomous
  assisted successes, conditional LLM dependence, successful perception
  repairs, unique composite profiles, verified cross-seed reuse
- If both arms require zero LLM calls, percentage call reduction is undefined,
  not 100%. Report absolute counts and verified reuse instead.
- No claimed performance improvement until the actual simulator confirms it.

## New files

carp_v21_policy.py — local generation/routing and repair eligibility
carp_v21_generation.py — bounded local/LLM integration in native action loop
carp_v21_library.py — verified promotion, source attribution and deduplication
iam_carp_v21.py — simulator entry point
verify_v21.py — per-mission provenance and repair audit
continual_v21.py / verify_continual_v21.py — experiment and replay
test_v21.py / test_results_v21.txt — regression tests
