# ML-CARP V1.6 — Generalizable composite skills

Simulation-only additive upgrade. Requires the installed V1.5 patch and its
dependencies. Extract the files into C:\robot_research\ML-CARP. No original
files are replaced; Stage 1–7 GitHub, frozen model files, original experience
memory, coordinator and native safety implementation remain unchanged.

## Architecture

V1.5 let an LLM suggest abstract recovery capabilities, let the native system
ground and compile their registered implementations, and offline-promote a
verified composite. V1.6 tests whether those composites transfer to unseen
simulator seeds without calling the LLM again. Three explicit policies:

* exact (default): same scenario, backend, seed, cell, state, observation
  values (1e-4 tolerance), current effective skill contracts and budget.
* similar: same scenario, backend, cell, failure type, state and contracts;
  seed can differ. Require all eight finite geometry features, identical
  observation keys and nongeometry values, plus individual distance gates.
* adaptive: similar, but allow visible/reachable/trajectory flags to change
  consistently with the request; viewpoint, safe and grasped must match.
  Try the exact stored sequence first. If it is infeasible, run the bounded
  V1.4.6 compiler using all source actions as unordered intent. Only
  registered supports can be added or reordered, never remove source actions
  or replace the grasp. Every final path is validated from observed state.

The fixed distance limits are experimental retrieval thresholds, NOT physical
safety tolerances: dock error 0.025 m; dock yaw 0.125 rad; cell yaw and grasp
yaw 0.15 rad each; object displacement, nearest AABB gap, nearest center,
and TCP-grasp distance normalized features 0.15 each. Divide absolute feature
differences by these limits; every normalized difference must be <=1 and the
RMS must be <=0.65. Missing/nonfinite geometry rejects generalization.
Angular differences are deliberately not wrapped (conservative near boundaries).
No fitting or calibration on holdout runs.

At most three distinct paths are admitted. Eligibility sorts exact before
similar, unchanged before adapted, then distance and deterministic tie-breaks.
Native frozen-model score and existing V1.4.5 geometry penalty rank those
paths afresh; no new score weight is fitted. The existing V1.5 execution and
coordinator path retains authority. No LLM fallback in library-only mode;
no second library attempt after a failed grasp. No automatic library writes.

A snapshot and hash of the library are logged. Requests capture actions,
source actions/seed, match mode, normalized deltas, RMS, changed state flags
and whether compilation adapted the path. The verifier reconstructs lookup
and ranking from the snapshot and current request, then checks actual action,
planner, persistent verified memory and coordinator records. It does not
independently reproduce model inference or certify physical safety.

## 1. Regression tests

    .\.venv\Scripts\python.exe -m unittest test_v16.Tests -v

Full regression (development result: 132 passed, including 11 V1.6 tests):

    .\.venv\Scripts\python.exe -m unittest test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Mock API, robot and verifier integration, including actual compiler execution
on a changed contract state, transfer audit tampering, and isolated memory.
No live PyBullet, Ollama or real Hiwonder hardware was tested here.

## 2. First unseen seed

Use an existing composite_skills_v15.json (both V1.5 and V1.4.6 records).
Do not replace it. Default memory is fresh per dataset. Change dataset name
if already used.

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v16.py `
        --iam-root $iam `
        --dataset dataset_v16_similar1 `
        --scenario yaw `
        --seed 2300001 `
        --assist-after 0 `
        --arbitration-mode intent-only `
        --provider library `
        --skill-library composite_skills_v15.json `
        --reuse-policy similar

    .\.venv\Scripts\python.exe verify_v16.py dataset_v16_similar1

Target (not guaranteed): mission_success true, collisions 0,
cross_seed_library_success 1, llm_calls 0. If there was no eligible
context, library_no_match_requests may be 1; that is a genuine negative
transfer result, not a software error. If assistance_requests=0, native
success is not evidence of transfer. Use evidence in summary_v16.json.

## 3. Paired generalization experiment

Run exact, similar and adaptive on the same fixed five seeds; each arm has
fresh memory and a frozen single source library snapshot.

    .\run_v16_generalization.ps1 -IamRoot $iam -SkillLibrary composite_skills_v15.json -Prefix dataset_v16_holdout1

If script execution is restricted, use the individual command above with
new dataset names for each seed and policy. The script rejects seeds present
in the source library and records every attempted run in results.csv.
Check model training seed lists (models_v06b/scene_folds.csv and
models_v07b/scene_folds.csv) and earlier experiment records separately before
calling the seeds fully held out. The five seeds are proposed, not verified
to be unseen by the original model training or all earlier experiments.

Report all runs, including no native failure, no match, failed verification,
and failed missions. For transfer coverage use requests with a match divided
by all assistance requests; separately report verified transfer success
per assistance-requiring run and overall mission success. Exact with an
unseen seed should not retrieve. Compare the same seeds, do not tune
thresholds after seeing results. Not a statistical proof with five seeds.

## 4. Optional new discovery after the holdout is finished

    .\.venv\Scripts\python.exe -u iam_carp_v16.py `
        --iam-root $iam --dataset dataset_v16_discovery1 `
        --scenario yaw --seed 2300010 --assist-after 0 `
        --arbitration-mode intent-only --provider ollama `
        --llm-model qwen2.5:7b --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v16.py dataset_v16_discovery1

Only a fully verified automatic candidate-free discovery in a successful
collision-free mission can be promoted offline; use a separate library copy
after evaluation.

    Copy-Item composite_skills_v15.json composite_skills_v16_expanded.json
    .\.venv\Scripts\python.exe carp_v16_library.py dataset_v16_discovery1 --library composite_skills_v16_expanded.json

The promotion tool also accepts audited V1.4.6 and V1.5 discoveries. Transfer
results themselves are intentionally NOT promoted in V1.6, to avoid turning
the holdout into training data. Unsupported LLM ideas remain non-executable.

## Interpretation

- library_reference_overlap: library-selected sequence also appeared among
  planner reference candidates. It is not reference-only selection.
- reference_only_selections: conventional-only winner, no LLM or library.
- cross_seed_library_selections / success: retrieved from a different source
  seed; success counts only complete safe, verified, retained sequence in a
  successful episode and collision-free successful mission.
- adapted_library_selections / success: source sequence changed through
  symbolic prerequisite completion under the same success rule.
- library_selection_evidence: detailed source provenance and verified success
  for the selected path. A near match is a hypothesis, not proof of success.

A different seed does not necessarily imply a materially different state.
Report observed normalized deltas, state changes, and adapted action order.
Do not claim the system invented new actuator primitives. New executable
composites reuse existing registered actions; unsupported new primitives,
geometry threshold calibration, cross-family generalization, and safe
hardware validation are separate future research.
