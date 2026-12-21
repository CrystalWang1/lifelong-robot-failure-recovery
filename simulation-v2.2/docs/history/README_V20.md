# ML-CARP V2.0 — Failure-aware capability reasoning

Additive simulation-only update based on V1.9 and its installed V1.3–V1.8
dependencies. Extract into C:\robot_research\ML-CARP alongside the previous
versions. No existing files, frozen models, native safety checks, coordinator,
verified memory format, or GitHub Stage 1–7 repository are modified. Do not
deploy this experimental layer directly to real hardware.

## Motivation and changes

The reported V1.9 18-trial pilot had 6/9 successes per arm overall (2/3
in test), zero recorded collisions and 3 vs 1 test LLM calls. Three learned
records across two families represented the same action path. This is
multi-context learning, not three unique new skills. The perception family
had unsuccessful cases, including a path-refusal/collision failure label;
that label does not establish a physical collision or root cause.

V2.0 separates tentative diagnosis, capability reasoning and execution:

1. Record tentative hypotheses tied to the observed failure labels, visibility,
   reachability, trajectory status and measured yaw/base deviations. Scenario
   profiles are metadata, not causal evidence. Missing values stay unknown.
2. The LLM proposes unordered semantic mechanisms and support needs, with
   measured evidence but no candidate sequence menu or native actuator names.
3. After a nonempty, valid grounded LLM proposal, the local diagnostic layer
   can independently add up to four distinct capability alternatives within
   the existing bound of 12 expansions. It cannot invent an actuator or
   bypass a failed provider call. It considers robust target measurement,
   base correction and alternative available grasp mechanisms. Path refusal
   can motivate an approach-clearance hypothesis, not assert an obstacle.
4. The existing bounded symbolic compiler and independent ranking validate
   prerequisites, geometry, current state and registered contracts. Advisory
   ranking penalties (0.20 for omitting robust measurement when perception
   failure is reported; 0.10 for omitting redock when measured position
   error >=45 mm or yaw error >=10 degrees, where available) are heuristic,
   not probabilities or calibrated safety limits. Existing orientation
   advisory is unchanged. They never override native checks.
5. Coordinator grants and revokes authority; native skills execute and verify
   each action, with fresh-state and suffix checks. Rejected proposals are
   not executed. The existing maximum of two assist rounds is retained.
6. Fully verified, successful collision-free automatic discoveries may be
   saved offline with provenance: LLM, local diagnostic, or both. Repeated
   paths within comparable anchored contexts are not re-promoted; distinct
   context anchors can still be retained. Library-only replay does not
   count as a new discovery. Frozen models and earlier libraries are untouched.

The system recombines registered skills, not arbitrary new robot primitives.
Library retrieval remains strictly scoped by family, backend, cell, initial
failure and live contracts. No claim of cross-family macro retrieval, novel
actuator synthesis, or combined-failure injection is made.

## 1. Run the regression tests

From your previously working PowerShell environment:

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe -m unittest test_v20.Tests -v

11 V2.0 tests; full regression suite passed 168 tests in development:

    .\.venv\Scripts\python.exe -m unittest test_v20.Tests test_v19.Tests test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

These tests use controlled/mock observations and provider/action receipts.
The mock provider persistently proposes yaw alignment; diagnostic alternatives
can yield different composites, verified provenance and later library reuse.
Tests cover bounded alternatives, tentative evidence, invalid responses,
ranking, promotion, holdout audit and tamper rejection. No live Ollama,
PyBullet, Hiwonder, or real robot test was conducted for this release.

## 2. Diagnose last experiment before running another

Read the V1.9 logs without changing them:

    .\.venv\Scripts\python.exe diagnose_recovery_v20.py experiment_v19_multi1 --family perception --output perception_v19_diagnostic.json

The report contains recorded failed-stage categories, available skills,
LLM proposals, local evidence hypotheses, selected paths and verified action
receipts. The optional output path must not already exist. Use --family all
for all profiles. A trial with no assistance requests may have completed
natively or stopped before assistance; inspect its original trial log.
Do not infer the root cause solely from profile or initial failure label.

## 3. Targeted live simulation regression

One previously unsuccessful held-out perception scene (seed 2300108) can
be replayed as a development regression; it is no longer an independent
holdout. If the above diagnostic identifies a training case with an actual
perception failure, repeat that seed as a separate new dataset as well.

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v20.py `
        --iam-root $iam `
        --dataset dataset_v20_perception1 `
        --scenario perception `
        --seed 2300108 `
        --assist-after 0 `
        --assist-rounds 2 `
        --arbitration-mode intent-only `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v20.py dataset_v20_perception1

Use a fresh dataset name. The report distinguishes diagnostic-only and
LLM-derived selections, evidence, verified successes and failure stages.
A safe stop is a valid result. This case was reported as path refusal, not
necessarily perception failure; robust measurement is not forced.

## 4. Paired multi-family replication (18 missions)

First use the V1.9 seeds for a direct development comparison. The paired
arms start from identical empty libraries; only the continual training arm
can add verified discoveries. Both freeze throughout testing, with isolated
per-trial memory. Scheduling and scope rules follow V1.9.

    .\.venv\Scripts\python.exe -u continual_v20.py `
        --iam-root $iam `
        --experiment experiment_v20_multi1 `
        --families yaw dock perception `
        --seed-base 2300100 `
        --train-per-family 2 `
        --test-per-family 1 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_continual_v20.py experiment_v20_multi1

Run a subsequent experiment with a fresh name and --seed-base 2300300 for
new candidate seeds, checking other earlier experiments before asserting
independence. The runner checks available frozen model fold lists and
initial-library seeds; absent fold lists are reported. For a stronger
evaluation increase train and test counts per family after the pilot and
pre-specify all seeds.

Outputs:
- summary_continual_v20.json: paired results and per-family verified outcomes,
  LLM calls, diagnostic-only successes, and diagnostic stage counts.
- skill_catalog_v20.json: unique action paths and semantic profiles, origins
  and source seed, new skill IDs verified in held-out tests.
- trial datasets: release, assistance, native action/plan/coordinator/
  outcome logs, immutable input library snapshots, verification summaries.

Targets (not guaranteed): complete_and_verified=true (audit completeness,
not mission success); diverse unique paths rather than record count;
recover more of the previously unsuccessful cases, no collisions, selective
reuse of acquired skills, and fewer LLM calls without worse success.
Three test scenes per arm are insufficient for strong statistical conclusions.
The V2.0 local diagnostic augmentation is a new algorithm component; do
not attribute its independent discoveries to the LLM. The paired V2.0
experiment tests library learning, while matched seeds vs V1.9 compare the
whole algorithm (not an isolated causal ablation of any one component).

Optional manual promotion for a verified development dataset only:
    .\.venv\Scripts\python.exe carp_v20_library.py dataset_v20_perception1 --library composites_v20_development.json

Do not promote held-out tests for a research evaluation. The batch
experiment automatically prohibits test-phase promotion.

## Files

- carp_v20_diagnostics.py — evidence cards, bounded local alternatives, advisory score
- carp_v20_provider.py — structured semantic provider with measured evidence
- carp_v20_generation.py — native-assisted execution integration
- carp_v20_library.py — verified provenance-aware promotion and deduplication
- iam_carp_v20.py — versioned simulation runner
- verify_v20.py — reconstruct and verify per-trial audits
- diagnose_recovery_v20.py — read-only failure-stage inspection of V1.9/V2.0
- continual_v20.py / verify_continual_v20.py — paired experiment, independent replay
- test_v20.py / test_results_v20.txt — tests and regression results
