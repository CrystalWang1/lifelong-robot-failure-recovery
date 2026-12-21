# ML-CARP V1.8 — Continual capability learning experiment

Additive simulation-only upgrade requiring V1.7 and all its dependencies.
Extract into C:\robot_research\ML-CARP. No earlier Python source, frozen
models, native safety checks, coordinator, or Stage 1–7 GitHub repository
are modified. V1.8 orchestrates the existing V1.7 execution engine, rather
than adding a new motion controller.

## What is new

V1.7 demonstrated functional transfer of a learned yaw-aligned recovery
from seed 2300000 to 2300001. V1.8 tests the *whole* learning cycle.

Two arms receive the same initial verified composite library and the same
ordered train/test seeds. Default cold start is an empty library; optional
--seed-library copies an existing registry into both arms.

- Frozen: V1.7 functional auto mode, no promotion at any point.
- Continual: identical V1.7 functional auto mode, but during training,
  after a complete audited successful zero-collision mission with a fully
  verified LLM-derived recovery, automatically call the existing offline
  evidence-gated promotion tool. Future missions use the updated library.
- During the test phase BOTH arms are frozen. No test outcome can change
  the composite library. Every mission uses a new isolated experience
  memory, so cross-mission changes are limited to composite acquisition.
- Failed, declined, unsafe or incomplete runs are never promoted.
  Native-only or library-only successes are not new LLM discoveries.
- Fixed seed schedules are written before running. Arm order alternates
  between seeds. Run errors are recorded, never omitted from attempted counts.
- V1.7 continues to decide live prerequisites, ranking, lease, execution
  and verification. No motion APIs or native guards are changed.

This is *not* neural weight retraining or arbitrary new hardware primitive
generation. The system accumulates verified composites of existing registered
skills. No automatic promotion happens while the robot is executing.

## 1. Regression tests

    .\.venv\Scripts\python.exe -m unittest test_v18.Tests -v

Expected: 8 tests. Full regression (150 passed):

    .\.venv\Scripts\python.exe -m unittest test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Tests demonstrate mocked end-to-end discovery, promotion, new-seed transfer
with no LLM call, frozen comparison, no holdout writes, tamper detection,
failed engine accounting, and separate native-only successes.
Development tests are mocks, not live PyBullet or Ollama or Hiwonder tests.

## 2. First small experiment: reproduce the complete learning cycle

Use the same two known development seeds from the V1.5–V1.7 experiments.
Start both arms empty to make LLM discovery necessary on the first
assistance-requiring run. There is no need to manually edit or delete the
original composite_skills_v15.json.

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u continual_v18.py `
        --iam-root $iam `
        --experiment experiment_v18_demo1 `
        --train-seeds 2300000 `
        --test-seeds 2300001 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

This launches four V1.7 missions, two arms on each seed. Ollama must be
running for fallback. It may take several minutes, especially with a 7B
model. Each run writes a full console log in the experiment directory.

    .\.venv\Scripts\python.exe verify_v18.py experiment_v18_demo1

Expected target (not guaranteed):
- Train continual arm discovers and promotes at least one verified composite.
- Test continual arm retrieves from the training seed and succeeds with zero
  LLM calls and collisions.
- Frozen arm has no acquired composite, thus needs LLM reasoning if it
  encounters a recovery problem.
- Test-phase paired comparison has positive llm_calls_saved and no mission
  success degradation.

These seeds have already been used for development. This is a functional
end-to-end demonstration, not an independent blind evaluation. If the LLM
declines or its recovery does not succeed, the library may stay empty.
No success is guaranteed and no successful path is forced into the library.

## 3. New-seed paired evaluation

Use a new directory and distinct prespecified train/test seeds. The following
are proposed, not known to have been unused in every earlier experiment.

    .\.venv\Scripts\python.exe -u continual_v18.py `
        --iam-root $iam `
        --experiment experiment_v18_eval1 `
        --train-seeds 2300020 2300021 2300022 2300023 `
        --test-seeds 2300024 2300025 2300026 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

Four training seeds and three test seeds = 14 missions. A larger predeclared
sample is preferable for a research evaluation. Check previous experiment
records as well as model-fold seed checks; the runner rejects seeds present in
available v06b/v07b model fold files and in the initial composite library.
If those fold files are missing, the runner explicitly records missing checks
and does not establish that the seeds are unseen by model training.
Do not choose only recovery-producing seeds after looking at results.

For optional warm start append:

    --seed-library composite_skills_v15.json

The original library file is read only. If warm started, the library may
already cover many test requests, leaving little room for new acquisition;
cold start isolates the acquisition effect. Use distinct seeds in both phases
and not already recorded in the warm library. Up to 100 total seeds are allowed;
the original composite registry still has a hard 100-record cap.

## 4. Outputs

In the selected experiment folder:
- plan.json: prespecified train/test schedule and seed checks.
- frozen_library.json: unchanged initial registry.
- continual_library.json: evolving registry, frozen after training.
- train_* and test_* datasets, each with separate memory and V1.7 trace.
- *.log: each run console output.
- runs.jsonl: chronological record with input/output registry digests,
  record counts, actual verified metrics, promotion IDs and failures.
- results.csv: per-run table suitable for Excel.
- summary_v18.json: comparison by phase/arm, paired LLM call savings,
  mission success differences, and mean simulated cycle-time difference.

The verifier reconstructs each V1.7 audit, checks native engine arguments,
isolated memory, actual scene seed and offsets for each PyBullet pair, verifies
all promotions on a temporary independent registry, and compares the final
registry. It never writes to the original or evolving library. It may
regenerate per-run V1.7 summary files. It verifies consistency of evidence,
not independent physical safety or true model inference.

Interrupted experiments may have partial ledgers; the verifier reports
incomplete, not success. Use a new experiment folder on rerun (no silent
overwrite or resume). A failed/incomplete run or promotion error sets
complete_and_verified=false, with a nonzero exit code. Engine failures do
not disappear from the attempted trial counts. A safely stopped, fully audited
mission is a valid negative outcome. Do not conflate audit completion with
mission success.

## 5. Scientific interpretation

Primary analysis: the independent test phase, comparing same-seed pairs.
Report mission success, collisions, paired LLM calls and assisted-only success.
An LLM call reduction is beneficial only if recovery/mission success is not
degraded. If baseline has zero calls, percentage savings are null, not 100%.
No-assistance missions are separately counted and cannot demonstrate learned
recovery; both-assisted pairs are separately reported. LLM latency is
call-weighted; simulated cycle time is reported separately from wall clock.
Local LLM outputs may vary across calls, so pairwise seeds control scenes
but not every source of nondeterminism. No statistical significance is implied
by a small demo. Repeat with a predeclared larger sample before making broader
claims. Physical validation and friction/vision grasp remain future work.
