# ML-CARP V1.9 — Multi-capability continual learning

Additive simulation-only experiment layer. Requires working V1.8 and its
earlier dependencies (V1.7 runtime, capability provider, verifier and prior
registered skills). Extract into C:\robot_research\ML-CARP. None of the prior
source files, frozen ML models, native execution/safety logic, coordinator,
or GitHub Stage 1–7 repository are modified.

## Research objective

V1.8 demonstrated acquisition of one verified composite and successful
cross-seed functional transfer for six following yaw-profile missions.
V1.9 tests whether a single library can accumulate and selectively reuse
multiple distinct composites across existing simulation scenario families:
yaw, docking, and perception.

The same V1.7 engine uses live registered actions, capability-level LLM
reasoning, bounded symbolic prerequisite completion, scoring, native execution
and verification. V1.9 changes the experiment protocol, not the engine.
The library remains scoped by scenario family, backend, cell, initial failure
and compatible live contracts. Thus cross-family acquisition and selection
are tested, NOT retrieval of a yaw-trained macro in a different family.
No new actuator primitives or explicit combined-failure injection are added.

Examples of already-grounded capability concepts the LLM can choose:
orientation alignment (measured object yaw), base adjustment (redock),
fresh target measurement, robust repeated measurement, and approach clearance.
The LLM chooses available semantic concepts; the local compiler determines
the exact action names and ordering. No forced discovery or preselected
answer is used in live experiments.

## 1. Design

- One frozen control library and one evolving library; both start empty by
  default or as identical copies of an optional existing composite library.
- Families are interleaved in blocks, rotating family order; all seeds and
  arm order are determined in advance. The paired arms use the same scene
  and original native controller options, with fresh per-trial memory.
- Each training mission in the evolving arm may append a verified
  LLM-derived composite only after a successful collision-free mission, using
  the V1.7 offline promotion gate. Failed, incomplete and unsafe runs never
  promote, and library-only success does not create new LLM discoveries.
- Both arms are frozen throughout the test phase. No test learning/leakage.
- A shared evolving library contains records for all scenario families;
  live family scope constraints remain unchanged.
- Distinct actions and semantic profiles are counted separately from registry
  records, so the same composite promoted in two contexts is not mislabeled
  as two different global capabilities.

## 2. Tests

    .\.venv\Scripts\python.exe -m unittest test_v19.Tests -v

Expected: 7 new tests. Full regression (157 passed in development):

    .\.venv\Scripts\python.exe -m unittest test_v19.Tests test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Mocks exercise three different semantic composite paths, shared-library
retention, family-scoped retrieval, frozen holdout, tamper detection,
scenario scheduling, and invalid-run reporting. The mock LLM is explicitly
scripted and all mocked initial failure labels are grasp; this is software
validation, not evidence of live multi-family physical failure recovery.
No live PyBullet or Ollama or Hiwonder test was run here.

## 3. First multi-family experiment (18 missions)

Run from the installed ML-CARP folder with Ollama already available:

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u continual_v19.py `
        --iam-root $iam `
        --experiment experiment_v19_multi1 `
        --families yaw dock perception `
        --seed-base 2300100 `
        --train-per-family 2 `
        --test-per-family 1 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

The schedule is 6 training scenes and 3 test scenes, each tried in both arms.
Seed range: 2300100–2300108. Train family order rotates from yaw/dock/perception
to dock/perception/yaw. Test has one scene per family. All chosen seeds are
proposed, not verified to be absent from every previous experiment. The
runner rejects seeds present in the initial registry or the available
v06b/v07b model fold lists, and records missing model-fold files. Check
earlier experiments separately before labeling this an independent holdout.

The original V1.8 and V1.5 libraries are not modified. Default cold start is
important for measuring acquisition. Real simulations may take several
minutes, depending on how often LLM calls are necessary.

    .\.venv\Scripts\python.exe verify_v19.py experiment_v19_multi1

Target results (not guaranteed):
- complete_and_verified=true, 18 attempted and audited trials (this describes
  audit completeness, not mission success).
- Newly acquired skill records in all three scenario families where recovery
  is needed and LLM discovery succeeds.
- Multiple distinct global action sequences and semantic profiles.
- Successful test reuse of newly acquired skill IDs in each represented family,
  with fewer LLM calls and no reduction in mission success.
- No collisions. A fully audited safe stop is a valid negative outcome.

Some scenes may complete natively, and some dock/perception profiles may
still produce an initial grasp failure. Those are not discarded. If all
families acquire the same path or semantic signature, report that honestly;
it is multi-context acquisition, not diverse skill synthesis.

## 4. Larger paired evaluation after the pilot

    .\.venv\Scripts\python.exe -u continual_v19.py `
        --iam-root $iam `
        --experiment experiment_v19_eval1 `
        --families yaw dock perception `
        --seed-base 2300200 `
        --train-per-family 4 `
        --test-per-family 3 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

42 missions (12 training scenes and 9 test scenes, each paired). Choose the
seed schedule before running; never drop a failed or native-only trial.
Additional repetitions are needed for robust statistical inference.
Optionally warm-start both arms from a previous verified registry by adding:

    --seed-library experiment_v18_eval1\continual_library.json

Warm start is a separate experiment; newly acquired skills and test reuse
of those skills are reported separately from initial records. The source
file is never written. Use a new output folder each time.

## 5. Outputs and interpretation

- plan.json: full family/seed/phase schedule and initial registry identity.
- frozen_library.json, continual_library.json: original snapshot and evolved
  registry. After training both remain immutable through all test trials.
- runs.jsonl / results.csv: per-run results, family, promotion IDs, registry
  size, observed failure counts, verified selected skill IDs, LLM calls,
  simulation cycle time, elapsed wall time and audit status.
- summary_v19.json: aggregate paired comparison as before, plus per-family
  train/test results and actual observed initial failure labels.
- skill_catalog_v19.json: provenance-derived semantic catalog with:
  * learned record count and families with new records
  * distinct new action paths and semantic signatures globally (relative
    to the initial registry, not simply count of stored records)
  * terminal grasp mechanism and support tags derived from installed
    actions; ARM_PATH_CHECK denotes the existing REPLAN_ARM support
  * source seed, initial failure and action sequence for each new record
  * newly acquired skill IDs independently verified in test missions
  * families with verified reuse of newly acquired records during testing

Semantic tags summarize observed composite actions; they do not prove
causal necessity of individual supports or new physical capabilities.
Compare pairs and report assistance-requiring missions separately from
native-only outcomes. A percentage reduction is null if baseline has
zero calls. Verify fresh memory, input snapshots, native engine arguments,
actual scene offsets, promotion history and final registry through a temporary
replay audit. Incomplete/invalid runs or promotion errors make the experiment
incomplete; all attempted runs remain visible. Re-running the verifier writes
summary and catalog files, not skill libraries. It does not independently
recompute model inference or certify physical safety.

This is proof of concept for within-family generalization and accumulation
across scenario families. True arbitrary cross-family transfer, independently
controlled combined failures, novel actuator primitives, and physical
Hiwonder validation remain separate future milestones.
