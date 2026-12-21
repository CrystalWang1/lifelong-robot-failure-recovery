# ML-CARP V1.7 — Functional generalization and continual capability acquisition

Additive simulation-only patch requiring working V1.6 plus its earlier dependencies.
Extract into C:\robot_research\ML-CARP. The ZIP does not overwrite earlier
versions, frozen models, verified experience memory, coordinator, native motion
checks, or GitHub Stage 1–7 source.

## Why this changes V1.6

The reported seed 2300001 scene was safely declined by V1.6 (five per-feature
geometry limits exceeded). This is a retrieval failure, not evidence that
the stored yaw-aligned recovery would fail. V1.7 separates functional
eligibility from source similarity:

- Retain same scenario family, simulation backend, target cell and initial
  failure type, safe/ungrasped starting state and viewpoint. Source composite
  must have a recognized terminal grasp mechanism and exactly one grasp.
- Require eight finite geometry features, consistent observation/state flags,
  and identical nongeometry observations except visibility, reachability and
  trajectory flags. Every source action must remain installed under the same
  effective contract, and cannot be a previously excluded failed action.
- Try the source sequence against live symbolic contracts; if infeasible,
  compile all its actions into an executable bounded sequence, without
  changing the grasp, dropping actions, or generating new actuator code.
- Geometry distances no longer hard-reject a functional match. Rank retrieval
  candidates by RMS normalized distance using the same V1.6 scales; cap at
  three distinct paths. Rank the paths using frozen original model score,
  existing yaw geometry advisory, and a small bounded source-distance penalty
  0.05 * RMS/(1+RMS). This new penalty is heuristic and not calibrated.
- Every proposed sequence still passes the original live state/offer freshness
  checks, leased coordinator and native guards/action verification. No physical
  safety certification follows from symbolic feasibility.

The exact, similar and adaptive policies remain available unchanged as controls.
Functional matching is within family, backend, cell and failure category,
not arbitrary cross-task or cross-hardware transfer.

## 1. Test the previously declined scene without any LLM

From your existing activated environment:

    .\.venv\Scripts\python.exe -m unittest test_v17.Tests -v

Expected: 10 tests. Full regression (142 passed in development):

    .\.venv\Scripts\python.exe -m unittest test_v17.Tests test_v16.Tests test_v15.Tests test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

The tests include the previously reported geometry and both reported composite
shapes, mocked functional replay, safe failed grasp followed by LLM discovery,
no-match fallback and verified promotion, unsafe stop, and route tampering.
No live physics, Ollama, or hardware was tested in the development workspace.

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v17.py `
        --iam-root $iam `
        --dataset dataset_v17_functional1 `
        --scenario yaw `
        --seed 2300001 `
        --assist-after 0 `
        --arbitration-mode intent-only `
        --provider library `
        --skill-library composite_skills_v15.json `
        --reuse-policy functional

    .\.venv\Scripts\python.exe verify_v17.py dataset_v17_functional1

This uses the original unmodified two-record library. Target, NOT guaranteed:
mission_success=true, collisions=0, functional_library_success=1,
beyond_v16_geometry_success=1, cross_seed_library_success=1, llm_calls=0.
The earlier seed is now a development regression, not a blind holdout.

## 2. Integrated adaptive mode

    .\.venv\Scripts\python.exe -u iam_carp_v17.py `
        --iam-root $iam `
        --dataset dataset_v17_auto1 `
        --scenario yaw `
        --seed 2300002 `
        --assist-after 0 `
        --assist-rounds 2 `
        --arbitration-mode intent-only `
        --provider auto `
        --skill-library composite_skills_v15.json `
        --reuse-policy functional `
        --fallback-provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v17.py dataset_v17_auto1

Auto mode routes each request to one source: first try eligible learned
paths; if none, call the candidate-free V1.5 capability provider.
If the first assisted grasp fails safely, the existing bounded second-round
replanning rule permits a new LLM request, with the failed action excluded.
This applies even if the first proposal was from the library. A stale,
unsafe, failed supporting action, or invalid scoring/contract outcome still
fails closed; no automatic fallback on these conditions. No third round.
No LLM invocation on successful library-only replay. Unsupported concepts
remain non-executable suggestions; only registered actions can run.

If no eligible learned skill available and Ollama is down or returns invalid
output, stop safely. Explicit library mode never calls an LLM.
An auto run that succeeds by LLM fallback is not library transfer success.

## 3. Explicit continual acquisition after the run

Only an automatic, candidate-free, fully executed and verified LLM-derived
selection in a successful zero-collision mission can be promoted. If auto
used only a library, the promotion tool rejects the run. No writes during
execution. Preserve the original library and maintain a separate evolving copy.

    Copy-Item composite_skills_v15.json composite_skills_v17_expanded.json
    .\.venv\Scripts\python.exe carp_v17_library.py dataset_v17_auto1 `
        --library composite_skills_v17_expanded.json

Do this ONLY if verify_v17 reports an eligible successful LLM-derived path.
V16/V15/V146 audited discoveries are also supported by the promotion tool.
Library records store source seed, scope, features, contracts, and hashes of
original audit evidence as before. No automatic promotion of transfer-only
results or holdout learning during comparative testing.

## 4. Paired controlled experiment

    .\run_v17_generalization.ps1 -IamRoot $iam -SkillLibrary composite_skills_v15.json -Prefix dataset_v17_holdout1

Runs similar and functional library-only modes on five proposed new seeds
2300011–2300015, each with fresh memory and frozen library. The script records
every attempted run, including failures. Optional -Policies exact,similar,adaptive,functional.
Verify seeds do not overlap earlier experiments or frozen model training folds
before calling them held out; the script checks against the source registry
but cannot know all previous experiments. Script execution policy restriction:
run individual commands manually with unique dataset names instead.

Evaluate per assistance-requiring mission, report no-assistance trials and
audit failures separately; compare total mission success and collisions as
well as transfer success. Keep the registry frozen across arms. Separately
evaluate auto mode, LLM fallback calls and latency against library only.

## 5. Audit

NEEDS_ASSISTANCE includes source-level rejection reasons, diagnostic deltas,
geometry threshold exceedances, match provenance, current policy and routing
reason. ASSIST_SELECTED and committed verified memory preserve the actual
provider, not the orchestration mode. The verifier reconstructs lookup and
routing, ranking with logged original score evidence, candidate-free LLM
grounding, outcomes and coordinator/action/memory joins. It does not
recompute model predictions independently or certify hardware.

New metrics:
- functional_library_success: fully verified selected functional composite
  in a successful zero-collision mission.
- beyond_v16_geometry_success: same but geometry would fail the V1.6
  geometric gate; not a comparison of entire V1.6 eligibility pipeline.
- fallback_llm_calls / fallback_llm_success: actual fallback calls / fully
  verified LLM-derived selections in successful zero-collision missions.
- routing_counts: library or fallback decision reason.
- library_selection_evidence: exact source and current plan with geometry.

This version learns composite capabilities over installed primitives,
not new hardware primitives. It intentionally retains scope constraints,
requires explicit promotion, does not calibrate distances against trials,
and is not a Hiwonder hardware release.
