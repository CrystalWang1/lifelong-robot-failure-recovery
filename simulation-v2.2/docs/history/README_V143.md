# ML-CARP V1.4.3 — Adaptive LLM replanning

Additive, simulation-only patch for a working V1.4.2 installation. Extract
all files into the existing ML-CARP directory. No prior files are replaced.
Keep previous datasets unchanged.

## Motivation

In the user's V1.4.2 yaw run with early assistance (seed 2300000), the
structured local model proposed REDOCK_BASE -> REACQUIRE_OBJECT ->
REPLAN_ARM -> RETRY_GRASP. The first three actions verified; the last
grasp was refused by the existing guarded motion path. Four safe outcomes
were retained (three successes and one failure), zero collisions occurred,
and the mission ended in SAFE_STOP.

V1.4.3 permits at most one replacement LLM plan in the same recovery
episode when an assisted grasp fails, its actual outcome has been retained,
the observed state remains safe and ungrasped, the original coordinator
lease still permits motion, and the original step and plan budgets remain.

The failed grasp variant is excluded from the subsequent request, including
its offered candidates, even if the adapter still offers it. The second
request includes actual execution history and a fresh observation.
The LLM may propose a different registered-grasp variant, with required
perception/IK steps, or decline. No guaranteed solution is asserted.

It does NOT reset a stopped state, relax collision filtering, retry an unsafe
or non-grasp failure, reexecute a failed variant, or grant an extra motion
budget. A stale proposal, unavailable model, second failure, loss of control
permission or invalid response fails closed. The original V09B executor,
V11B handoff, V1.4 sequence validator, frozen model scoring and persistent
100-record experience bound are preserved. LLM requests are synchronous;
latency can increase with a second call. No physical robot use.

## 1. Tests

PowerShell, from the project directory:

    .\.venv\Scripts\python.exe -m unittest test_v143.Tests -v

Expected: 14 new simulation-independent tests pass.

Full regression:

    .\.venv\Scripts\python.exe -m unittest test_v143.Tests test_v142 test_v141 test_v14 test_v13

Expected: 71 tests pass. Test results included. Both robot and API are mocks;
these are not live Ollama, PyBullet or hardware results.

## 2. Reproduce prior failed scenario with the new policy

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v143.py `
        --iam-root $iam `
        --dataset dataset_v143_auto1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --assist-rounds 2 `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v143.py dataset_v143_auto1

Use a new empty dataset directory every run. Replace $iam if your IAM
installation is located elsewhere. Two LLM calls may take longer than the
previous run: the timeout is per call, not a mission-wide 120-second limit.

Important: the model could choose a different first proposal and succeed
directly. That is a legitimate mission success but does not test replanning.
If the first grasp fails safely, the expected trace includes
ASSIST_REPLAN_REQUIRED -> NEEDS_ASSISTANCE (assist_round=2) -> second LLM
response -> independently validated new sequence, or a fail-closed exit.
Only actual execution and verification count as success.

For the same experimental control rule as V1.4.2, change --assist-rounds to 1
and use a separate dataset directory. For controlled comparison, use matched
scenario seeds, fresh memory for each run and multiple replications.

## 3. Evidence

The V1.4.3 verifier checks the two-round linkage, the actual failed grasp
receipt, matching observed replan state, failed-action exclusion, all
executed action records, memory labels, coordinator handoff, and provider
provenance. Relevant new metrics:

- safe_failed_grasp_replan_triggers
- assisted_replan_requests
- successful_replanned_episodes
- failed_assisted_outcomes_committed

For the original research objective (synthesis vs candidate selection),
outside_offered_proposals_executed and outside_offered_episode_success
remain essential. A second-round proposal can still match an offered
candidate; that is evidence for adaptive replanning, not novel-plan
generation. A generated sequence is not yet an independently developed
primitive skill. Composing and registering a separately validated reusable
macro-skill is a future step, not part of V1.4.3.

The V1.4.3 release and assistance files have new names; the previous
verify_v14.py is not used on these datasets. The structured V1.4.2
provider is unchanged, so its console prefix is still [V142 LLM].
