# ML-CARP V1.4.4 — Geometry-aware, candidate-free LLM planning

An additive simulation-only patch requiring a working V1.4.3 installation.
Extract all files into your existing ML-CARP directory. No earlier files
are replaced. The V1.4.3 closed-loop replanning policy, registered skills,
independent validation, original motion guards, coordinator, frozen
models, experience memory and hard action/plan budgets are unchanged.

## Why

In the user's V1.4.3 yaw test (seed 2300000), both structured calls parsed.
After the first safe failed grasp the controller correctly requested
another plan. It selected REACQUIRE_BURST -> REPLAN_ARM -> RETRY_GRASP_HIGH
but the same guarded joint ramp rejected the grasp. Seven actual outcomes
were retained (five successes, two safe failures), zero collisions
occurred, and the mission stopped. The grasp yaw error was -23.945 degrees
before redocking and -16.452 degrees afterward, while the base docking
yaw error went from about 7.5 degrees to approximately zero.

This supports the hypothesis that grasp orientation mismatch matters: a
higher nominal-orientation approach does not change grasp orientation.
It does not prove the root cause of the refused path.

## What changed

- Explicit degree and millimeter conversion from existing simulator
  observations. Missing geometry is null, not a fabricated measurement.
- Actual safe failures and episode exclusions are prominent in the prompt.
- When a fresh second request is created, the existing adapter's latest
  failure code is added if recognized; it is verified against the actual
  prior action trace. This is the adapter's last reported code, not a
  definitive mechanical diagnosis.
- Mechanism descriptions distinguish redocking, perception consensus,
  IK checks, approach height, and simulator-object-yaw alignment.
- Clarify that root estimates are for the first action, not probabilities
  that the whole candidate succeeds. No deterministic yaw rule is imposed.
- --candidate-context hidden removes full planner sequences from the
  model prompt. The independent planner still generates the same ranked
  reference list and the validator still checks every action. The reference
  list is kept in the full request and audit, never sent to the model
  in hidden mode. It is NOT a restriction on what the LLM can propose.
- --candidate-context shown is the default comparison mode, preserving
  candidates as advisory context. Hidden mode requires automatic provider.
- The verifier checks diagnostic code provenance, candidate-context mode,
  reproducible prompt digest and all earlier V1.4.3 safety/audit evidence.

The mode does not let the LLM execute generated code or define arbitrary
new primitive robot skills. It tests independent composition of installed
skills. Actual physical pose estimation would need separate validation;
the current yaw skill uses privileged simulator pose.

## 1. Test

    .\.venv\Scripts\python.exe -m unittest test_v144.Tests -v

Expected: 7 new tests pass.

Full mock regression:

    .\.venv\Scripts\python.exe -m unittest test_v144.Tests test_v143.Tests test_v142 test_v141 test_v14 test_v13

Expected: 78 tests pass. No actual model, physical robot or PyBullet test
has been run in the development workspace.

## 2. Read-only probe on the actual failed V1.4.3 second request

PowerShell (choose the second-round request from the existing directory):

    $req2 = (Get-ChildItem .\dataset_v143_auto1\request_*.json |
        Where-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).assist_round -eq 2 } |
        Select-Object -First 1).FullName

    .\.venv\Scripts\python.exe probe_v144.py $req2 `
        --llm-model qwen2.5:7b `
        --llm-timeout 120 `
        --candidate-context hidden `
        --show-response

The old request does not include the new adapter failure code; it remains
null in this probe. It still has measured geometry and safe failed history.
A useful proposal would finish with a relevant registered grasp skill
after satisfying its prerequisites; no specific output is guaranteed.
A valid symbolic proposal does not execute motion or retain experience.
The probe outputs outside_planner_reference_candidates for comparison.

## 3. Full simulation, candidate-free

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v144.py `
        --iam-root $iam `
        --dataset dataset_v144_hidden1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 0 `
        --assist-rounds 2 `
        --candidate-context hidden `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v144.py dataset_v144_hidden1

Use the correct IAM path and an empty new dataset directory. A separate
shown-mode run can use --candidate-context shown, --dataset
dataset_v144_shown1. Use matched seeds and fresh memory in both runs.
The timeout is per LLM call. Hidden mode shortens the user prompt
relative to shown mode, but latency remains dependent on local model
and hardware.

## 4. Interpret the evidence

- candidate_free_validated_proposals: LLM-generated sequences accepted by
  the symbolic validator without receiving the reference candidate paths.
- candidate_free_proposals_executed: such proposals with at least one
  actually executed action; not necessarily complete successful sequences.
- outside_planner_reference_proposals and
  outside_planner_reference_proposals_executed: exact sequence membership
  compared with the original reference planner's top-ranked list.
- mission_success, verified_assisted_actions, collisions: actual outcomes.
- assisted_replan_requests and successful_replanned_episodes: observed
  adaptive replanning, not merely a change in response syntax.

The historical outside_offered_* fields are preserved for compatibility;
in hidden mode they refer to the unshown reference list, not paths shown
to the model. Candidate-free planning can independently reconstruct a
reference path; completion of that path does not demonstrate novelty.
A sequence outside that top-five reference list is new relative to that
list, not necessarily unknown to the full symbolic search space. New
reusable composite skill registration remains a subsequent development
stage. Compare across several matched scenarios before generalizing.

The V143 controller prints its existing [V143 ASSIST] prefix; the new LLM
transport prints [V144 LLM]. Dataset release and audit files use V144 names
and must be checked by verify_v144.py.
