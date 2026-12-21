# ML-CARP V0.6C: closed-loop empirical grasp ranking, paired benchmark

Requirements: working IAM PyBullet project, all V0.6A2 and preceding patches, installed V0.6B frozen models. Extract this patch directly into C:\robot_research\ML-CARP. No existing script or model is overwritten.

## Run tests first (PowerShell)
```powershell
cd C:\robot_research\ML-CARP
.\.venv\Scripts\python.exe test_v06c.py
```

The tests use the actual frozen model and CARP State/Skill/Planner interfaces with a mock robot. They do not validate physical motion.

## First pilot: one combined scene, three paired policies

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe -u run_v06c_compare.py `
    --iam-root $iam `
    --dataset dataset_v06c_pilot `
    --families combined `
    --per-family 1 `
    --seed 1000000
.\.venv\Scripts\python.exe summarize_v06c.py dataset_v06c_pilot
```

Wait for all three processes. If a mission has no eligible pick failure or ML abstains, it may produce zero ML decisions; this is not a program error. Inspect the ML stdout and ml_decisions.jsonl when present. If a process fails to execute, inspect that policy's console.txt. Do not confuse process exit code with mission success.

## Broader pilot: 14 unique scenes / 42 missions

```powershell
.\.venv\Scripts\python.exe -u run_v06c_compare.py `
    --iam-root $iam `
    --dataset dataset_v06c_pilot42 `
    --per-family 2 `
    --seed 1100000
.\.venv\Scripts\python.exe summarize_v06c.py dataset_v06c_pilot42
```

Initial combined smoke and broader pilot use different seeds. Full benchmark covers seven families: object, dock, perception, partial destination, constrained destination, blocked destination, combined. Then consider 10+ independent scenes per family; decide sample size and hypothesis before conducting the definitive comparison. With 14 pilot scenes, success-rate differences are descriptive only.

Repeated identical commands skip recorded statuses. A timed out/nonzero process is retained as an invalid process and excluded from matched analysis; to retry deliberately move that policy folder aside first, documenting the retry. A folder with partial logs but no status must be moved aside before resuming. Change dataset folder for changed configuration.

## What actually changes

- rule: existing symbolic search, uniform success score 1.0; cost-only ranking. Not a fixed open-loop recovery baseline. Same feasible skills, safety checks, verification and retry limits.
- heuristic: unchanged V0.6A2 default local planner (legacy synthetic XGB prior + original bounded in-process memory), no exploration.
- ml: same legacy planner and memory for symbolic search, then **empirical V0.6B XGBoost reranks the terminal grasp variant** once object reacquisition and IK have actually been verified. Uses current pre-action geometry, not imagined future robot state.

All three retain V0.5D mission strategy search, including authorized simulated blocker restoration when needed. All use the original waypoint guard, collision filter, safety stop, and placement verification. The ML arm does not change trajectories, enable actions, disable collision checks, or introduce a mission-level policy. Existing in-process memory is not yet new empirical/persistent memory; new decision logs are evidence for future work.

At the grasp-ready checkpoint:
1. Obtain the current simulator-derived pre-action feature vector via v0.6A2 instrumentation.
2. Enumerate only currently available (failure-limited), symbolically feasible terminal variants.
3. Require all candidate observations within their per-action training min/max plus 5% range padding; any missing/out-of-range or invalid estimate => preserve current plan. This is a marginal support guard, not a reliable joint OOD detector or hardware safety check.
4. Score -log(max(.001,p_success)) + .08 * skill_cost. If model's best variant beats existing plan by > .02, replan the final step within the existing plan budget. Otherwise KEEP. The .02 threshold is an engineering choice, not tuned from outcomes.
5. The same adapter executes (real path checks), verifies and stops or replans. The ranker never issues motor commands.

Why terminal ranking first? Current training observations are actual states before actions, and the terminal-variant alternatives are the only learned choices with identical symbolic effects. No validated transition model exists to predict future geometry. It would be invalid to evaluate imaginary future sensor features as observations. REPLAN_ARM has no failed samples; REDOCK_BASE has no samples; these keep the legacy policy. Mission-level ML failed to beat heuristic paired selection in V0.6B, so the mission policy is held fixed.

## Results and evidence

summary_v06c.json, comparison_v06c.csv, process statuses, scene records, console logs, actions, episodes, ml_decisions.jsonl. Primary comparisons use complete matched scenes with exactly one valid process per policy, identical initial offsets, and consistent non-null initial task strategy. All valid processes reported separately; incomplete/failed processes and mismatches explicitly listed. Mission success requires raw success, zero reported collisions, and completion of all planned transfers. Report recovery success, actions, replans, safety-stop and unsafe-after counts, cycle time conditional on success, paired successes and cycle delta on scenes where both methods succeed. No episode is treated as independent of its mission. Compare ML decision coverage and actual changed action count: if little change, no meaningful comparison of ML routing beyond existing policy.

The study still uses fixed-mode assisted grasp, oracle-style detection, and simulator-truth geometry. It is not proof of physical hardware reliability or cross-platform generalization. No persistent adaptive memory yet. Only the seven mock/model tests and entrypoint import were run here; an attempted stub end-to-end run was blocked by missing robot URDF files in the supplied source-only archive. Your existing Windows IAM project has the assets and PyBullet installation needed for the real benchmark.

## Package files
- iam_carp_v06c.py: integration entrypoint
- carp_v06c_policy.py: empirical measured-state scorer and recovery loop
- grasp_support_v06c.json: empirical grasp feature-range support derived from V0.6B dataset; checks model SHA and training CSV SHA
- run_v06c_compare.py: held-out paired benchmark (rejects overlapping training seeds, records configuration)
- summarize_v06c.py: audit and comparison
- test_v06c.py: seven standalone tests

### Pre-benchmark diagnostic
I also scored the 333 historical grasp-ready observations with the final fitted model and the complete variant set: 294 were within marginal support and all retained RETRY_GRASP, while 39 abstained. With only HIGH and HIGHER available on the same historical snapshots, the model retained HIGH in the 294 supported observations. This is an in-training-state diagnostic, not a held-out test or counterfactual validation. It suggests the initial empirical scorer may behave identically to the legacy cost ranking; the comparison intentionally logs that rather than forcing different actions. If the pilot shows zero changed decisions, collect targeted paired grasp variants and genuine difficult cases before scaling the benchmark or claiming ML improvements.
