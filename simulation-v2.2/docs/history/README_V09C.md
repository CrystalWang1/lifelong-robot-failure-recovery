# ML-CARP V0.9C — integrated simulation evaluation release

## Scope
This is a new release wrapper and evidence audit, not a new recovery algorithm.
Keep all earlier installed patches, model files, and the IAM simulation project.
Uses the already tested V0.9B dynamic search, V0.8B checkpoint comparator and
V0.7C legacy comparator. All four use the existing mission and guarded motion.
Simulation only; oracle/perturbed perception, simulator-pose grasp attachment
and yaw estimation are not physical robot validation.

## Install / smoke test (Windows PowerShell)
Extract this ZIP directly into C:\robot_research\ML-CARP.
No earlier files need to be removed or replaced. Run:
```powershell
cd C:\robot_research\ML-CARP
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v09c.py
.\.venv\Scripts\python.exe -u run_v09c.py `
    --iam-root $iam `
    --dataset dataset_v09c_pilot12 `
    --phase pilot `
    --per-family 1 `
    --seed 2300000
.\.venv\Scripts\python.exe summarize_v09c.py dataset_v09c_pilot12
```
The pilot is a regression check using previously exercised seed ranges, not a
new independent test. Expect 12 completed processes, 3 matched scenes and
no audit errors. Success in all 12 is not a requirement. Inspect any reported
collision, unsafe outcome, memory mismatch or mission failure.

## Evaluation, after pilot passes
```powershell
.\.venv\Scripts\python.exe -u run_v09c.py `
    --iam-root $iam `
    --dataset dataset_v10_test120 `
    --phase evaluation `
    --per-family 10 `
    --seed 2500000
.\.venv\Scripts\python.exe summarize_v09c.py dataset_v10_test120
```
3 families x 10 matched scenes x 4 configurations = 120 mission processes.
Choose the evaluation seed/count before looking at the results. Do not tune
against this evaluation block. The runner checks exact V06B/V07B training seeds,
captures code/model hashes and package versions, uses a new process per mission,
and rotates arm order inside scenes. Only empty/new datasets are permitted.
Do not resume an interrupted adaptive stream: preserve the failed dataset, fix
the issue, then rerun in a fresh folder. The default evaluation block has not
been run here. Check it is also unused in any local experiments.

## What is compared
- legacy: V07C legacy policy (existing recovery skills, not no recovery).
- checkpoint_aem: V08B checkpoint strategy selection with persistent experience.
- dynamic_spc: V09B dynamic registry search, stable trained predictive core and
  learning from verified outcomes within a mission only.
- dynamic_aem: same dynamic planner plus cross-mission action experience memory.

All use fixed transfer3, valid scenes, identical family-specific perturbation
bounds, guarded waypoint control, collision filtering, and no test injection
or exploratory actions. The comparator and dynamic planner have different
choice sets and scoring: their difference is a system comparison, not an
isolated causal test of search. The last two arms isolate enabling persistent
experience, since both retain within-mission experience. Family streams start
with empty memory, train no model weights, and process the seeds chronologically.
Adaptive streams are sequential, not independent identical trials.

The planner searches up to depth 5; ranks at most 5 returned complete plans,
executes only their first action, reobserves, and decides KEEP or REPLAN.
An episode allows at most 10 actions and 6 new plans. Empirical V07B prediction
is used only at supported measured roots; projected states use the original
synthetic-model prior. The ranking loss is a surrogate, not a calibrated
probability of complete recovery. No action can bypass the existing adapter's
feasibility and execution checks.

## Evidence outputs
- benchmark_config.json: experiment schedule, hashes, environment.
- missions_v09c.csv: mission outcomes, safety counts, timing, memory receipt.
- plans_v09c.csv: actual dynamic plan decisions and measured-root score provenance.
- summary_v09c.json: totals, family-level metrics, plan lengths, actual actions,
  paired wins/losses and timing comparisons on shared successful missions.
- demo_trace_v09c.json (if available): first verified dynamic AEM recovery with
  a REPLAN event, including predicted/observed flags. All candidates remain
  available in the relevant planner_v09b.jsonl.

The audit rejects missing processes/mismatched scene offsets, incorrect rank
costs, projected empirical or memory scores, action identity/verification
mismatches, invalid KEEP suffixes, episode budget violations, and malformed
memory receipts. Zero recorded collision is a simulation outcome, not a safety
certificate. Success means complete transfers with no logged collision.
The measured recovery episode outcome is separate from mission success.
Results are descriptive; a pilot cannot establish ML or memory superiority.

## Local validation
12 release unit tests passed using actual symbolic search/control and mock
robot actions, including a constructed complete four-arm dataset. No full
PyBullet run was possible in the packaging environment (robot assets missing).
The user's prior V09B PyBullet pilot is the basis for retaining that engine.
The pilot above is still required before starting the final evaluation.
