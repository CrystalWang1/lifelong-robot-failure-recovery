# ML-CARP V0.7C — independent closed-loop strategy benchmark

## Purpose
V07B offline validation indicated that the paired advantage model might trade a slightly lower recovery rate for lower recovery cost. V07C tests actual execution on unseen scenes, rather than replaying training outcomes. No new training or model updates occur. All five V07B models load as frozen predictors.

Four default policies, on identical scenes:
- legacy: choose the existing recovery sequence.
- expanded: select the assigned expanded skill whenever symbolically feasible (same intervention as V07A).
- geometry: fixed, preregistered V07B thresholds (yaw >=15 degrees, dock displacement >=45 mm or yaw >=10 degrees, always burst for perception).
- paired_ml: use predicted alternative-minus-legacy remaining seconds minus 30 times predicted success difference; choose the alternative when this quantity <=0. If inference abstains/errors, select the expanded rule when feasible. Log all decisions.
Optional sequence_ml: choose lower predicted elapsed seconds plus 30 times failure probability from independent classifiers/regressor; same fallback.

The 30-second failure penalty is illustrative, not an economic cost or risk certification. Keep fixed during testing. Both ML strategies are scored in shadow for every arm. The immediate action verifier is also scored in shadow, not used to admit or reject motion. The expanded policy is the primary strong comparison, not only the legacy baseline. The paired model is exploratory and is now being tested outside the training dataset.

## Runtime design
The existing V07A execution skills and guards are reused. At the observed first checkpoint, the controller compares the corresponding strategy pair, commits once per target-cell recovery episode and continues closed-loop beam planning. For yaw, the prefix remains legacy until actual grasp readiness, and all policies replan the suffix at that checkpoint (a common checkpoint refresh counts against the existing plan budget). For perception and docking, the checkpoint is at recovery entry. This does not constitute a controller that has learned arbitrary cross-family skill combinations: the experiment family determines the eligible choice set. After an expanded intervention, the existing fallback library is restored. Each action still has its original independent controller validation and verification; safe stop, 10-action and 6-plan limits remain. The goal terminates recovery when verified, then the existing mission resumes. No policy may bypass the guard. The models use simulator-derived pose geometry and are restricted to simulation; cell 1 recovery is legacy-only. The bounded within-process recovery memory remains, but no persistent experience learning is added in this version.

## Installation
Extract all files directly into C:\robot_research\ML-CARP. Keep earlier versions (including V07A scripts, V06B and V07B model folders) installed, do not replace existing files. Use your existing virtual environment.

```powershell
cd C:\robot_research\ML-CARP
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v07c.py --iam-root $iam
```

Expected: 14 tests pass. Also tested existing V07A skill tests (11 passed). Verified seed-overlap rejection. Full simulator launch was attempted with stub backend but the provided source archive lacks the robot URDF; both runs excluded correctly. Thus no new motion or mission outcomes are claimed by this package.

## First independent pilot (12 missions)
```powershell
.\.venv\Scripts\python.exe -u run_v07c_compare.py `
    --iam-root $iam `
    --dataset dataset_v07c_pilot12 `
    --per-family 1 `
    --seed 1800000
.\.venv\Scripts\python.exe summarize_v07c.py dataset_v07c_pilot12
```

The runner uses PyBullet DIRECT, natural failures, the original V07A requested perturbation settings, valid scene sampling, unchanged task planning, isolated processes and rotating policy order. It rejects seeds overlapping either frozen model's training scene groups. It saves model/source hashes and experiment configuration to prevent mismatched resume. The dataset is resumable; if a process fails, inspect console.txt and move the failed arm folder outside the experiment directory before retrying the unchanged command. Do not delete earlier training datasets. An exit code of 0 means process completion only.

Look for valid processes 12/12, 3 matched scenes, no collisions, no inference errors, and actual decisions with scores/abstentions and selected actions. A pilot may contain no eligible recovery in a family; do not interpret that as model success or failure. The expected counts do not guarantee actual outcomes.

## Larger independent test (after reviewing pilot)
Use a new fixed seed range and dataset. 20 scenes per family × 3 families × 4 policies = 240 missions.
```powershell
.\.venv\Scripts\python.exe -u run_v07c_compare.py `
    --iam-root $iam `
    --dataset dataset_v07c_test240 `
    --per-family 20 `
    --seed 1900000
.\.venv\Scripts\python.exe summarize_v07c.py dataset_v07c_test240
```
Do not change policy thresholds or tune models on this set and then describe it as independent. A fifth optional arm can be included using --policies legacy expanded geometry paired_ml sequence_ml in a new dataset.

## Outputs and interpretation
- summary_v07c.json: successful missions, collisions, recovery episodes, safety stops, inference errors, scores, chosen branches, observed execution and paired wins against expanded baseline; successful cycle time and all-mission cycle time.
- missions_v07c.csv; decisions_v07c.csv; local_scores_v07c.csv (includes actual verification and score support status); checkpoint_matches_v07c.csv.
- Raw logs include original actions, intervention verification, explicit episode outcome IDs, trials, model decisions, model errors/abstentions, and console output.
- For all-arm matched checkpoints, report actual suffix recovery outcomes, summed remaining action simulation seconds, and observed loss (seconds + 30 for failed recovery). This is actual execution, not predicted time or full mission duration. Mission results use all valid matched scenes, including no eligible recovery. Invalid processes/scene mismatches are reported; collisions across all valid processes are also reported.
- A planned selection that is not the actual next action is explicitly counted, including exhausted budget. Compare model coverage and actual deviations from expanded, not merely number of successful missions.
- The fixed expanded and geometry policies may beat the ML policy. Do not assume that ML improves autonomy before this benchmark. Next, collect additional examples of overlapping skill choices, improve sensing, and test verified episodic memory on independent trials. Isaac Sim and physical robots require their own adapters and validation; no physical deployment.
