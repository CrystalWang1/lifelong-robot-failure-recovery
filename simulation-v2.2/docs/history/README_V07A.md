# ML-CARP V0.7A — expanded skill pilot (simulation only)

V0.6C returned identical 14/14 mission and 15/15 recovery outcomes for all policies, with 16 ML scoring calls and zero changed actions. V0.7A deliberately increases skill diversity and collects paired evidence before retraining. This is a data-generation experiment, not an empirical ML controller improvement claim.

## New implemented skills
- REACQUIRE_BURST: up to five genuine perception calls separated by simulation steps, require three consistent detections and a robust median (15 mm consensus radius). A failed burst returns to the legacy single-frame recovery policy.
- REDOCK_BASE (proactive): the existing physically executed, nominal, footprint-guarded redocking primitive is now eligible as the first recovery step rather than only after failed IK. Then reacquire and replan. It uses the original navigation controller, pose verification, and guarded stow.
- RETRY_GRASP_YAW_ALIGNED: computes the shortest tool-closing-axis alignment to the cell short axis (symmetric modulo 180 degrees). It is explicitly **simulator ground-truth yaw**, not a new perception capability. Reject requested changes larger than 45 degrees, validate corrected endpoint IK and collision, do a guarded vertical retreat before rotation, and execute the existing safeguarded pickup/extraction at 180 mm clearance. Keep corrected orientation while carrying; restore after successful placement/retreat. Original assisted attachment, payload verification and placement tolerance remain intact.

All alternatives are real operations rather than test injections. Each is assigned once per eligible recovery episode for controlled data collection, and fallback uses the existing CARP recovery loop and skill set. Existing beam search, state verification, action/plan limits, footprint and arm guards, payload checks and mission strategy remain unchanged. No persistent model updates or training in this patch. New skills use the legacy synthetic prior solely for search; the V06B empirical scorer is not extended to unfamiliar actions.

## Installation and tests

Extract the ZIP into C:\robot_research\ML-CARP. Previous V06A2 + preceding patches and V06B dependencies must already be present. Nothing overwrites previous scripts or models.

```powershell
cd C:\robot_research\ML-CARP
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v07a.py --iam-root $iam
```

Eleven offline tests passed against the provided source interfaces and mock controller. Entry point imported. Full simulator execution remains unverified here: IAM source-only archive lacks generated robot URDF/mesh assets. The attempted two-process stub test reached IAM initialization but lacked the URDF; these are not mission results.

## Pilot (12 missions — two independent scenes per family)
```powershell
.\.venv\Scripts\python.exe -u run_v07a_paired.py `
    --iam-root $iam `
    --dataset dataset_v07a_pilot12 `
    --per-family 2 `
    --seed 1500000
.\.venv\Scripts\python.exe summarize_v07a.py dataset_v07a_pilot12
```

- yaw: spatial displacement, cell yaw up to ±32°, moderate docking error; legacy vs yaw alignment
- perception: noisy/missing oracle detections and moderate docking/object error; legacy vs burst
- dock: docking ±100 mm / ±20°, object displacement and minor yaw; legacy vs proactive redock

Settings are requested perturbation bounds; the existing sampled valid-scene policy and footprint guards can reject unsafe scenes or reduce dock perturbations. The experiment deliberately does not inject fake action failures. Not every mission will necessarily encounter a recoverable failure, so look for actual intervention attempts and verified outcomes. One clean PyBullet process per arm/scene, matched seed and settings, alternate order, resumable.
If an entrypoint crashes, read its console.txt; move the failed policy folder aside before retry. Do not change the manifest or mix configurations; use a new folder. If all interventions work in the pilot, use a broader, pre-specified paired dataset with independent seeds and at least 10-20 scenes/family. Do not scale before checking coverage and safety.

## Data and analysis

The summary compares complete paired simulations with identical initial object offsets; invalid process pairs are explicitly listed. It reports all mission and recovery episode outcomes, interventions attempted/verified, collision counts, safety stops and conditional cycle time. An exit code of 0 does not guarantee a robot mission succeeded.

- local_actions_v07a.csv: measured before-action features (including new simulator yaw and yaw error), actual verification label, safety label, elapsed simulated seconds, scene grouping and action type.
- interventions_v07a.csv: explicit new skill logs and rejection reason/consensus/pose change as appropriate.
- mission_comparison_v07a.csv and summary_v07a.json
- paired_checkpoints_v07a.csv: first corresponding observed action per cell in first recovery episode, actual labels only, explicit check for matched state/geometry/joints. Redock and reacquisition have different symbolic effects; compare resulting sequences, not their action success flags as interchangeable labels. Matched checkpoints are diagnostic, not an independent randomized causal test of all possible actions.
- raw action, scene, mission, console and episode logs.

A scene with no eligible recovery provides mission evidence, not an unexecuted action label. A failed/rejected action must not be mislabeled as success. The assigned alternative may not be reached if earlier steps fail. V07A is deliberately targeted: each family tests its designated intervention, not every possible skill on every scene. Before fitting a general action-choice model, collect enough paired outcomes across overlapping regimes and hold out scene groups. Do not use family, policy/exploration, seed, episode, or post-action outcomes as pre-action features. Simulator yaw geometry must be replaced by a validated sensed estimate on real robots. No physical deployment.
