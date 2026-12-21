# ML-CARP V0.7B — Preliminary offline recovery models

## Installation (Windows PowerShell)

Extract this archive inside C:\robot_research\ML-CARP, preserving the models_v07b directory. No existing IAM files or previous models are replaced. This is an offline package, not a robot control patch.

    .\.venv\Scripts\python.exe -m pip install -r requirements_v07b.txt
    .\.venv\Scripts\python.exe verify_v07b.py

Optional reproduction from the original V07A archive (place it in ML-CARP, or specify its full path):

    .\.venv\Scripts\python.exe train_v07b.py --dataset .\dataset_v07a_train120.zip --out .\models_v07b_reproduced

## Data and validation

120 successful process executions, 60 paired PyBullet scenes, 55 matching recovery checkpoints, 576 observed non-injected actions (436 verified), 110 candidate sequence outcomes (75 recoveries). No reported collisions; no unsafe-after action flags. The source SHA-256 and dependencies are recorded in manifest.json. All rows for a scene, including both alternatives and all actions, share the same fold in five-fold grouped cross-validation. Final models are refit using all available data. OOF CSVs are validation predictions, not independent held-out results.

Each candidate is scored at its first matched observation: yaw/standard grasp suffix at grasp readiness, burst+fallback/single-frame recovery at episode entry, redock+reacquire/continue recovery at entry. The target is observed suffix recovery, including subsequent fallback, not isolated intervention outcome or complete mission success. Time target is sum of logged remaining action simulation seconds, not wall time or complete mission time. Candidate identities and pre-action numeric geometry/state/failure kind are inputs. Scenario, seeds, outcomes, and other future information are excluded from features. Some geometric quantities rely on simulator truth; hardware would need equivalent validated observations. Family-specific choice sets were fixed by the experiment; cross-family simultaneous selection has not been validated.

## Frozen models

- local_success.json: immediate action verification classifier.
- sequence_success.json: candidate recovery outcome classifier.
- sequence_elapsed.json: remaining action time regressor.
- paired_delta_success.json and paired_delta_elapsed.json: exploratory paired alternative-minus-legacy outcome and time regressors. Their predictions are differences, not independent probabilities.

carp_v07b_model.py exposes FrozenRecoveryModels, local_estimate, sequence_estimate, paired_advantage. It rejects unobserved candidates/failure kinds and missing/out-of-marginal-range observations; marginal bounds do not establish joint support or safe feasibility. These are preliminary uncalibrated estimates, not confidence guarantees. Keep safety checks and verification independent.

Example (offline only):

    import pandas as pd
    from carp_v07b_model import FrozenRecoveryModels
    m = FrozenRecoveryModels("models_v07b")
    row = pd.read_csv("models_v07b/sequence_oof.csv").iloc[0].to_dict()
    print(m.sequence_estimate(row["decision_type"], row))
    print(m.paired_advantage(row["decision_type"], row))

Use the frozen fitted package for loading checks only on these training records; use OOF predictions for validation.

## Evidence and recommendation

Observed recovery per matched family:
- yaw: legacy 11/18 vs yaw 18/18.
- perception: legacy 2/17 vs burst+fallback 10/17 (burst immediately verified only 2/17).
- dock: legacy 14/20 vs redock 20/20.

OOF immediate verification AUC: XGB .922 versus action frequency .878; Brier .102 vs .101. OOF sequence AUC .776 versus strategy frequency .790; Brier .173 vs .149. Time MAE 2.483 vs 2.643 seconds.

Illustrative paired replay with loss = observed remaining action seconds + 30 seconds per failed recovery:
- Always legacy: 27/55, mean loss 22.897.
- Always expanded alternative: 48/55, mean loss 12.714.
- Geometry rule: 47/55, mean loss 12.467.
- XGB sequence+time: 42/55, mean loss 13.752.
- Exploratory paired difference model: 47/55, mean loss 11.907.
- Retrospective oracle: 49/55, mean loss 10.000 (not deployable).
Sensitivity cases at 10 and 60 seconds are included in metrics.json. The penalty is an illustrative engineering preference, not measured economic cost. Replay selects observed branches from matching scene checkpoints; it is not a fresh execution. The paired model was explored after inspecting the initial models' validation, and has no independent evaluation here. The training set is small and some actions (yaw-aligned grasp, arm replanning) have only positive outcomes. Burst sensing adds opportunities and may change subsequent random draws. No claim of causal benefit of an individual successful burst should be made.

Recommendation: do not replace the alternative-first controller with ML trained on this sample. In V0.7C, run independent held-out paired trials with a locked alternative-first baseline, geometry rule, and shadow-scored ML. Collect more examples that expose genuine alternative tradeoffs, failure diversity and cost variation, then evaluate policy on new scenes before letting it choose actions. Preserve a safety/feasibility gate, bounded retries, closed-loop observation and safe stop. Do not use these models to control actual hardware.
