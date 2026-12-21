# ML-CARP V0.6B: frozen offline empirical models (research prototype)

## Install on Windows

Extract this ZIP into C:\robot_research\ML-CARP (files and models_v06b folder are at the archive root).
The existing carp.py, model.json, IAM scripts, safety checks and dataset remain unchanged.

From PowerShell in ML-CARP:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_v06b.txt
.\.venv\Scripts\python.exe verify_v06b.py
```

The models have **already been trained**. Optional reproduction using either the original ZIP or the extracted dataset folder:

```powershell
.\.venv\Scripts\python.exe -u train_v06b.py --dataset .\dataset_v06a2_train294 --out .\models_v06b_reproduced
.\.venv\Scripts\python.exe verify_v06b.py --model-dir .\models_v06b_reproduced
```

Use a new output directory so the delivered frozen version stays intact. The trainer also accepts --dataset .\dataset_v06a2_train294.zip. Versions used in training are recorded in model_manifest.json; exact numerical reproducibility across OS, versions, or CPU architectures is not guaranteed.

## What this version does

- Fits three distinct shallow, regularized XGBoost models (fixed hyperparameters).
- Success models use binary logistic objective; duration model uses squared-error regression fitted only on successful missions.
- Five-fold scene-separated OOF validation, shared assignment across model tiers, family-stratified scene assignment.
- Baselines fit **only training** fold data: Laplace-smoothed action/strategy frequency; median successful duration by strategy.
- Learning curves use 25%, 50%, 100% of the training groups in each fold and identical held-out folds.
- Final native XGBoost JSON artifacts refit on all eligible rows only after OOF evaluation. These are preliminary frozen models; their OOF scores are not independent external-test scores.
- Standalone inference API FrozenModels returns scores only; does not execute commands, alter trajectories or bypass safety.
- Existing V0.5D/V0.6A2 controller remains intact. No new planner runtime integration, no memory or online retraining yet.

## Evidence

| Model / metric | Baseline | XGB |
|---|---:|---:|
| Local action ROC AUC | .796 | .900 |
| Local action Brier loss | .0510 | .0411 |
| Local failure average precision | .197 | .543 |
| Mission strategy ROC AUC | .326 | .713 |
| Mission strategy Brier loss | .0976 | .0881 |
| Successful mission duration MAE (s) | 1.55 | 1.13 |

Data: 1,011 local actions (951 verified, 60 failed, 117 scenes), 294 mission attempts (263 successful, 140 scenes), zero reported mission collisions. Three failed local actions had safe_after=0; do not characterize the dataset as entirely safe. Fixed/assisted grasp and simulator geometry are not equivalent to physical grasp validation. Local high AUC is not sufficient for autonomy: the default .5 threshold detects only 6 of 60 local failures and zero of 31 mission failures. The scores are not calibrated for deployment; threshold tuning would require separate validation.

### Important planner-level counterexample

42 paired scenes with observations for both adjust and restore_nominal. XGB candidate ranking uses only held-out probabilities and held-out conditional-success duration predictions. An illustrative failure loss of 120 seconds is chosen for sensitivity analysis, NOT learned and NOT elapsed recovery time. The model's expected loss is p(success)*predicted_success_duration + (1-p(success))*failure_penalty. Observed loss uses actual success duration or penalty. This does not capture the elapsed cost of failure, safety severity or retry behavior.

| Policy on 42 paired scenes | Successful missions | Mean seconds among successes |
|---|---:|---:|
| Always adjust | 30 | 46.42 |
| Always restore | 37 | 82.00 |
| XGB success-only | 37 | 82.00 |
| XGB illustrative expected loss (120 s penalty) | 30 | 46.42 |
| Free-fraction heuristic (3 - 3 log(free_fraction) vs 7.1) | 38 | 64.25 |
| Retrospective min-loss oracle | 38 | 53.97 |

The free-fraction rule is an offline replay of the candidate-cost formula, not a new execution benchmark. The oracle is deliberately retrospective, not a deployable policy. XGB **does not yet improve on the heuristic for mission selection**. Do not replace the existing planner policy based on these data. Local probabilities may become one auxiliary signal after a focused held-out comparison with the existing local cost model.

## Feature contract

Local: categorical candidate action (five observed types), normalized object geometry, dock error/yaw in metres/radians, measured Boolean reachable/trajectory/visible flags. Mission: strategy, free_fraction, blocker_count, relocation_available and normalized target/blocker geometry. Geometry was computed by instrumentation using simulator truth, normalized by the object bounding-box diagonal. Real hardware would need sensed equivalents and domain-shift evaluation. Do not send raw metres where a normalized feature is required.

The schema excludes seed, scene family, trial IDs, action step, sampling/exploration labels, joint-angle indices, post-action outcomes, and target-error-to-truth. Unknown or missing required inputs cause a scoring error; never impute them to zero or interpret scorer output as feasibility. Candidate preconditions and safety checker must run first; plausibility/domain checks and abstention for out-of-distribution inputs remain to be implemented. No probability for REDOCK_BASE (unobserved); REPLAN_ARM has 333/333 successes and hence no learned within-action failure discrimination. Local grasp variants have skewed support; per-action Brier scores in metrics.json.

## Artifacts

- train_v06b.py: reproducible trainer; accepts ZIP or extracted directory.
- carp_v06b_model.py: feature schema and standalone model-loading interface.
- verify_v06b.py: load/contract/fold/metric smoke tests.
- models_v06b/: three native models, model_manifest.json, metrics.json, OOF CSVs, scene_folds.csv. OOF files preserve scene ID for analysis and audit, not training input.
- requirements_v06b.txt: dependencies.

## Next phase (recommended)

V0.6C: evaluate local action ranking using genuinely held-out seeds, real failure cases and multiple executed options per scene (still respecting all safety constraints). Keep the free-fraction mission heuristic as the reference until an ML policy beats it on held-out paired scenes. Collect REDOCK_BASE, IK/reachability failures, perception misses without oracle-only measurements and more constrained cases. Build a separate verified episodic memory later; it may adjust bounded scores but never bypass planner preconditions or controller safety. No physical hardware use until the sensor and safety contracts have been validated on that platform.
