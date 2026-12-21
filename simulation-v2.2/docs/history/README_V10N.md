# ML-CARP V1.0N — Novel-failure adaptation experiment

This is an additive experiment for the V1.0 / V09C simulation release. Do not overwrite or retrain the existing learned models or change the Recovery Coordinator. The experiment uses the exact V09B dynamic planner (five-step search horizon, six plan revisions including initial plan, ten executed recovery steps per episode) and the same guarded IAM skills. Only the simulator starting-scene sampler and perturbation profile are new.

## Question

Can verified experience from earlier missions improve execution for repeated **previously untrained failure conditions** while the stable trained model remains unchanged?

The V07B empirical range for each feature is derived from the immutable model manifest, across all observed local actions, then conservatively padded by 5% of its span + 1e-6. Cell 3 is placed with a positive world-frame yaw in [36°, 44°], outside the padded global empirical yaw range. For both scenarios the sample is also required to pass the original table-boundary and object clearance tests. No failure, action, or success is injected. A scene can still finish without recovery. The model may use its original synthetic prior when empirical support is absent. This is a held-out *condition* of an existing failure type; it is not proof of recovering arbitrary new hardware faults or learning new actuator skills.

## Preregistered conditions

| Stream | Part XY | Part yaw draw | Required Cell 3 yaw | Dock XY/yaw | Detection miss/pixel noise |
|---|---|---|---|---|---|
| yaw | ±60 mm | ±45° | +36–44° | ±35 mm / ±8° | 0 / 0 |
| perception | ±50 mm | ±45° | +36–44° | ±35 mm / ±8° | 0.30 / 8 px |

Both use fixed initial picking, oracle-based simulation perception (with the existing synthetic measurement disturbances enabled in the perception family), direct PyBullet, transfer3, valid scenes, waypoint solver and enabled collision checks, and the exact same recovery skills. Geometry can change after the start, so measured pre-action novelty is independently checked.

## Controls and chronology

- dynamic_spc: trained stable model + synthetic prior fallback + temporary verified within-mission experience; no cross-mission persistent history.
- dynamic_aem: identical implementation, but persistent bounded 100-record action memory stays available across successive missions in the same family. Both safe success and safe failure labels are retained. Records are added only after observed outcomes; unsafe outcomes are not retained.
- Both start empty, receive the same scene seeds and repeat in chronological order; arm order alternates within a scene. Family memory files are isolated. No future observations or prior pilot memory are used in evaluation.
- Pilot: two scenes per family, two policies, eight processes, seeds 2600000 and 2610000. Pilot is a smoke test, not evidence for publication.
- Evaluation: 20 scenes per family, two policies, 80 processes. Seeds 2700000–2700019 and 2710000–2710019. First ten scenes per family constitute early exposure; the last ten constitute late exposure with accumulated experience. These are paired on each individual scene, not repeated identical scenes. Do not change profiles or tuning after viewing evaluation results. Any further tuning needs a separate fresh evaluation block. Dataset folders must be new/empty. AEM stays active in late exposure; this is a chronological online experiment, not a frozen holdout validation of memory.

## Windows PowerShell

Extract these six files into C:\robot_research\ML-CARP alongside V09C, V09B and existing models. No new packages. Run:

```powershell
cd C:\robot_research\ML-CARP
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v10n.py
.\.venv\Scripts\python.exe -u run_v10n.py `
    --iam-root $iam `
    --dataset dataset_v10n_pilot8 `
    --phase pilot
.\.venv\Scripts\python.exe summarize_v10n.py dataset_v10n_pilot8
```

After the complete successful audit (not necessarily all missions successful), run the evaluation in a NEW directory:

```powershell
.\.venv\Scripts\python.exe -u run_v10n.py `
    --iam-root $iam `
    --dataset dataset_v10n_test80 `
    --phase evaluation
.\.venv\Scripts\python.exe summarize_v10n.py dataset_v10n_test80
```

The summary reports both arms' actual mission and episode outcomes, collisions, safe stops, actions and cycle times; exclusive paired wins; early/late difference in AEM-minus-SPC success gaps; first recovery decisions and actual model support. First-checkpoint diagnostics only compare the first decision of the mission if both observed Cell 3 with matching geometry, initial failure, and state. Global out-of-envelope observations are a conservative marginal-range novelty diagnostic, not a trained OOD classifier. AEM memory weight at this first decision can only come from previous missions. Both arms' later decisions can use within-mission experience. A probability adjustment need not change the plan or improve results. If there are no observed matched first checkpoints, report the lack of first-decision evidence, without excluding any scene from the primary mission comparison.

Output: summary_v10n.json, missions_v10n.csv, paired_v10n.csv, plans_v10n.csv, original console and action traces, and per-family persistent memory JSON. Full engine/profile/source hashes and process identities are saved in benchmark_config.json and checked for consistency. Realized recovery success is not equivalent to whole mission success. Compare paired mission success as primary; treat late-minus-early paired success gap and OOD subset as exploratory, not statistically established causal learning curves. Inspect safe stops; do not bypass guards to improve results.

If any process exits with error, inspect its console.txt. The script refuses to continue an incomplete adaptive stream; preserve that folder and start a new one after resolving the problem. The package was unit-tested with generated trace fixtures and real mission geometry sampled offline; full PyBullet trials must be run on the user's installed IAM system.
