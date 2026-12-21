# V0.9B — Executable ML-guided dynamic recovery planner

Install these five new Python files in your existing ML-CARP directory,
with V0.9A, V0.8B and all earlier dependencies installed. No existing source
or model file is overwritten. No model retraining is required.

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe test_v09b.py
    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
    .\.venv\Scripts\python.exe -u run_v09b.py --iam-root $iam --dataset dataset_v09b_pilot6 --per-family 2 --seed 2300000
    .\.venv\Scripts\python.exe summarize_v09b.py dataset_v09b_pilot6

This regression pilot reuses the six V08B/V09A pilot scenes. Unlike V09A,
the V09B planner actually controls which recovery actions are selected.
Do not interpret the six reused scenes as held-out evidence of performance.
Use a fresh dataset directory and memory scope for each experiment.

## Implementation

- Composes the tested IAM skill implementations: standard and sequential
  object reacquisition, guarded redocking, arm IK check, standard/high/higher
  clearance grasp, and yaw-aligned grasp. All eight are available as a
  capability catalog, not unconditional permission to execute.
- Existing robot motion guards, runtime collision checks, and measured
  outcome verification remain in place. A live skill is validated immediately
  before execution. The expanded interventions are limited to one attempt
  each per episode; additional ones are enabled only for target cell 3.
  A legacy redock offered after IK failure can still be used for another cell.
- Each planning call searches feasible non-cyclic paths up to five actions,
  ranks using sum of negative log success scores plus 0.08 times symbolic
  costs, and audits the top five. The score is a heuristic, not a calibrated
  full-plan success probability. The planner re-observes and reranks after
  every executed step, retains the suffix if it still wins, otherwise replans.
  At most ten executed actions and six new plans per episode.
- For the actual measured first action, use V07B local SPC if the support
  check succeeds. Sequential9 and untrained cells do not use empirical
  estimates. The earlier offline synthetic model is the explicit fallback,
  including for projected future symbolic states. Never pass actual root
  geometry as imagined future geometry.
- Adaptive memory uses the V08B similarity machinery on action identities
  with a NEW memory scope (up to 100 records per family). Only actual,
  safely observed execution outcomes are retained, including verified false
  outcomes. Memory adjusts root probabilities, not hypothetical future
  geometry or whole-plan empirical probabilities. The SPC arm learns within
  a mission too but does not reopen or save cross-mission memory.
- This does not reuse the earlier checkpoint strategy-level archive as action
  training data. There is no online model refitting.
- No physical deployment: the existing simulator-specific yaw pose,
  assisted attachment and other simulator observations are not hardware
  validation.

## Expected pilot output

Six exit=0 trial=True lines. These mean valid trial logs, not necessarily
mission successes. The summary checks planner-selected actions and verified
execution logs. It reports PLAN/KEEP/REPLAN, lengths, candidate counts,
empirical vs synthetic priority sources, memory adjustment counts, skill
execution and mission outcome.

Local ten tests passed. Regression tests exercise selection, dynamic
composition, receding horizon, failure replanning, safe stops, limits,
actual adapter offer generation, empirical scope and memory. XGBoost is not
installed locally; test probabilities and model import were mocked only
for no-inference regression tests. A subsequent wiring smoke reached IAM
session startup but could not load missing assets/urdf/mir250_ur5e.urdf in
the provided source archive; full PyBullet execution needs the installed
Windows project. No actual simulation performance numbers are claimed yet.

## V09C next

Stabilize the executable system, verify several real simulated recovery
traces, and package the complete run/verification workflow. The planner
ranks sequences but does not learn a new transition model or claim global
optimality. Safe stop is a valid outcome when no supported path exists.
