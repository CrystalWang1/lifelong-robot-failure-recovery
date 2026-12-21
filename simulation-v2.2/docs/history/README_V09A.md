# V0.9A — Unified recovery skill registry

Extract these new files into the existing ML-CARP folder containing V0.8B. No
existing files are overwritten and no model retraining is needed.

- carp_v09a_registry.py: eight declarative contracts, live offer validation,
  portable symbolic state transition and bounded preview enumeration.
- iam_carp_v09a.py: wraps the actual V0.8B adapter and planner; logs validated
  offers and hypothetical candidate paths. Original plans retain execution.
- run_v09a.py: isolated simulation integration runs with SPC + AEM by default.
- summarize_v09a.py: registry coverage, errors, executing and preview path lengths.
- test_v09a.py: nine tests, including the actual adapter offer implementations.

## Run in Windows PowerShell

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe test_v09a.py
    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
    .\.venv\Scripts\python.exe -u run_v09a.py --iam-root $iam --dataset dataset_v09a_pilot6 --per-family 2 --seed 2300000
    .\.venv\Scripts\python.exe summarize_v09a.py dataset_v09a_pilot6

This deliberately reuses the six V0.8B pilot scenes for a regression check;
it is not a new held-out performance evaluation. The AEM starts empty in
the fresh dataset. Six processes should complete, and registry errors should
be zero. Distinct offered skills depend on actual failures and policy choices;
all eight need not appear in six missions. An eligible recovery should
exercise the registry. With the old policy, the same pilot seeds previously
achieved six successful missions and zero collisions. Investigate discrepancies.

## Design boundary

The registry is portable symbolic logic, not a hardware motion controller.
Names are not execution authority. Each adapter's offered skills, actual
preconditions, legacy prediction effects and cost are validated; unrecognized
or inconsistent offers fail closed in the current recovery loop. Existing
collision filters, motion guards, outcome verification and stop limits
remain in the V0.8B path. The old reachable flag means that a target is
available, not independently proven reachable. REPLAN_ARM checks IK, not
an entire motion trajectory. The preview conservatively invalidates old IK
after reacquisition. Its registry identity separates sequential9 from the
old burst implementation.

The preview enumerates up to five complete candidate paths of at most five
steps, in ascending symbolic cost. It is not empirical ML scoring or actual
execution, and only uses the currently offered skill set; it does not enable
all eight skills simultaneously. The V0.8B planner still selects and executes
plans, and uses the existing within-mission and cross-mission memories.
V0.9B will move generation and ranking into the registry and introduce
composable skill availability. Yaw alignment and grasp verification currently
depend on simulator information, not yet validated on real hardware.

Regression tests checked state/contract behavior and production offer logic
without actuating the robot. The local workspace lacked XGBoost, so the import
was stubbed only for the no-inference local tests. Full simulator validation
is deferred to the user's installed environment.
