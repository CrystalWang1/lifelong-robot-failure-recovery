# ML-CARP 1.1A — Recovery Coordinator (simulation integration)

This additive patch wraps the V0.9B dynamic engine; it does not edit the V0.9C
release or its V1.0 evaluation. Complete the original V1.0 experiment unchanged.
The purpose of this version is to establish an explicit native-controller to
ML-CARP command handoff before developing the physical Hiwonder adapter.

## Architecture
1. Native subsystem remains responsible for ordinary execution/local recovery.
2. On terminal native result, Recovery Coordinator reads the adapter's status.
3. Active native recovery -> WAIT_NATIVE, no CARP command.
4. Verified native success -> RESUME_MISSION, no CARP command.
5. Failed, supported operational fault + reported safety + released command
   channel -> acquire an episode-scoped CARP execution lease.
6. Existing V09B generates/ranks/replans with its unchanged model and memory.
   Each actual skill call through the new proxy checks the lease again.
7. On verified recovery + released channel + safe state, return ownership
   to the mission. Missing information, unsupported fault, loss of permission
   or unverified result -> withhold resume; report SAFE_STOP. A stop latches
   the coordinator; no automatic reset is implemented.

The synchronous IAM adapter enters the coordinator at the existing eligible
failed-pick hook, AFTER native IK/path recovery is exhausted and the call has
returned. It checks the existing adapter's safety observation and absence of
the synchronous servo callback. The planner may continue to use native IK,
clearance checks, navigation or arm execution internally through the same
unchanged guarded skills. Pre-motion "collision" exceptions are mapped to
"path_refused"; actual contact/disabled filters/held payload/ineligible
failures remain outside the hook. Native-success and native-active cases are
covered by contract tests, not newly measured in this IAM failed-pick pilot.

The lease is local Python synchronization, not certified safety or physical
command arbitration. SAFE_STOP here means that the coordinator disallows
further task execution; hardware safety and actual stopping must be managed
independently. No hardware reset, protective-stop bypass, emergency-stop
override, or optional native recovery disabling is implemented.

## Run on Windows
Extract all files in this ZIP directly into C:\robot_research\ML-CARP.
Keep all previous patches and trained models, in particular V09B and V09C.
No existing files are replaced. Run from that folder:
```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v11a.py
.\.venv\Scripts\python.exe -u run_v11a.py `
    --iam-root $iam `
    --dataset dataset_v11a_pilot6 `
    --per-family 2 `
    --seed 2300000
.\.venv\Scripts\python.exe summarize_v11a.py dataset_v11a_pilot6
```

The six processes reuse V09B pilot seed ranges for regression, not independent
evaluation. The default policy is dynamic AEM, with new empty per-family
memory streams and guarded PyBullet missions. Never reuse a V1.0 evaluation
dataset or memory file. The runner checks prior training seed overlaps, records
code/model hashes and environment, and refuses nonempty datasets. If a process
fails, preserve its console/output, fix it, and rerun in a fresh folder.

Expected evidence: NATIVE_REPORT -> CARP_ACQUIRED -> CARP_RETURNED ->
RESUME_MISSION (or SAFE_STOP). A failed mission is not necessarily a software
failure; pilot success is not required for every mission. The summarizer checks
ownership transitions against real actions, planner logs, episode outcomes,
and persisted memory. No recovery record is expected on missions where the
initial pick succeeds without invoking the recovery hook.

## Validation and hardware boundary
17 local tests passed, including the actual symbolic V09B planner on a mock
robot plus a complete synthetic mission-log audit. No full PyBullet run was
possible here because the IAM archive lacks robot assets. Run the above
six-mission integration pilot on the Windows system. This patch does not
implement Hiwonder hardware communication. For V1.1B, identify the robot's
exact controller/ROS action interfaces and implement authoritative terminal,
cancel/idle acknowledgement, external command ownership, safety status, and
physical verification. Use supervised, bounded testing. The learned model
scores are not safety decisions. Keep independent hardware safety active.
