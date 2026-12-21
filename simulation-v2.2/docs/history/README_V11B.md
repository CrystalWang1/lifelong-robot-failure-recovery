# ML-CARP V1.1B — Minimal Coordination Interface

An additive adapter for the existing V1.1A Recovery Coordinator and the
existing V09B planner. No changes to trained ML models, skill contracts,
persistent memory, V1.0N experiments or existing source files.

## Integration contract (one new callback)

A platform adapter implements `read_status()` and supplies the existing
lease-guarded recovery execution callback. No new planning or learning
algorithm. The interface reuses V1.1A's recovery ownership, terminal-result
checks, execution lease, and latched stop.

```python
from carp_v11b_interface import (
    CoordinationInterface, ControlSnapshot, ComponentStatus
)
from carp_v11a_coordinator import NativeReport, NativeStatus

# One coordination interface per exclusive command domain.
interface = CoordinationInterface(("mir250", "ur5e"))

# Illustrative shape for a future adapter, NOT actual device communication.
# Every field must be retrieved and classified by the platform adapter.
# Never use guessed defaults or copy the mock values from tests.
#
# def read_status():
#     return ControlSnapshot(
#         task_id=original_task_id,
#         report=read_original_native_task_result(),
#         components=(read_base_status(), read_arm_status()),
#         system_status_fresh=read_system_freshness(),
#         system_motion_permitted=read_system_permission(),
#         handoff_confirmed=read_arbiter_handoff(),
#         goal_verified=verify_task_goal())
#
# result = interface.coordinate(
#     original_task_id, read_status, existing_lease_guarded_recovery, audit)
```

The one read-only snapshot contains:
- Original task ID and native application-level result: ACTIVE, SUCCEEDED,
  FAILED or UNKNOWN; if failed, the recognized operational failure and
  evidence of the terminal result.
- One status per required component: freshness, reported motion permission,
  and whether the original native application has released command ownership.
- Integrated-system status freshness and permission to move.
- External handoff confirmation: the task's native operation has terminated
  or acknowledged cancellation, and the independent arbiter has reserved
  the command domain against competing task dispatch. Not just motor idle.
- Task goal verification, from the existing platform's verification logic.

Only explicit boolean True authorizes permission/release/freshness; unknown,
missing, malformed and stale information prevents permission. Goal must be
explicitly known. All required components must be present once. The snapshot
must belong to the correct task. The original native task's terminal status
must remain consistent during recovery, not the status of individual CARP
skills executed through the native controllers.

Results:
- WAIT_NATIVE: native task is active; ML-CARP does not start.
- NATIVE_SUCCESS: terminal result and goal verified; no CARP action.
- CARP_SUCCESS: verified recovery; mission may resume.
- SAFE_STOP: withhold task execution; the coordinator is latched and requires
  external review. No automatic reset.
- BUSY: the local coordinator already owns an episode; no concurrent recovery.

## Simulation-only validation

Extract the four new files into C:\robot_research\ML-CARP alongside V1.1A,
V09B and V09C. No new dependencies.

```powershell
.\.venv\Scripts\python.exe test_v11b.py
```

18 tests include missing/stale component status, each component's veto,
native active/success, unsupported safety stop, changing original result,
unknown handoff, lost permission, verified success, and the real symbolic
V09B planner on an in-memory mock. They do not certify physical safety.

Optional ONE existing-scene regression check, not a new experimental phase:

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe -u iam_carp_v11b.py `
    --iam-root $iam `
    --dataset dataset_v11b_check1
```

The simulation entry point uses just one aggregate IAM simulation component
and the existing simulator observation. It does NOT manufacture MiR250 or
UR5e physical status signals. It calls the unchanged V09B planner through
the V1.1A guarded robot proxy. It writes release_v11b.json, the usual planner
and action logs, and coordinator_v11b.jsonl for eligible recoveries. Expected
events: NATIVE_REPORT -> CARP_ACQUIRED -> CARP_RETURNED -> RESUME_MISSION,
or SAFE_STOP. If the ordinary mission succeeds without failure, there is no
recovery log. A mission failure is not necessarily a software error. A new
dataset directory prevents reuse of prior experiment memory.

## Hardware boundary

This interface is application-level coordination, not a safety-rated
controller or real-time stop function. It has no physical communications,
motor commands, safety-reset endpoints or bypass mechanisms. The lease is
local software synchronization. A hardware adapter must supply authoritative
and sufficiently fresh native/task status, independently enforced
system-level safety and command arbitration, and actual verification. It must
map real faults conservatively, never guess that a safety stop is an ordinary
motion failure, and withhold permission on loss of communication or stale
telemetry. The adapter is responsible for determining freshness using its
actual status sources; the contract cannot independently verify that flag.
The device/controller and integrated safety chain must remain independent and
able to inhibit motion continuously even during an issued action. The callback
checks are discrete, not a replacement for that chain. No physical driver or
handshake has been validated here.

For the university AMR, replace application-level recovery only where
authorized; keep independent safety enforcement. For a commercial robot,
use only documented, supported commands and handoff/status information. If
authoritative information is unavailable, stay in observe-only mode and do
not authorize motion. No native safety function should be disabled. Actual
physical integration requires platform-specific, supervised validation.

## Research scope

No additional large experiment or ML retraining is necessary. This is a small
engineering bridge, not another scientific treatment. Keep the existing V1.0
and V1.0N experiment datasets unchanged.
