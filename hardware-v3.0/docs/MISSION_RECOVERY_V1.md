# ML-CARP hardware V3.0 — mission-level recovery integration, v0.1.0

## Purpose and boundaries

Native navigation remains responsible for all execution, motion, path planning,
localization, obstacle avoidance and its own recovery behaviors. ML-CARP adds
mission-level reasoning after a correlated native terminal failure. This package
introduces no native launch changes, no motor or velocity publishers, no ROS
action dispatch, no costmap clearing, no recovery permission and no change to
the existing safety or verified camera memory modules. The existing safety
monitor is still observation-only. This is an additive offline prototype.

The navigation case uses the identifier **NAV_F02:blocked_waypoint** to avoid
confusion with the existing F02 camera failure identifiers.

## Evidence from MentorPi

| Trial | Native outcome | Elapsed | Reported recoveries |
|---|---|---:|---:|
| N01 0.5 m goal | SUCCEEDED | about 4 s | 0 |
| N02 four waypoints | SUCCEEDED | 35.06 s | not recorded |
| N03 34-inch open passage | SUCCEEDED | 22.10 s | 5 |
| N04 30-inch open passage | SUCCEEDED | 32.20 s | 10 |
| N05 staggered obstacles | SUCCEEDED | 28.48 s | 4 |
| N06 blocked waypoint mission | ABORTED | 57.06 s | not recorded in final result |

N06 native terminal result reported missed waypoint index 2 (C). Feedback
advanced A→B→C; D was not reported. A/B completion is an inference from native
sequential action behavior, not independently measured visitation. The original
goal UUID and stop_on_failure setting were not preserved in the pasted transcript;
the new adapter requires both for a new trial. Goal C was too close to the
white-box region or other obstacle/costmap geometry in the reported planning
checks. The dynamic evaluation reported goal clearance 0.145 m, versus the
provisional 0.21 m criterion. A separate read-only environment check did not
resolve localization and costmap alignment uncertainty. No physical ML-CARP
recovery or experience admission has occurred for N06. The earlier action-server
crash was a separate failure (F01), not evidence of an obstacle-induced failure.

The synthetic fixture recreates the *pattern* of N06 and then fabricates a
temporary clearance event and successful C→D continuation. The fabricated
events, timestamps, clearance readings and simulated completion evidence are
not hardware observations or measurements of performance.

## Files

- recovery/mission_recovery_v1.py: mission state machine, existing native task
  tracker and safety flags, exact suffix preservation, accessibility verification.
- recovery/mission_recovery_adapter_v1.py: normalization of the already-owned
  native FollowWaypoints accepted goal handle, feedback and get_result response.
  It does not send or cancel goals, and is not a ROS node. It requires the
  integrating client to supply a real verified graph epoch and confirmed native
  stop_on_failure setting; the adapter's message shapes have been mock-tested,
  not exercised on the installed ROS runtime.
- experience_memory/mission_recovery_memory_v1.py: strict replay and separate,
  synthetic-only experience admission and retrieval. No edits to the existing
  camera memory database. A historical match recommends an existing skill
  rather than authorizing movement or transferring past coordinates.
- experiments/mission_recovery_replay.py: deterministic offline demonstration.
- tests/test_mission_recovery_v1.py: unit and regression tests of new logic.

## Install and run on Windows, robot can stay off

Extract the patch to a new directory. From that directory run
install_mission_recovery.ps1 with the hardware-v3.0 repository as Target.
The installer refuses any existing destination before copying. It does not
change the repository's old files or commit changes.

From the hardware-v3.0 root:

    py -3.12 -m unittest discover -s tests -p "test_mission_recovery_v1.py" -v
    py -3.12 -m unittest discover -s tests -v
    py -3.12 -m experiments.mission_recovery_replay --output evidence/mission_recovery/synthetic_01

Use a new evidence directory for every demonstration. Expected new tests: 40.
Expected Windows suite count: 359 if the last reported 319-test baseline
has not changed. The archive omitted detection, dashboard, event_logging and
several original experiment modules, so the complete Windows regression cannot
be independently reproduced from the provided archive. Local validation:
193 existing tests passed; nine existing test modules could not import missing
dependencies, both before and after applying the patch. All 40 new tests
passed. The full Windows test suite must be run by the user.

## Decision and next hardware integration

Native action stays in control until an accepted, owned goal reaches a terminal
result. An ABORTED result with one failed index matching the latest native
waypoint feedback and stop_on_failure=true supports a native-reported prefix.
Cancellation, loss of the graph epoch, inconsistent states, or missing evidence
produce a hold. The recovery layer checks the original C target; it must not
redefine C as a nearby reachable substitute.

For the next real N06-like run, use the existing supervised client and feed the
accepted handle, matching feedback and result into FollowWaypointsObserver.
Use an actual continuously observed graph epoch, not a constant fabricated
identity. The observer's state is in-memory; the integrating client must save
the raw action journal and observation provenance. The adapter requires result
from the same handle. The existing planning-only spatial/environment scripts
were not included in this source archive; connecting them to
route_observation remains a next-stage task. Needed inputs:

- same mission and failed waypoint, unique sample ID, monotonic observation
  receipt in the same clock as the adapter and current verified graph epoch;
- native planner's correlated successful response (or positively established
  no-path outcome), exact target endpoint error, goal and full path clearance
  in meters using current aligned map observations and actual footprint;
- independently assessed localization consistency, fresh local/global
  costmaps and LiDAR, and known idle native action state. A missing or ambiguous
  measure stays unverified, never a fabricated True.

The prototype uses the same provisional 0.21 m clearance and 0.10 m endpoint
criteria as the prior planning-only experiments. These are research filters,
not certified safety distances or guarantees of physical feasibility. It
requires a two-second sustained accessibility window, at least three distinct
samples, maximum one-second gaps, and maximum two-second age. It invalidates a
review when freshness expires. Repeated observations of an unchanged or
genuinely blocked destination must not cause automatic motion. If the route
becomes accessible, the exact C→D suffix is presented for separate operator
review. No permission to submit it is generated. The simulation harness alone
can report a synthetic resume and fabricated independent verification.

## Research design for physical comparison

After the separately required physical motion prerequisites have been verified,
conduct a matched temporary-obstruction scenario in which the same original
waypoint is temporarily inaccessible. Compare native-only (including available
native recovery), a simple restart/retry baseline, and ML-CARP checkpoint-aware
wait/verify/continue using the same obstacle, start pose, waypoint tolerances,
clearance intervention schedule, time budget and safety conditions. Report
mission completion, independently confirmed visitation, recovery time, repeated
waypoints, native recovery count, and operator interventions. Do not narrow a
passage further solely to force failure. If the destination is physically
inaccessible, wait or request assistance; don't reduce clearance to force
success. Document if a human removes a temporary obstacle.

Memory retrieval in the offline example is a separate advisory match from a
previous replay-verified synthetic trace, obtained before the second synthetic
resume. It is NOT an observed performance improvement, online learning, or
physical experience reuse. Physical memory admission must be designed around
actual complete recovery evidence, independent task verification and authority
separation. F01 crash/restart recovery is a future separate skill.
