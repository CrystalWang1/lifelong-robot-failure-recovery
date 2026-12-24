# Step 51E.3 — consolidated mission integration (shadow / observation)

## Scope

This additive package connects the existing 359-test mission-recovery baseline
to a real ROS Humble planning-only adapter, externally owned native action
results and externally supplied waypoint-visit evidence. It changes no native
launch, controller, recovery behavior, safety files or original recovery modules.

It is deliberately not a standalone physical-motion runner: the currently
available safety supervisor is offline only, and the available documentation
still does not verify hardware physical stopping or a watchdog. No new
FollowWaypoints goal, velocity, behavior, actuator, parameter change, costmap
clear, lifecycle change or authority grant is issued by this package. The
only ROS action it can request is /compute_path_to_pose, which computes a path
without executing it. Planner requests are only made after an externally owned
native terminal failure, verified graph continuity and conservative logical idle
checks. An original or continuation native action's execution and cancellation
remain the responsibility of its already-authorized external owner. A native
terminal result or cancellation request is never evidence of a physical stop.

The Pi-only f02_bypass, spatial_recovery and environment_verifier scripts were
not inside the uploaded Windows archive; their code was not reconstructed.
The new geometric filter is independent and intentionally conservative. It
implements the original-target wait/verify/continue strategy, not autonomous
spatial repositioning or alternate destination substitution.

## Install and offline validation

From the extracted package, use install_live_integration.ps1 with the Windows
hardware-v3.0 directory as Target. All destination paths are checked before
copy, and File.Copy refuses to overwrite. Then from the Windows source root:

    py -3.12 -m unittest discover -s tests -p "test_live_mission_integration_v1.py" -v
    py -3.12 -m unittest discover -s tests -v
    py -3.12 -m experiments.mission_recovery_experiment --output evidence/mission_recovery/step51e_shadow_01

Expected 49 new tests; 408 total if the user's verified baseline is unchanged.
The CLI is explicitly synthetic; it runs without ROS, robot or motor interface.
It generates distinct fake geometry observations and an advisory C→D suffix.
It does not generate actual recovery-success evidence. E1/E2 can be selected
with --condition E1 or --condition E2 for native-only and simple full restart
advisories. E4 holds because physical experience admission is not implemented.
Use new output directories. The synthetic fixture is not the original N06
geometry, and cannot establish a real recovery time or performance advantage.

Local verification: 272 existing tests passed; six existing test modules
could not import absent detection/dashboard/event_logging sources; the same
six import failures existed before and after installing the patch. 49 new tests
passed. A full Windows regression and real ROS runtime validation remain pending.
The PowerShell installer is not executed in the Linux packaging environment.

## Components

- native_mission_client_v1: attaches to externally accepted native goal handle;
  bounded result polling; timeout/unknown results do not imply physical stop.
- live_route_evidence_v1: conservative fresh map, scan, pose and path assessment.
- ros_route_observer_v1: real ROS message subscriptions, transforms and native
  ComputePathToPose action only, graph epoch and logical-idle monitor.
- live_recovery_coordinator_v1: original owned goal, prefix/suffix, route
  samples, current review, method-specific comparison conditions, JSONL journal.
- live_mission_verifier_v1: matches exact separately submitted suffix and its
  native result to external waypoint-visit observations.
- live_mission_memory_v1: archives a candidate record only; it does not admit
  physical memory, authorize E4 or interact with the verified camera memory.
- mission_recovery_experiment: one integration API for existing native action
  owner's node/executor and offline fixture CLI.

## Actual ROS2 adapter contract

The integration uses the Humble ComputePathToPose goal/result interface:
https://api.nav2.org/actions/humble/computepathtopose.html

The installed software and topic types must be checked at runtime. All ROS
imports are lazy. The exact MentorPi runtime is not available in the packaging
environment; the actual subscriptions, QoS, TF lookups, action graph and planner
request were not run on ROS. Geometry, state and hook contracts are unit tested.

Use one executor thread for the existing native client and these callbacks.
Do not create a second motion owner. Import MissionRecoveryExperiment into the
existing supervised FollowWaypoints client:
1. Construct with that client's Node, unique mission_id, exact Waypoint list,
   new output path and E1/E2/E3 condition.
2. While spinning the executor, call preflight() until it returns a real stable
   epoch or a bounded caller deadline is reached. This is graph evidence only.
   No submission permission is derived from it.
3. When the independently authorized existing native owner receives acceptance,
   call experiment.accepted(actual_goal_handle, stop_on_failure=confirmed_value,
   timeout=existing_native_deadline). Buffer early feedback until actual handle
   acceptance; then call experiment.feedback(msg) for that goal. Do not pass an
   assumed value for stop_on_failure. The owner must independently confirm and
   preserve it, and must handle rejected acceptance/unknown results.
4. Continue spinning the existing executor, call experiment.poll() frequently.
   The original native result arrives via that handle's result future. The
   existing coordinator identifies the failed waypoint from the real result and
   matching feedback (same goal and graph epoch).
5. E3 then evaluates original-target accessibility using the native planner and
   live observations. The only positive output is RESUME_FOR_REVIEW, with exact
   original suffix and physical_motion_enabled/intervention_authorized=false.
6. A separate native execution authority is still required. This package
   deliberately does not implement it. If an appropriately authorized external
   owner later submits the exact suffix, the integration can observe acceptance
   using observation_of_continuation(handle, actual_waypoints, timeout=...).
   Pending planner action, graph change, or an expired advisory rejects that
   observation. It is NOT a preauthorization or a safe-motion interlock.
7. Independently measured external waypoint visits can be supplied via
   external_visit; each must have a unique observation ID, source ID, actual goal
   UUID, suffix-local index, measured pose/heading and bounded monotonic times.
   AMCL is not independent physical ground truth. The external evidence source
   is not authenticated by this version. Result success alone is insufficient.
8. Continue polling for the actual externally owned continuation result; archive
   a candidate if available. No candidate is eligible for physical memory.
9. The existing action owner must resolve any uncertain accepted goal,
   cancellation or timeout separately. Close observer only when its planning
   action is terminal; the destructor cancellation request is not confirmation.
   Do not issue more motion if the external owner cannot resolve its goal.

There is no standalone live CLI that dispatches goals. User action owner from
the earlier N06 test was not provided as a source file. Connecting these hooks
to that owner and verifying physical execution authority are required before
authorized physical experiments. Do not deploy the synthetic demo in an
actuating role.

## Continuous route assessment and limitations

The adapter monitors the expected native action-server graph and unique
sensor-data endpoints, and records a graph epoch on identity changes. It
deliberately treats unknown status of any discovered motion action as unknown
logical idle; even an unused native action that never publishes status can
block planning. Missing/unknown planner action status also blocks new planning.
Do not manufacture empty status messages or replace these checks with a
constant True. The next actual adapter run must check this behavior once, rather
than repeatedly run standalone infrastructure checks. Graph continuity and
logical idle are NOT physical safety or exclusive control guarantees.

A cached plan may be at most five seconds old, and is checked against the
current pose, exact target and each fresh source set at roughly 2 Hz. Source
timestamps and monotonic receipt time are both checked. Costmap, scan and pose
age limits: 1.5s global, 0.75s local, 0.5s scan and 1.5s pose. Plan is refreshed
before expiry where the native planner and observed action states permit.
Costmap data are raw Nav2 cost values; >=253, unknown and map bounds are
treated as blocked. Distances are capped at 0.5 m; path segments are sampled
at <=0.025 m with a 0.0125 m conservative subtraction, including path start.
Local odom costmap origins are transformed into map, and LiDAR points use
source-stamped TF. Raw scans may not observe all obstacles. No final-heading
swept footprint, braking distance or sensor-blind-zone guarantee is made.
The 0.21m clearance and 0.10m endpoint criteria are retained as provisional
research filters rather than safe motion thresholds. Conservative double
counting of inflated regions and local map coverage can cause false holds.

AMCL and TF agreement plus covariance is internal localization consistency
only; it does not establish independent absolute robot pose. Stationary AMCL
pose can expire when it is not being updated, which correctly produces hold.
An aborted ComputePathToPose is not classified as NO_PATH without more
specific native evidence. Every assessment logs the normalized geometry,
timestamps, plan identity and state/reason for review; source provenance is
not independently authenticated.

## Physical comparison after the separate safety gate

E1: original native action only.
E2: simple retry of original full mission (advisory; no execution implemented).
E3: native terminal failure, checkpoint, fresh accessibility assessment,
    exact unfinished suffix recommendation.
E4: reserved for real memory retrieval; explicitly HOLD until verified physical
    admission/retrieval is implemented. Synthetic memory is not reused live.

Match starts, obstacle geometry and clearance event, time budget and native
parameters. Record independently confirmed waypoint visitation, actual
mission success, time, repeated visits and interventions. If a person clears
an obstacle, document that intervention equally for compared conditions.
A route recommendation or candidate record is not hardware recovery evidence.
F01 crash recovery remains separate. Physical stop/watchdog, action authority,
actual ROS integration and genuine physical memory reuse remain pending.
