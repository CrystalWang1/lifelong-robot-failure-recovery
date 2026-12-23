# Step 50B.5D.6B.4 — native recovery observation, Phase 2B

## Scope
ML-CARP is a robot recovery operating layer, not a replacement robot operating
system. Correct incorrect configuration, preserve what works, augment what is
missing. This package adds version-3 files only. Do not remove Phase 1 or Phase
2A, alter vendor startup, disable WonderPi or joystick, or activate navigation
for this phase. It does not add recovery dispatch, motion publishing, action
clients, service calls, parameter updates, launch or process management.

## Design
- Configurable profiles select required infrastructure, application presence,
  navigation infrastructure, action names/types, BT topic and timing windows.
  The MentorPi profile matches the observed configuration. For another topology
  create a separate profile; absence is only relative to the configured
  navigation scope. Do not change thresholds to force a healthy result.
- Graph snapshots require one instance of each required node, exact configured
  action type, a unique server, exactly one status and one feedback publisher
  with expected type, owning node and nonzero GIDs. The graph must remain
  identical across at least five observations and five seconds by default.
  Discovery loss, graph changes, unhealthy graph, or a gap over two seconds
  reset the entire observation epoch and subscriptions. Late old-epoch
  callbacks are ignored. Graph identity is not authenticated per-message
  identity; ROS Humble callback dispatch on this installation does not expose
  publisher identity. Polling cannot exclude changes between snapshots.
- A separate goal tracker for each configured action handles accepted,
  executing, canceling, terminal and conflicting status evidence. A retained
  terminal without an observed active predecessor is not a terminal outcome.
  Fresh matching feedback supports long execution even without periodic
  status updates. First recovery count is a baseline; later increments are
  evidence of reported attempts, not proof of successful native recovery.
  A repeated terminal snapshot never refreshes its first local monotonic
  receipt timestamp. Terminal outcomes expire after the configured window.
  The timestamps describe observer receipt, not actual server transition time.
  A new goal supersedes the previous goal view; the JSONL retains prior
  sampled views, not a guaranteed complete action event journal.
- BehaviorTreeLog is optional and only subscribed with a single discoverable
  typed endpoint. Its recent node transitions and original event timestamps
  are supplementary evidence, not goal-attributed proof (the message has no
  goal UUID). Up to 50 latest events per callback are retained; no inference
  of successful recovery or attribution to a particular action is made.
- Aggregation is intentionally conservative: if any configured action is
  unknown, or more than one has non-inactive evidence, aggregate is
  NATIVE_UNKNOWN. One executing or fresh terminal action with all others
  explicitly inactive can yield that state. Unconfigured recognized
  navigation actions, graph ambiguity or instability block aggregate.
  An idle graph with no configured actions or navigation remnants can
  produce NATIVE_INACTIVE; this means configured navigation not discovered,
  not proof that the physical robot is stationary. For a present action,
  a fresh explicit empty status is required to infer inactivity; an action
  with no messages or an expired terminal is UNKNOWN. Historical terminal
  snapshots alone do not show current inactivity or failure.
- Every output explicitly denies intervention, motion, autonomous execution,
  native failure/recovery confirmation and recovery eligibility review.
  Native application task state stays UNKNOWN even if app nodes are present.

## Validation and deployment
Offline Python standard-library unit tests use synthetic statuses and mock graph
endpoints; no ROS installation or robot is needed. The initial 192-test full
regression count was reported on the user's Windows repository; it was not
fully available in the packaging workspace. No existing paths are overwritten.
Run the entire Windows suite after installing (expected 251 tests if no other
changes). Live ROS behavior is not validated by this ZIP; a separate controlled
read-only compatibility run is the next gate.

From hardware-v3.0 on Windows:
    py -3.12 -m unittest discover -s tests -p "test_native*.py" -v
    py -3.12 -m unittest discover -s tests -v
    py -3.12 -m recovery.native_recovery_observer_v3 --help

Only after successful local tests, copy the three new recovery modules and new
profile JSON to the existing shared ML-CARP directory. Inside the existing
ROS-sourced container shell, a passive observation invocation is:
    cd /home/ubuntu/shared/mlcarp_v3
    python3 -m recovery.native_recovery_observer_v3 --duration 60 --output native_recovery_evidence/phase2b_passive_01
Use a fresh output path. No test goal needs to be sent. Keep the native service
running and preserve the existing factory startup. Independent physical stop,
motor feedback, watchdog, localization and motion readiness remain unverified.

Packaging validation: Python 3.12.16, 59 new tests, 80 tests including the
21 original Phase 1/2A tests, and 198 tests including the available 118-test
Step 49 snapshot plus Phase 1/2A and Phase 2B. All passed. The complete
192-test baseline also includes later safety work not reconstructed here;
the 198-test result is not a substitute for the Windows 251-test run.
