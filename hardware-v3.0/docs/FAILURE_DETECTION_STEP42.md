# ML-CARP V3.0 — Step 42.2: physical failure detection

This is a **read-only prototype detector**, not the validated recovery controller. It uses deterministic temporal checks independent of the browser dashboard. The observation adapter must already be running on port 8082 with schema version 2. Python 3.12 and its standard library are sufficient on Windows. It does not install anything on MentorPi or publish ROS commands.

## Run validation

From the hardware-v3.0 directory, use Windows PowerShell:

```powershell
py -3.12 -m unittest discover -s tests -p "test_failure_detector.py" -v
py -3.12 tests\replay_experiment.py ".\evidence\hardware_setup\dashboard_load_performance.csv" --stationary
```

Only use --stationary for a verified stationary experiment. For live validation, physically secure the robot against any motion, keep it on a stable level surface, and make sure no app, joystick, or autonomous motion test is active. Do not enable automatic recovery or send motor commands.

```powershell
py -3.12 -m detection.failure_monitor --robot 192.168.68.103 --stationary --seconds 130
```

Without --stationary, heading, IMU steady-state, and stationary acceleration checks are not evaluated. Live --stationary also checks fresh raw odometry velocities, but these alone cannot establish physical stationarity. Leave movement tests to a separate validated phase. Ctrl+C stops the monitor; each run saves events.jsonl and summary.json in a unique runtime/failure_detection subdirectory. The runtime files are ignored in Git; copy reviewed experimental evidence into evidence/failure_detection only after validating it.

## Detection categories and initial thresholds

| ID | Condition | Persistence |
|---|---|---|
| F01 | Required stream absent or explicitly waiting | 3 s after 5 s startup grace |
| F02 | Stream stale (per-stream age threshold or stale status) | 2 s after grace |
| F03 | Observed stream rate below per-stream threshold | 5 s after grace |
| F04 | JPEG encoding error counter increases | immediate after initial counter baseline |
| F05 | LiDAR valid measurements below 80% | 3 s |
| F06 | Stationary filtered heading drifts more than 1 deg/min in a rolling 60 s or slightly longer sampled window | 3 s once window is available |
| F07 | Stationary filtered heading jumps more than 15 degrees between consecutive valid samples | immediate |
| F08 | Relative change of filtered heading differs from raw heading by more than 5 degrees | 3 s |
| F09 | Stationary experiment but filter reports not steady | 10 s |
| F10 | CPU above 85% or memory above 80% | 10 s |
| F11 | Stationary acceleration magnitude differs from 9.80665 m/s² by more than 0.2 m/s² | 5 s |
| F12 | Three consecutive failed telemetry requests/schema checks | 3 requests |

Thresholds are engineering starting points, not validated hardware specifications. F03 rate recovery requires 105% of trigger; F05 recovery requires at least 85% valid; F06 <=0.7 deg/min; F08 <=3 deg; F10 <=80% CPU / 75% memory; F11 <=0.15 m/s² deviation. Resolving an open event requires 2 s of continuous good evidence. Missing/unknown samples break persistence without falsely resolving events. Gaps over 3 s interrupt temporal tracking, and adapter restart interrupts open sensor events instead of marking them resolved. Repeated adapter uptime breaks temporal tracking. Every opened event has a stable event ID, resolution or interruption is logged only when supported, and open events at the end remain open in the summary. All categories are diagnostic warnings, not classifications of physical root cause or permission to move.

## Evidence and scientific interpretation

The CSV replay uses actual timestamp order and available columns; unsupported fields remain unknown. Aggregate Receiving=9 does not establish each individual stream's status or age. Only JPEG_Age allows a per-stream freshness check. Replay cannot evaluate HTTP failure or verify physical stationarity; that context must be declared by the experimenter. The replay never fabricates missing sensor data. Coverage counters distinguish evaluated samples from unknown ones, and the summary preserves actual configuration, input path and duration.

Given the supplied 124-second stationary dashboard experiment summary, F06 (heading drift), F09 (steady state), and F11 (acceleration deviation) are reasonable expected signals; F08 depends on the actual RawYaw sequence. Those are hypotheses for replay, not reported results. Real CSV and hardware validation are pending. A stationary drift flag does not prove which IMU or filter component caused it. Similarly, a lidar validity flag is not necessarily a hardware failure. No detector result should be used for autonomous actuation before independent safety validation.

## Scope

This package contains only new detector, logger, configuration, tests, and documentation. It does not replace observation_adapter.py, dashboard_server.py, index.html, firmware, sensor drivers, or simulation V2.3.1. The dashboard can continue running while independent monitor polling takes place. Measure system load again before increasing polling frequency. No external dependencies and no LLM calls are used. No motion API is exposed.
