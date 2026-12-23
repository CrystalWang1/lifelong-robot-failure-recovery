# ML-CARP Hardware V3.0
## Motion Safety and Live Observation Milestone

Milestone: Steps 50B.3 through 50B.4D
Date: 2026-12-22 (US Central Time)
Platform: Hiwonder MentorPi M1
Status: Observation-only validation completed

## 1. Objectives

- Extend the offline motion safety supervisor.
- Evaluate independent sensor freshness and health checks.
- Monitor native ROS2 command routing.
- Verify independent observation during camera recovery.
- Validate conservative initialization after monitor restart.
- Preserve experimental evidence and regression results.

## 2. Offline Motion Safety Validation

The extended supervisor implements independent health timestamps,
command expiration, heartbeat expiration, acceleration limits,
fault-specific stop latching, and explicit reauthorization.

Results:

- 14 scenarios with three repetitions each.
- 42 of 42 simulated trials passed.
- Mean command expiration response: 216.3 ms.
- Mean heartbeat expiration response: 466.3 ms.
- Mean LiDAR freshness expiration response: 466.3 ms.
- Physical motion interface disabled.

These results use simulated time and synthetic inputs.
They do not establish physical braking performance.

## 3. Live Safety Monitoring

The independent ROS2 safety monitor evaluates sensor freshness,
LiDAR quality, localization status, graph stability, publisher
routing, EKF diagnostics, and observed motor command activity.

Completed experiments:

| Experiment | Duration (s) | Observations | Telemetry errors |
|---|---:|---:|---:|
| Successful pilot | 30 | 144 | 0 |
| Stationary baseline | 120 | 575 | 0 |
| Extended stability | 300 | 1437 | 0 |
| Controlled camera interruption | 90 | 431 | 0 |
| Restart trial 1 | 30 | 144 | 0 |
| Restart trial 2 | 30 | 144 | 0 |
| Restart trial 3 | 30 | 144 | 0 |
| Total | 630 | 3019 | 0 |

All 3019 observations retained disabled motion authorization.

LiDAR and odometry freshness checks passed in all completed
observations.

Two interrupted development pilots are retained in the archive.
They are excluded from the completed experiment totals.

## 4. Camera Freshness and Recovery

The completed experiments recorded 15 naturally occurring
transient camera freshness violations and one deliberately
introduced camera interruption.

The transient episodes resolved spontaneously.

Controlled interruption results:

- Independent monitor failure detection: 20.725031 s.
- Independent monitor freshness restoration: 25.124563 s.
- Observed failure interval: 4.399532 s.
- Consecutive failed observations: 21.
- Recovery verification latency: 4.245655 s.
- Recovery skill: REACQUIRE_CAMERA v0.1.0.
- Recovery verified: true.
- Fallback attempted: false.
- Final JPEG verification: true.
- Experience memory updates: none.

The independent monitor and recovery verifier use different
freshness thresholds and verification requirements.

The monitor uses a 500 ms freshness threshold. The camera
recovery verifier uses a one-second threshold and a sustained
two-second verification window.

This separation supports conservative safety observation
without treating every transient freshness violation as a
persistent failure requiring recovery.

## 5. Monitor Restart Validation

Three independent 30-second process restart trials passed.

| Measurement | Mean (s) | Sample SD (s) |
|---|---:|---:|
| Graph stabilization | 6.490375 | 0.549402 |
| EKF error detection | 1.767178 | 1.772115 |
| Controller routing violation | 1.075996 | 0.005832 |
| Motor routing violation | 2.459311 | 0.602737 |
| Localization status detection | 0.029723 | 0.004644 |

All three instances initialized graph stability as UNKNOWN,
independently established graph stability, and rediscovered
the existing routing and diagnostic problems.

These were clean process restarts, not crash recovery tests.

## 6. Software Regression

- Total tests: 171.
- Passed: 171.
- Failures: 0.
- Execution time: 24.120 seconds.
- Process exit code: 0.

The test suite includes previous failure detection, recovery,
verified memory, memory reuse, motion safety, and diagnostic
normalization tests.

## 7. Evidence Integrity

The live hardware archive contains 26 original evidence files
and one SHA256 manifest.

Original evidence size: 21675838 bytes.

All 26 files passed SHA256 and file-size verification after
transfer from the Raspberry Pi to the Windows research PC.

The archive includes successful experiments and interrupted
development pilots.

Hashes establish byte-level consistency, not independently
authenticated hardware provenance.

## 8. Current Limitations

- The safety monitor remains observation-only.
- No physical motion authorization is implemented.
- Physical motor stopping has not been validated.
- Hardware watchdog behavior remains unverified.
- Independent physical wheel-motion feedback is unavailable.
- Native ROS2 command routing is not yet exclusive.
- Localization reliability remains unvalidated.
- EKF diagnostic errors remain unresolved.
- Camera freshness interruptions require further investigation.
- The controlled interruption interval is an observed monitor
  interval, not an exact physical interruption duration.
- The monitor and recovery clocks have not been precisely aligned.
- Clean restart validation does not establish crash recovery.
- Passing software tests does not constitute safety certification.

## 9. Next Development Steps

1. Separate research ROS2 launch configuration.
2. Establish exclusive motion command routing.
3. Verify independent physical stopping and watchdog behavior.
4. Conduct supervised elevated-wheel tests.
5. Calibrate IMU and localization.
6. Validate controlled physical navigation.
7. Extend physical mission failure recovery.

Physical motion must remain disabled until the applicable
hardware safety prerequisites have been verified.
