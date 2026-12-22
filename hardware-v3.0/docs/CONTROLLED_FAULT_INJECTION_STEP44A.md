# ML-CARP V3.0 — Step 44A: controlled telemetry-copy injection

## Research question

Can the previously validated detector open and resolve a target warning during a known, controlled telemetry perturbation while an identical unmodified live observation stream does not open the same target warning?

This is **software fault injection into a copy of real hardware telemetry**, not physical failure injection or proof of autonomous robot repair. No network settings, USB devices, sensors, ROS nodes, firmware or motion controllers are changed. All robot requests are read-only GETs to the existing observation adapter. Both detectors are local, independent of the display and newly initialized per trial. Do not use joystick or autonomous movement during this experiment. Stationary localization checks are intentionally disabled in this targeted suite, as they were already observed under normal hardware conditions and would confound the target tests.

## Design

| Scenario | Target | Injected change | Planned duration | Expected result |
|---|---|---|---|---|
| camera_missing | F01:camera | Remove camera entry from the copied telemetry | 8 s | Open then resolve |
| camera_stale | F02:camera | Mark copied camera status stale and simulated age above configured limit | 8 s | Open then resolve |
| lidar_quality | F05:lidar_validity | Reduce copied valid_percent summary metric from live value to 50% with default configuration (threshold minus 30 percentage points) | 8 s | Open then resolve |
| connection_mask | F12:connection | Withhold the successfully collected response from the injected detector only | 8 s | Open then resolve |
| brief_camera_stale | F02:camera | Identical stale perturbation, below 2 s persistence threshold | 0.8 s | No opened warning |

One trial uses 10 seconds baseline, the controlled fault interval, then 8 seconds of restored unmodified input (default configuration). At each observation, the *control* sees the original sample, and the *injected* detector sees either the original sample or a modified copy. Both receive the same timestamp and unchanged thresholds. The injector never modifies the original object. The actual fault interval begins with the first perturbed sample and ends with the first restored sample. Detection and resolution latency are measured relative to these sampled transitions, not wall-clock requests or physical failure inception.

A positive target passes when it opens exactly once during injection and resolves exactly once after removal with the same event ID. A negative target passes when there is no target warning. The control must not open the target warning. Real HTTP errors, adapter restart, repeated adapter uptime, excessive sample gaps, missing phases or missing target evaluation make a trial inconclusive rather than a pass. Non-target opened warnings are retained for both arms and any additional non-target rule IDs are reported; the pass criterion is specifically the target lifecycle, not a claim of perfect specificity.

The brief test is an explicit negative control for temporal persistence. F12 connection_mask does not disconnect the robot from Wi-Fi; it is a test of the software detector's behavior when a received response is withheld locally. F05 changes a summary field rather than physically occluding the LiDAR or corrupting scan points.

## Installation and pilot

Extract package into hardware-v3.0. Files are new; no existing detector or dashboard changes. From hardware-v3.0:

```powershell
py -3.12 -m unittest discover -s tests -p "test_fault_injection.py" -v
py -3.12 -m experiments.run_fault_injection --robot 192.168.68.103 --repeats 1
```

Expect 10 standalone tests before the pilot (38 total if all previous 28 tests are installed). Keep the observation adapter running, stop the existing failure service to avoid duplicate detector polling, and optionally close the dashboard browser tab during the pilot to reduce load. Normal dashboard output is never replaced by injected observations. The five default trials take about two minutes. Once pilot results are reviewed, a repeated suite can use --repeats 3. An individual scenario can be repeated with --scenario camera_stale, for example.

## Evidence

A new unique runtime/fault_injection/step44a_<timestamp>_<id> run directory contains:

- manifest.json: protocol, source endpoint, exact threshold configuration and SHA-256 hashes of detector/config.
- summary.json: aggregate counts, planned/completed trials, evaluable trial denominators, explicit limitations and trial results.
- results.csv: compact target lifecycle and latency table.
- Each trial's observations.jsonl: original and perturbed target evidence, actual timestamps and phases, real HTTP request outcome, without images or raw scan arrays.
- Each trial's events.jsonl: all lifecycle events for both arms.
- Each trial's result.json: target evaluation coverage, event counts, latency, non-target warnings and invalidation reasons.

If stopped by Ctrl+C, partial trial logs remain and the incomplete trial is excluded from completed counts. An exception marks the suite aborted. An input perturbation being removed is not an autonomous recovery action.

## Validation scope

Synthetic unit tests validate each positive lifecycle, negative control, source immutability, matched control confounds, failed live requests, duplicate uptime, incomplete trials, non-target reporting, denominator logic, and the complete pilot CLI/report workflow using a mocked clock and source. Actual MentorPi pilot and further controlled physical experiments are pending. This small pilot does not estimate population-level detection accuracy, false positive rate, or physical recovery effectiveness.
