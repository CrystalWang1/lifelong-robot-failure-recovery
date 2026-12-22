# ML-CARP V3.0 — Step 45.2: REACQUIRE_CAMERA

Operator-supervised, narrowly scoped camera recovery. The actual recovery action is always a fixed invocation of ROS2 /set_capture with data=true. The code provides no motion interfaces or arbitrary shell command feature.

## Evidence and scope
The previous manual pilot showed both F02:camera and F02:camera_jpeg open at 26.39 seconds and resolve at 34.53 seconds after operator-initiated camera interruption and resumption. The observed warning duration was 8.14 seconds; no command timestamp was recorded in the detector clock in that pilot. The reported ROS2 flag was false even though the message indicated stopping/starting capture and the observed data subsequently recovered.

This standalone software implementation is a candidate skill: synthetic regression tests passed, live software execution pending. Do not register it as eligible for autonomous execution or learned recovery memory until controlled repetitions are validated. This is not navigation validation.

## Modes
- probe: read-only; checks initially healthy fresh RGB and JPEG data, advancing counters over two seconds, and actual JPEG HTTP response.
- recover: requires explicit --confirm-stationary; does not interrupt capture; no command sent unless both camera channels are confirmed stale with stable counters over two seconds.
- trial: requires explicit --confirm-stationary; validates healthy initial camera first, pauses capture via the known ROS2 service, verifies actual stale data, then invokes the resume action and verifies restoration. The pause is controlled fault injection, not the recovery skill. A trial-only fallback attempts resume if the procedure fails or the operator interrupts after pause; fallback is never counted as skill success.

Verification requires observation-only schema 2, advancing adapter uptime, fresh receiving RGB and JPEG telemetry (maximum age 1 second), new frame/encoding counts, two seconds of sustained healthy evidence and no new JPEG errors relative to stale precondition. Finally, the program obtains a current JPEG from /camera.jpg and checks MIME type, frame age/sequence headers and JPEG start/end markers. This confirms transport and basic JPEG structure, not pixel semantics or calibration. Adapter restart or counter reset invalidates temporal evidence; duplicate/stale samples interrupt persistence. Actual frame frequency is logged but not a recovery acceptance threshold because this skill addresses freshness, not F03 rate degradation.

The command response is separately recorded. A success=False flag is not sufficient evidence of failure if the observed expected response is received and independent verification passes; conversely, a positive flag is not sufficient evidence of successful recovery. If frames are restored but the action response is unconfirmed, status is restored_action_unconfirmed, not verified.

## Install on Windows
Extract this ZIP into hardware-v3.0. Test with:

    py -3.12 -m unittest discover -s tests -p "test_*.py" -v

Expected 52 tests (38 earlier and 14 new) if all earlier packages remain installed.

Copy only the necessary script and manifest into the shared mounted directory:

    ssh pi@192.168.68.103 "mkdir -p /home/pi/docker/tmp/mlcarp_v3/recovery"
    scp .\recovery\camera_recovery.py .\recovery\camera_skill_manifest.json pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/recovery/

## Use in the Ubuntu ROS2 container
Ensure the known ROS environment is sourced and the unified observation adapter is running. Confirm platform is stationary and secured, movement behaviors inactive, with operator at robot. Probe:

    python3 /home/ubuntu/shared/mlcarp_v3/recovery/camera_recovery.py --mode probe

If probe cannot reach localhost because of network setup, retry with --robot-ip 192.168.68.103 (same trusted adapter). Do not proceed until the probe reports healthy.

Run one deliberate real camera pause/resume trial:

    python3 /home/ubuntu/shared/mlcarp_v3/recovery/camera_recovery.py --mode trial --confirm-stationary

If needed append the same --robot-ip used in the probe. The program never sends any motion command; the confirmation is an operator declaration, not a physical safety certification. If capture remains interrupted, manually resume the verified service:

    timeout 10s ros2 service call /set_capture std_srvs/srv/SetBool "{data: true}"

Do not proceed to additional trials until the initial status and camera data have been reviewed. Run the Windows standalone failure monitor simultaneously WITHOUT --stationary if desired to independently record F02 transitions.

## Evidence
Each run writes JSONL events and a JSON summary under /home/ubuntu/shared/mlcarp_v3/recovery_evidence/<unique run>/ . Each event records UTC and monotonic run-relative time. The summary includes actual pause/resume request/response timestamps, service output, stale precondition, postcondition and measured latency from resume request to fully verified fresh evidence, including service and verification time. Probe is read-only. The program does not write to the simulation V2.3.1 archive or existing V3.0 detector, dashboard or thresholds.

No external Python package needed; the deployment requires the installed ROS2 ros2 CLI and current observation adapter. Timeouts bound every HTTP/ROS request and verification phase, but if the Python process is forcibly killed or communication fails, the operator may need to restore capture manually. Camera-only operation is not automatic safety enforcement.

## Tests
14 standalone Python tests with mocked telemetry, clock and ROS2 subprocess; all 52 regression tests (when previous modules are included) passed in the build workspace. Actual ROS2 command and hardware validation of the newly implemented skill remain pending.
