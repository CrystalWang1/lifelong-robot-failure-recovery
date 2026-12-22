# ML-CARP V3.0 — Step 46: supervised recovery coordination

## Scope
Four earlier operator-supervised physical camera recovery trials were reported verified. This step connects the existing deterministic failure detector to the existing REACQUIRE_CAMERA skill v0.1.0 using a fixed, single-skill registry. It does not change the detector, thresholds, camera skill, ROS launch files, or simulation archive. No motion interface, autonomous navigation, LLM invocation, online model retraining, autonomous skill execution, or generalized recovery is provided.

## Install (Windows PowerShell)
Extract the ZIP into hardware-v3.0, keeping all prior files. Run:
    py -3.12 -m unittest discover -s tests -p "test_*.py" -v

Expected 70 passing tests with all prior packages present (52 earlier and 18 new). Copy the new coordinator and registry plus the unchanged detector/thresholds:
    ssh pi@192.168.68.103 "mkdir -p /home/pi/docker/tmp/mlcarp_v3/detection /home/pi/docker/tmp/mlcarp_v3/config /home/pi/docker/tmp/mlcarp_v3/recovery"
    scp .\detection\failure_detector.py pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/detection/
    scp .\config\failure_thresholds.json pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/config/
    scp .\recovery\hardware_coordinator.py .\recovery\coordinator_registry.json pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/recovery/

The previously deployed recovery/camera_recovery.py must remain present.

## Read-only smoke test (ROS2 container)
Keep the unified observation adapter on port 8082 running. No other camera interruption or recovery program may run concurrently. Disable movement behaviors and keep the robot stationary and secured; the operator must supervise the experiment. No code checks physical security.
    cd /home/ubuntu/shared/mlcarp_v3
    python3 -m recovery.hardware_coordinator --mode observe --seconds 20

Observe never sends a ROS service call. A successful smoke test should report observation_complete, no motion commands, no experience, and no active warnings. It can report candidate information if the exact supported warnings are active, but that is not authorization to execute. Stationary-only localization warnings are deliberately not evaluated during this narrow camera test; this does not resolve the known heading drift. All other configured rules run unchanged.

## One controlled physical trial
Only proceed after checking the read-only smoke test and live camera. Keep the operator at the robot and do not run other camera commands during the trial:
    python3 -m recovery.hardware_coordinator --mode trial --confirm-stationary --authorize-camera-recovery

The two flags explicitly authorize a single experimental pause plus the camera-only recovery or a safety restoration attempt. The coordinator proves healthy baseline, intentionally pauses capture, waits for original F02:camera and F02:camera_jpeg events, records their IDs, selects the fixed skill, then invokes the existing recover mode. Immediately before the skill's resume command it rechecks the same active events. Require the skill's independent two-second stale and healthy verification, fresh JPEG, observed ROS response, and detector resolution of both original event IDs without unrelated warning events. No fallback is credited as a successful recovery. Detector and skill read from the same adapter, so their checks are separate software paths, not independent hardware sensors. Real transport interruption, duplicate/restarted adapter data or gaps make the trial inconclusive rather than creating a memory record. Observe and trial use local adapter address 127.0.0.1.

## Evidence
Each run has its own coordinator_evidence/step46_<mode>_<unique id> directory. events.jsonl contains camera/skill actions, detector samples, coverage and lifecycle events; summary.json includes exact event IDs, skill results, warnings, stream integrity and final decision. verified_experience.json is created only after a fully verified trial; it is a candidate supervised controlled-fault episodic record and is explicitly not authorized for autonomous reuse. The registry's historical trial count is user-reported, not computed on robot. Code and configuration SHA256 hashes are recorded in session_start. Camera pixel content or navigation/localization accuracy is not validated.

If the trial blocks after attempting to pause capture, a separate bounded safety fallback attempts resume and probes restoration. If the camera remains stale, manually restore using the existing verified service from the ROS2 container:
    timeout 10s ros2 service call /set_capture std_srvs/srv/SetBool "{data: true}"
The fallback cannot guarantee restoration on ROS/service failure, power loss, an abrupt process kill, or network failure. Never let an interrupted camera supervise navigation.

## Software validation
18 new Python tests, including a virtual-time integration using the real detector and real camera skill with simulated transport, and all 52 prior regression tests passed. Hardware verification of this coordinator remains pending. No real robot calls were performed by the package build/tests.
