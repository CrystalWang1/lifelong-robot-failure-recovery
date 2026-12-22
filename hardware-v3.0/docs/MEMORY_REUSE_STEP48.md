# Step 48 — Supervised verified-memory retrieval and physical reuse

The preceding Step 47 audit reported one active verified experience and
idempotent duplicate handling. This step exports the bounded active memory
from Windows and checks each exported reference against the original
Step 46 evidence archive still on MentorPi before any controlled fault.

This is an exact-signature retrieval pilot for one allowlisted camera skill.
The existing Step 46 detector and fixed safety allowlist are unchanged.
Its proposed recovery skill is not dispatched until a compatible prior
memory has been retrieved, with a distinct live detector session and event
IDs. The most recently ingested matching active record wins. The prior
latency is informational and is not used to choose an action. The existing
guarded recovery skill checks the active events again before resuming capture.

## Installation and Windows-side export
Extract into hardware-v3.0. Keep all previous code and the actual runtime
SQLite repository and archived evidence.

    py -3.12 -m unittest discover -s tests -p "test_*.py" -v

Expected 105 passing tests: 87 existing and 18 new. Synthetic software tests,
including real detector and camera skill logic with virtual-time transport,
not additional hardware runs.

    py -3.12 -m experience_memory.retrieval export --output .\runtime\experience_memory\step48_memory_snapshot.json

This runs a read-only SQLite transaction and full Step 47 audit, exports
only active evidence references and byte hashes, and refuses an existing
output file. For another export select a fresh name. The manifest is not
a permission token, does not embed ROS commands, and does not change the
repository.

    ssh pi@192.168.68.103 "mkdir -p /home/pi/docker/tmp/mlcarp_v3/experience_memory /home/pi/docker/tmp/mlcarp_v3/recovery"
    scp .\experience_memory\repository.py .\experience_memory\retrieval.py .\runtime\experience_memory\step48_memory_snapshot.json pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/experience_memory/
    scp .\recovery\memory_reuse_trial.py pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/recovery/

The previous Step 46 deployment must remain intact, including the original
coordinator_evidence trial directories. Manifest source hashes are checked
against original local bytes; all four deployed code/threshold/registry
hashes and the Step 46 coordinator hash must match. Compare the manifest
SHA-256 printed during export with the robot probe. This is local consistency
and integrity, not cryptographic hardware authentication.

## Read-only probe (Ubuntu ROS2 container)
    cd /home/ubuntu/shared/mlcarp_v3
    python3 -m recovery.memory_reuse_trial --mode probe --manifest experience_memory/step48_memory_snapshot.json

Expected memory_preflight_verified with one active entry and the original
experience ID. Probe only verifies files and compatibility, does not send
camera commands, and does not test the live sensor stream.

## One physical trial
Keep Terminal 6 observation adapter running. Operator physically secures
the stationary robot, disables movement behaviors and stays at the robot.
No other camera pause/resume or recovery scripts should run. Then:

    python3 -m recovery.memory_reuse_trial --mode trial --manifest experience_memory/step48_memory_snapshot.json --confirm-stationary --authorize-camera-recovery

This uses Step 46 healthy baseline and deliberately pauses camera capture.
The same detector detects two NEW camera warnings; the wrapper performs
exact memory retrieval before dispatching the unchanged skill, which
rechecks stale evidence and resumes capture. Both skill verification
and exact independent detector event resolution must succeed.
Any restoration fallback due to failure is separate and never credited as reuse.

Expected: RESULT: verified | memory reuse verified: True

Logs are stored in memory_reuse_evidence/step46_reuse_<timestamp>_<id>
(the directory naming helper is reused from Step 46). summary.json includes
the retrieved experience ID, source session, distinct live events, original
latency and live skill result. verified_reuse.json is only created after
full resolution. This is intentionally a distinct record type, not admitted
to Step 47, which still accepts only original Step 46 experiments. Reuse
admission and repeated-trial comparison are later work.

No autonomous navigation, motion, online model update or broad skill discovery
is claimed. Matching one previously validated skill against a recurrent
controlled fault does not establish superiority over the fixed recovery policy.
The next experiment should compare controls and broader repeated evidence.

If a controlled trial fails after pause, the Step 46 safety fallback attempts
resume and a probe. If restoration is not observed, the operator can manually
resume the known service through the ROS2 container:

    timeout 10s ros2 service call /set_capture std_srvs/srv/SetBool "{data: true}"

The operator should verify camera data are fresh before any further experiment.
