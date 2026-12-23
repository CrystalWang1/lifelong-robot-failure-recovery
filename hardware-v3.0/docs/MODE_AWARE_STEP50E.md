# Step 50B.5E: passive mode-aware safety observation, Phase 1
Additive package; no existing files replaced. Install under hardware-v3.0. Requires Phase 2B native recovery source already installed. Existing live safety monitor and offline motion supervisor are deliberately unchanged.

## Design and source evidence
MentorPi joystick reads /dev/input/js0 via pygame directly; Joy topics are not authoritative in the observed graph. Native applications offer enter/exit/set_running/heartbeat services; service existence is not task-state evidence. Do not call these services from the observer. Four command routes, including a direct hand_gesture motor route, must be observed. Native odom_publisher is a command processor, not independent measured wheel feedback. The installed callback dispatch does not provide reliable sender metadata, so command receipts remain unattributed even on a route with one discovered publisher. Native graph capabilities are obtained from the Phase 2B scan function, not from action lifecycle events; recovery remains UNKNOWN here.

Expected topology is not evidence of safe execution. The profile's expected publisher names and receiver names come from the supplied graph, not cryptographically authenticated identities. Duplicate GIDs/names, unexpected publisher, or unexpected receiver results prevent a stable expected topology. Startup, stale graph, missing endpoint, or unknown identity prevent stability. Other subscribers (including concurrent observers other than this node) may change topology; unexpected receivers are deliberately conservative. Graph discovery is not atomic. Activity samples carry local callback receipt times, not source timestamps. Volatile best-effort subscriptions can miss messages; silence and zero receipts never establish idle, safe stop, or absence of control. A nonzero velocity and motor receipt may be the same native command path; they are not automatically a conflict. Multiple velocity routes are ambiguous, not proof of simultaneous physical control. No joystick/app/native execution authority is inferred. Activity accepted only during stable graph epoch; raw receipt categories and acceptance remain recorded even when graph is not stable. Evidence capacity overflow aborts instead of silently truncating. No actuator publisher, service client, action client, hardware device access or factory script modification is present.

## Installation and validation (Windows)
Extract from ZIP into hardware-v3.0 (no overwrite required; use a new path if any name exists).
Run `py -3.12 -m unittest discover -s tests -p "test_mode_aware_policy.py" -v`.
Run `py -3.12 -m unittest discover -s tests -v` (expected existing 276 plus 31 = 307; verify locally).
Run `py -3.12 -m safety.mode_aware_observer --help`.

Transfer only safety/mode_aware_policy.py, safety/mode_aware_observer.py, safety/verify_mode_aware.py and config/native_control_profiles_v1.json to the existing mlcarp_v3 tree. No factory files or services should be changed.

## Robot passive pilot (Ubuntu)
Use current normal ROS environment (domain 0, localhost only 0). Do not change factory startup or send commands. Use a fresh output directory:
`python3 -m safety.mode_aware_observer --duration 60 --output mode_aware_evidence/step50e_passive_01`

`python3 -m safety.verify_mode_aware --run mode_aware_evidence/step50e_passive_01 --output mode_aware_evidence/step50e_passive_01/audit.json`

A successful evidence replay checks recorded input/output consistency and file hashes, not hardware authenticity, completeness of DDS capture, or physical safety. Separate stable_graph_observed flag distinguishes a completed pilot without stable graph. No physical motion, no recovery dispatch, no control-authority transfer, no claim of safety certification. ROS runtime pilot is still pending on MentorPi.
