# Step 50B.5E Phase 2A — streamlined synthetic command observation

Purpose: establish actual ROS2 command callback/graph behavior for the MentorPi proof of concept. Not a production recovery system, not authority transfer or physical safety validation.

Prerequisites: hardware-v3.0 checkpoint 0901cfe and the already-created experiments/mode_aware_contract.py. The package adds exactly three experiment files, one test file and this document. It does not replace Phase 1 assets.

## Offline validation on Windows

Extract ZIP into a temporary directory, check every destination is new, then copy the files into hardware-v3.0 preserving relative paths. Do not replace existing source. From hardware-v3.0:

    py -3.12 -c "from experiments.mode_aware_contract import check_pins; check_pins(); print('Baseline integrity: PASS')"
    py -3.12 -m unittest discover -s tests -p "test_mode_aware_synthetic.py" -v
    py -3.12 -m unittest discover -s tests -v

Expected: 12 additional tests and 319 total, assuming the original 307-test baseline. These offline tests use deliberately fabricated inputs; they do not validate ROS2 delivery.

## Runtime prerequisites and constraints

The native MentorPi Docker container mounts /dev. NEVER run this fixture in that container, on the host, or with the vendor container's mounts. Use a separate fresh Docker container, no host devices, no host network/IPC, no host control sockets, no privileges, read-only root filesystem and separate writable evidence directory. Set ROS_DOMAIN_ID=74, ROS_LOCALHOST_ONLY=1, RMW_IMPLEMENTATION=rmw_fastrtps_cpp. All wire names use /mlcarp_s50e; factory command topics are rejected by the contract. The synthetic fixture deliberately uses nonzero and invalid command messages, but only on the namespaced test routes. It does not connect any actuators or load drivers. The runtime checks loopback-only network, read-only root, zero effective capabilities, no-new-privileges, common device paths, lack of a Docker socket, and an allowlisted graph. These are additional safeguards, not a safety certification.

First check whether the existing local image already contains the message packages, without starting any vendor processes. On the Raspberry Pi host:

    docker run --rm --network none --ipc private --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,nosuid,nodev --env HOME=/tmp --entrypoint /bin/bash ros:humble -c 'source /opt/ros/humble/setup.bash && python3 -c "import rclpy; from geometry_msgs.msg import Twist; from ros_robot_controller_msgs.msg import MotorsState, MotorState; print(\"ROS synthetic dependencies: PASS\")"'

If this does not pass, STOP and determine a clean source for the installed ROS message workspace. Do not run the fixture in the native container as a workaround. Do not download or change the image without reviewing the dependency path. Once a suitable isolated image and setup script are confirmed, mount only the required research code read-only and a new evidence directory writable; use the same Docker isolation options, set the required ROS environment variables, and start only the experiment module.

In the isolated container, from the source directory (working directory must contain the pinned original files and new experiment files):

    python3 -m experiments.run_mode_aware --output /evidence/step50e_phase2a_01 --case M01

Start with M01. If it passes, use a fresh directory without --case to run all six. Never overwrite evidence. A failed case stops the cohort.

    python3 -m experiments.run_mode_aware --output /evidence/step50e_phase2a_02

Each case uses a fresh worker process, bounded stage waits, an actual ROS2 node graph and ROS message subscription callbacks. The adapter maps namespaced endpoints to logical route names. The original policy and replay implementation are reused; M03 alone adds an explicitly synthetic optional source to a generated profile, allowing the multiple-velocity-route rule to be exercised without modifying the factory profile.

## Replay and interpretation

Copy all evidence to Windows using the established transfer procedure and preserve bytes. From hardware-v3.0:

    py -3.12 -m experiments.verify_mode_aware_synthetic --root <archived-run-directory>

For the M01 pilot only, add --case M01. Verify all six for the cohort. The verifier checks the exact derived profile, unchanged policy replay, stage-specific graph/receipt evidence, clean completion, disabled authority flags, and hashes of evidence. Receipts remain unattributed. This verifies local evidence consistency, not message provenance authentication, DDS capture completeness, or physical safety. No failure recovery is executed in this phase.

## Implementation validation

The four original Phase 1 files were reconstructed for offline checks from the provided terminal transcript; their SHA256 hashes match the Windows-pinned baseline. Twelve new offline tests passed in a local Python environment using the reconstructed Phase 1 files and a matching contract implementation. Actual Windows full regression and isolated ROS2 runtime have not been performed yet. The packaged code does not include reconstructed baseline files or fabricated experimental evidence.

## Completed runtime validation ? December 23, 2026

- Baseline commit: 0901cfe.
- Existing regression tests: 307/307 passed.
- New offline tests: 12/12 passed.
- Combined regression: 319/319 passed.
- Synthetic ROS2 runtime scenarios: M01-M06, 6/6 passed.
- Observation samples: 202.
- Stable graph samples: 19.
- Command receipts: 16.
- Startup or graph errors: 0.
- MentorPi evidence replay: 6/6 passed.
- Windows independent evidence replay: 6/6 passed.

Runtime isolation:
- Separate ROS Humble container.
- No external network access.
- No physical robot device mounts.
- ROS domain 74, localhost only.
- Dedicated /mlcarp_s50e synthetic namespace.
- Read-only research source and message dependencies.
- Non-root execution.
- Separate writable evidence directory.

Evidence:
- evidence/mode_aware_safety/phase2a/pilot_m01_01
- evidence/mode_aware_safety/phase2a/cohort_m02_m06_01

All intervention and physical motion authorization flags remained false.

The experiments establish synthetic ROS2 callback, graph,
activity classification, and evidence replay consistency.
They do not establish physical motion safety or native
control authority.

Phase 2A acceptance criteria satisfied.
Proceed to native coexistence and recovery coordination.
