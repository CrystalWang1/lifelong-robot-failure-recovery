# Step 49A — Preregistered paired physical camera recovery pilot

Prerequisites: verified Step 46 source archive, audited Step 47 memory, and
Step 48 frozen memory manifest deployed to MentorPi. The reported Step 48
pilot passed on a distinct live detector session. It is prior pilot evidence,
not a trial in this new cohort.

## Scientific design
Six new controlled camera interruptions are planned, three matched pairs:
1. Fixed, memory
2. Memory, fixed
3. Fixed, memory

The order was selected deterministically before this cohort, with both directions
represented (two fixed-first pairs and one memory-first). It is not randomized.
Keep the same stationary secured robot, sensor surroundings and observation
adapter, same code and fault, same skill, and original single-record verified
memory throughout. Fixed dispatch uses the Step 46 allowlist directly. Memory
dispatch requires the additional Step 48 exact historical match. Both use the
same physical resume action. This pilot measures feasibility and descriptive
latencies; it cannot show that memory improves action quality, generalized
recovery, or lifelong learning. The earlier Step 46/48 observed results are
not pooled into the new cohort.

Each trial logs planned assignment before pause, source hashes, outcome and
a unique detector session and event IDs. It produces a comparison candidate
record only for a verified outcome; no admission to Step 47 occurs. The
read-only auditor reuses Step 47's rigorous evidence validator in a temporary
directory and additionally recomputes the memory match, confirms assignment
and pins, checks no retrieval in fixed arm, and detects duplicate trial IDs.
It reports every planned slot, attempted/unverified/missing trials, verified-only
latency summaries, and complete verified pair differences. No inferential
statistics or superiority claims are produced. A failed or incomplete slot
halts the sequence for operator review; no hidden retries. No motion commands
or autonomous execution are supplied. Final memory growth is deferred until
the frozen comparison is archived.

## Windows
Extract package into hardware-v3.0. Run all previous and new tests:
    py -3.12 -m unittest discover -s tests -p "test_*.py" -v
Expected 118 tests (105 prior + 13 new) from synthetic fixtures and prior
virtual transport integration tests. No additional physical calls by tests.

Archive the prior Step 48 result if not already archived:
    New-Item -ItemType Directory -Force .\evidence\memory_reuse
    scp -r pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/memory_reuse_evidence/step46_reuse_20261222T220913Z_d13fb339 .\evidence\memory_reuse\

Deploy only this new file into the existing shared directory:
    ssh pi@192.168.68.103 "mkdir -p /home/pi/docker/tmp/mlcarp_v3/experiments"
    scp .\experiments\camera_comparison.py pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/experiments/

## Ubuntu ROS2 container
Keep unified observation adapter running. No concurrent recovery program.
Use the existing frozen snapshot; don't modify it.
    cd /home/ubuntu/shared/mlcarp_v3
    python3 -m experiments.camera_comparison init --manifest experience_memory/step48_memory_snapshot.json

This validates pinned local software and memory, creates a unique cohort ID,
writes the predeclared plan and copies the frozen manifest. No service called.
Default cohort directory comparison_evidence/step49_camera_pilot. Initialization
refuses an existing cohort, preserving all earlier attempted trials.

For each slot, physically confirm stationary secured robot, movement behaviors
inactive, camera recovered, operator ready. Example for slot 1:
    python3 -m experiments.camera_comparison next --slot 1 --confirm-stationary --authorize-camera-recovery

Proceed to slot 2, etc., only after SLOT RESULT reports status verified.
Do not repeat an attempted slot. If any slot fails, stop, check restoration
and send its output. Safety fallback if needed is part of existing Step 46,
not a successful trial. A forcibly killed process or unavailable service can
require manual restoration using the existing verified resume command:
    timeout 10s ros2 service call /set_capture std_srvs/srv/SetBool "{data: true}"

After six verified slots:
    python3 -m experiments.camera_comparison audit

Expected complete_and_verified true, three verified per arm and all three
paired differences. The original camera experience is still the only active
memory record; the test does not update it.

## Archive and independent offline validation
From Windows:
    New-Item -ItemType Directory -Force .\evidence\recovery_comparison
    scp -r pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/comparison_evidence/step49_camera_pilot .\evidence\recovery_comparison\
    py -3.12 -m experiments.camera_comparison --cohort .\evidence\recovery_comparison\step49_camera_pilot --evidence-root .\evidence\recovery_coordinator audit --output .\evidence\recovery_comparison\step49_pilot_summary.json

An incomplete audit intentionally returns nonzero while printing all results.
The user needs the original Step 46 evidence folder in the evidence-root.
All hashes and audit semantics are local consistency, not signed hardware
attestation. The candidate files are not actual memory repository entries.
