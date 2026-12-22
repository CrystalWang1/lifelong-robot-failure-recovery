# Step 47 — Verified episodic experience repository

This is an offline Windows-side repository for the supervised physical camera
recovery experiences produced by Step 46. No ROS interfaces, recovery commands,
network access, model training, or autonomous execution are included.

## Admission
The repository reads (without changing) verified_experience.json, summary.json
and events.jsonl from a single completed Step 46 trial folder. It checks scope,
operator authorization, exact skill version, the four validated source/config
hash values from the session log, matching original failure event and session
IDs, healthy and stale evidence, successful service-response observation
(the driver's false success flag is allowed when the expected response and
independent evidence agree), camera/JPEG counter advancement, two-second
verification windows, fresh JPEG probe metadata, separate detector resolutions,
lack of unrelated warnings or fallbacks, and detector stream continuity.
The SHA-256 byte hashes of all three evidence files are retained on admission.

This is a local consistency and integrity audit, not cryptographic attestation
that physical events occurred. Step 46 does not log a coordinator source hash
or sign hardware observations, and admission does not magically authenticate
the archive. A synthetic fixture could mimic the recorded evidence. Import
only trusted, original hardware trial folders. The user-reported first trial
passed the coordinator; importing the actual archived files is still required.

## Retention and duplicates
The repository uses Python's standard-library SQLite. The active memory holds
at most 100 full records, matching the simulation research memory bound.
The oldest active record in insertion order is evicted when a new distinct
admission exceeds capacity. The original evidence archives are never deleted.
Historical deduplication/audit metadata (including hashes and original paths)
remains in the database, separate from active full records. Exact repeat imports
are idempotent; identity conflicts are rejected. An evicted duplicate is not
reactivated. New evidence/code versions require an explicit validator change
rather than silently accepting incompatible provenance.

## Windows setup
Extract this package into hardware-v3.0. With PowerShell in hardware-v3.0:
    py -3.12 -m unittest discover -s tests -p "test_*.py" -v

Expected: 87 total tests with all earlier packages present (70 earlier + 17).
These are synthetic software tests, not new hardware trials.

Archive the actual three files as a directory with the original basename:
    New-Item -ItemType Directory -Force .\evidence\recovery_coordinator
    scp -r pi@192.168.68.103:/home/pi/docker/tmp/mlcarp_v3/coordinator_evidence/step46_trial_20261222T214841Z_a3db2424 .\evidence\recovery_coordinator\

Then admit the record:
    $run = ".\evidence\recovery_coordinator\step46_trial_20261222T214841Z_a3db2424"
    py -3.12 -m experience_memory.repository ingest --run $run
    py -3.12 -m experience_memory.repository status
    py -3.12 -m experience_memory.repository audit

Expected: accepted, active_records=1, verification_latency_sec=3.243814,
audit verified=true. Repeat the same ingest to check already_present with
active_records still 1. Use the same database and archive paths for ongoing
experiments. The default SQLite path is runtime/experience_memory/
verified_experiences.sqlite3; runtime is experiment state, not source code.
An optional --db PATH must precede the subcommand. Back up original evidence
and runtime database separately. Audit checks original source archive paths
and bytes; relocating/removing them makes audit fail, not silently pass.

This module does not select or reuse a recovery action. That is a later step,
and this evidence does not permit autonomous navigation.
