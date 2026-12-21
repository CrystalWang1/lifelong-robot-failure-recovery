# ML-CARP V1.2 — Verified assisted recovery (focused simulation demonstration)

An additive bridge on V1.1B and V09B. No retraining, no new skills, no edits to
the existing planner, stable models, coordination interface, or evaluation
data. No new Python packages or API key needed.

## What it does

When the reserved autonomous budget is reached, or no supported candidate
is found, generate a NEEDS_ASSISTANCE record with the measured recovery
context, actual prior action results, and current ranked feasible recovery
plans. A human or an LLM via the operator can choose exactly one listed plan;
they can decline. This is constrained plan selection, not unrestricted
LLM generation of motion code/parameters, or a claim that arbitrary new
faults can be recovered. With no valid candidate, the request is diagnostic
and the system stops; an operator must review separately.

Only the existing V09B planner supplies supported paths. Each selected
action is executed and verified through the existing V1.1B coordination
lease and underlying simulator guards. If the selected suffix ceases to be
offered or an action fails verification, stop/escalate. Neither the hard
action/plan budget (10 steps, six plan revisions including the initial
plan) nor the existing per-skill budgets is extended. The illustrative
assistance stage takes place before a stop latch, not after a stop reset.
No physical robot commands, safety override, or automatic reset are added.

Safe observed successes and safe observed failures enter the existing
persistent action memory in exactly the same measured feature format.
Assisted records additionally contain assistance_request_id,
assistance_source, assisted_action and assisted_step. The core scorer
can retrieve those records with the same similarity mechanism. Unsupported
proposals, hypothetical actions and unsafe outcomes do not become learned
success labels. V09B commits the bounded (100 record) memory file after a
completed audited trial. A successful individual skill is not necessarily a
successful whole mission. The external LLM identity is operator-attributed,
not authenticated by this manual interface.

## Step 1 — Extract and test

Extract the five files directly into C:\robot_research\ML-CARP, alongside
existing V1.1A, V1.1B, V09B, V09C and model files. No existing files replaced.

```powershell
.\.venv\Scripts\python.exe test_v12.py
```

12 unit tests include the real symbolic V09B loop on an in-memory robot,
a coordinated successful assisted action, persistent memory reopening and
score adjustment, invalid/stale replies, declined/no provider, failure and
unsafe outcomes, and a full synthetic trace/memory audit including rejection
of a fabricated success label. They do not constitute a physical test.

## Step 2 — ONE supervised simulated assistance demonstration

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe -u iam_carp_v12.py `
    --iam-root $iam `
    --dataset dataset_v12_assist1 `
    --scenario yaw `
    --seed 2300000 `
    --assist-after 2 `
    --provider llm_via_operator
```

The intentionally shortened autonomous phase (two actions) reserves the
remaining original budget for assistance. This is a functionality
demonstration at a known regression scene, not evidence that the normal
autonomous algorithm failed or that LLM assistance improves its success rate.

When the program prints [V12 ASSIST] with kind NEEDS_ASSISTANCE, copy the
request JSON to ChatGPT (or paste the request file in the conversation).
The Python process pauses at "Assistance response:" only when at least
one valid candidate is offered. Ask the LLM to return the specified JSON
only, containing the exact request_id and integer candidate number.
Paste that single-line reply into the running PowerShell. Candidate 0
declines. You may use --provider human if you choose yourself. The default
soft threshold is five actions; the demo explicitly uses two.

The simulator verifies each actual action. It cannot resume after a stop
or missing permission. If no candidate exists, no motion can be requested by
the LLM in this implementation. Keep the full log. A failed mission is not
a software error by itself.

## Step 3 — Audit actual results

```powershell
.\.venv\Scripts\python.exe verify_v12.py dataset_v12_assist1
```

Inspect assistance_requests, selected_proposals, assisted_actions,
verified_assisted_actions, assisted_outcomes_committed,
successful_assisted_outcomes_committed, mission_success, collisions and
the coordinator ownership events. It checks the actual V09B planner log,
action outcomes and persistent memory provenance, not the LLM's claimed
success. Current assisted records must remain present in the 100-record store
for this focused single-mission audit. Result output: summary_v12.json.

The original downstream coordinator SAFE_STOP result remains the application
stop signal. NEEDS_ASSISTANCE is an additional request receipt, not an
authorization or a new native safety state.

## Optional Step 4 — Demonstrate reuse with one repeated simulation

After verifying the first run, copy the memory to preserve its original
evidence and run the unassisted planner with the copy:

```powershell
Copy-Item .\dataset_v12_assist1\memory.json .\v12_replay_memory.json
.\.venv\Scripts\python.exe -u iam_carp_v12.py `
    --iam-root $iam `
    --dataset dataset_v12_reuse1 `
    --scenario yaw `
    --seed 2300000 `
    --provider off `
    --memory-file .\v12_replay_memory.json
.\.venv\Scripts\python.exe verify_v12.py dataset_v12_reuse1
```

The repeated same-scene simulation is a memory reuse demonstration, not
a new held-out experiment. A nonzero memory weight indicates support from
previous experience, not proof the earlier assist record alone changed
the action. No guarantee that the reused plan is different or faster.
Do not reuse V1.0/V1.0N benchmark memory or edit the trained model.

## Boundary

Only PyBullet/stub simulation is exposed here. This is not a full autonomous
LLM client or a substitute for independent safety-rated control. There is
no physical Hiwonder, MiR or UR communication. Full PyBullet execution must
be tested on the installed Windows IAM project; the local environment ran
mock-robot unit and integration trace tests, not physics trials.
