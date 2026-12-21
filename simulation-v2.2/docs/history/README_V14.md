# ML-CARP V1.4 — Generative Recovery Planning

**Simulation only. Additive patch for an existing working V1.3 installation.**
No previous source, model, memory, coordinator, or IAM file is replaced. The
existing 10-action/6-plan hard limits, 100-record action memory, motion guards,
and collision filtering remain. At most one LLM request per recovery episode.

## What's new

V1.3 sends ranked candidates and accepts only a candidate index. V1.4 sends the
same observed context and candidates, PLUS the actual adapter-offered skill
contracts. The LLM returns an explicit list:

```json
{"request_id":"COPY_THE_REAL_REQUEST_ID","actions":["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"]}
```

An empty list declines. The list can be outside the original candidates.
Only installed, currently offered skill names can be used. No arbitrary code,
coordinates, motor parameters, new primitive skills, or controller overrides.

The exact list is checked against effective skill preconditions and predicted
success effects; it must end at a grasp goal, use each skill at most once, and
contain at most five skills within the remaining original action budget. To
support a meaningful fresh measurement, the validator permits a perception
refresh and subsequent arm replan to revisit abstract Boolean state flags
(the actual measured geometry may change). Other no-op/cyclic steps are
rejected. The old frozen-model scorer computes the exact proposal's cost;
no new probability or fabricated experience is supplied by the LLM. Future
states use synthetic priors, not measured-state observations.

On acceptance, the original V09B recovery loop executes only the first skill,
re-observes and verifies it, then revalidates/rescores the remaining suffix
from the real state. V11B still owns coordination. Changed state/context,
unavailable skills, misordered actions, malformed replies, timeouts and
failed verification stop safely in the simulator. Actual measured safe
success and safe failure outcomes may enter memory; proposals do not.

A proposal outside the offered list is evidence of new sequence generation,
not evidence that the robot invented a new primitive skill or that the
sequence improved recovery relative to a matched baseline.

## 1. Install and test (Windows PowerShell)

Extract the files in this ZIP directly into the existing folder
`C:\robot_research\ML-CARP` (alongside V1.3). All names are new.

```powershell
cd C:\robot_research\ML-CARP
.\.venv\Scripts\python.exe test_v14.py
.\.venv\Scripts\python.exe test_v13.py
```

Expected: 23 V1.4 tests and 16 V1.3 regression tests pass. These exercise the
actual symbolic loop, mock robot, mock API, existing experience memory,
coordinator, entrypoint scorer capture and audit; they are NOT physics,
hardware or live LLM tests.

## 2. First automatic demonstration

Use the same familiar yaw scenario and seed previously used in V1.3. The
two-action threshold deliberately reserves room for LLM assistance; this is
a demonstration, not proof that autonomous recovery was exhausted. Keep the
old experiment directories unchanged.

```powershell
cd C:\robot_research\ML-CARP
ollama list
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
$model = "qwen2.5:7b"
.\.venv\Scripts\python.exe -u iam_carp_v14.py `
    --iam-root $iam `
    --dataset dataset_v14_auto1 `
    --scenario yaw `
    --seed 2300000 `
    --assist-after 2 `
    --provider ollama `
    --llm-model $model `
    --llm-timeout 120
```

Ollama must already be running and the model name should match ollama list.
V1.3 took around 71 seconds on CPU, so the longer V1.4 prompt uses a 120-second
socket timeout. This is not a safety-certified real-time deadline. Use a new
empty dataset directory for every run. A timeout is a valid failed/abstained
experiment, not evidence of success.

```powershell
.\.venv\Scripts\python.exe verify_v14.py dataset_v14_auto1
```

Key output:
- `llm_calls` and `llm_status_counts`: parsed means valid JSON/name/budget
  syntax, not semantic acceptance or successful recovery.
- `selected_proposals`: sequences that passed independent contract checking.
- `outside_offered_proposals`: selected sequences different from every
  offered candidate.
- `outside_offered_proposals_executed`: those with observed attempted steps.
- `outside_offered_episode_success`: episodes recovered after such a proposal.
- `verified_assisted_actions`, `successful_assisted_outcomes_committed`,
  `mission_success`, `collisions`, and `mean_llm_latency_ms`.

The audit joins the proposal with actual plans, actions, coordinator and
committed experience. For this focused single mission it expects all current
assisted records to remain in the bounded memory. Keep separate datasets
(and by default separate memory) for comparisons. The original `verify_v13.py`
still audits the earlier datasets; use `verify_v14.py` for V1.4 only.

## 3. Optional manual sequence test

If Qwen returns one existing candidate (perfectly legitimate), that is NOT
a demonstration of new sequence generation. To test the interface separately,
use the same seed with a fresh dataset, replacing the provider flags:

```powershell
.\.venv\Scripts\python.exe -u iam_carp_v14.py `
    --iam-root $iam --dataset dataset_v14_manual1 `
    --scenario yaw --seed 2300000 --assist-after 2 `
    --provider llm_via_operator
```

When the request JSON is printed, inspect its actual request_id, contracts,
current state and remaining budget. If all three skills in the example above
are offered and the sequence is feasible, paste a one-line JSON response
using the real request ID. The validator may reject the sequence if those
conditions are not satisfied. Run verify_v14.py on the new dataset.

This operator-mediated test proves the interface accepts a feasible explicit
sequence; it does NOT prove autonomous LLM generation.

## 4. Recommended next experiment

Run V1.3 vs V1.4 on matched scenes with identical assistance thresholds,
budgets, model and independent/reset memories. First use the known yaw seed
as a regression, then perception and docking seeds. Include all failures and
timeouts. Compare mission completion, recovery success, action counts,
collision records, LLM latency, proposal acceptance/rejection, and novel
sequence success. A valid proposal may be worse than the old plan; no
performance improvement is claimed in this patch.

V1.5 will introduce a bounded declarative composite skill representation,
independent validation in simulation, human review and a separate verified
skill library. V1.4 only uses the existing registered skills. No physical
Hiwonder code or safety certification is included.
