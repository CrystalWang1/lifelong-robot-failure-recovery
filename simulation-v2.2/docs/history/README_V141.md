# ML-CARP V1.4.1 — Compact Generative Recovery Transport

Additive simulation-only patch requiring the working V1.4 installation.
Extract the four Python files and README into C:\robot_research\ML-CARP.
No original V1.3 or V1.4 files are overwritten.

## Why this patch

The first V1.4 automatic yaw experiment stopped safely after Ollama
qwen2.5:7b timed out at 120.157 s. Two autonomous actions were verified,
no LLM action ran, and zero collisions were recorded. This does not show
that a generated sequence is infeasible; no response was received.

V1.4.1 sends a compact read-only projection of the original request.
On the recorded request, its final serialization is 1,849 characters
instead of 5,502 (66.4% reduction; this is character count, not measured
token count or elapsed time). Retains the request ID, effective
preconditions and effects, skill identity names, costs, purpose, state,
observed geometry (rounded only for the advisory prompt), verified/unsafe
action history, remaining budgets, and ranked alternatives. The full
request remains logged and used by the unchanged V1.4 validator.

Ollama's generation limit is reduced to 128 output tokens, with
keep_alive=10m. Incomplete responses are still rejected, not executed.
Additional optional timing diagnostics include load_duration,
prompt_eval_duration, eval_duration (nanoseconds), prompt_eval_count and
eval_count. A timing result is available only if the server responds.
No measured runtime improvement is claimed yet.

The original scoring, verified memory, action loop, motion guards,
coordinator, hard action/plan budgets and audit schema are unchanged.
A proposal outside the ranked candidates is permitted but not required.
New primitive skills are not supported by this patch.

## 1. Install and test

```powershell
cd C:\robot_research\ML-CARP
.\.venv\Scripts\python.exe test_v141.py
```

Expected: 8 tests pass. The original 23 V1.4 and 16 V1.3 tests also pass
in the restored development workspace (mock robot/API, not live physics).

## 2. Read-only probe using the existing failed run

```powershell
ollama ps
$req = (Get-ChildItem .\dataset_v14_auto1\request_*.json |
    Select-Object -First 1).FullName
.\.venv\Scripts\python.exe probe_v141.py $req --llm-model qwen2.5:7b --llm-timeout 120
```

A valid_symbolic_proposal result means the model returned a sequence
that passes the recorded symbolic contracts. It cannot move the robot,
stores no experiences, and is NOT proof of recovery or live feasibility.
The outside_offered_candidates flag distinguishes a generated alternative
from a sequence already in the original offered list.

If model loading is substantial, optionally warm the model first
(so the loading time is not confused with inference):

```powershell
$body = @{model="qwen2.5:7b"; keep_alive="10m"} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 300
ollama ps
```

If 7B still times out, a separate smaller-model trial is possible.
Install explicitly (requires network/disk space) and change both the
probe and simulation model to qwen2.5:3b. Do not compare these as if
the model were unchanged.

## 3. Run the actual simulation (fresh directory)

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe -u iam_carp_v141.py `
    --iam-root $iam `
    --dataset dataset_v141_auto1 `
    --scenario yaw `
    --seed 2300000 `
    --assist-after 2 `
    --provider ollama `
    --llm-model qwen2.5:7b `
    --llm-timeout 120

.\.venv\Scripts\python.exe verify_v14.py dataset_v141_auto1
```

The version in release_v14.json stays 1.4 for audit compatibility;
provider_profile=compact_v141 identifies the new transport. Keep the
original failed V1.4 dataset intact. A preloaded model and compact prompt
are different conditions; control warm/cold model, model name, seed,
memory and budgets if measuring the isolated impact of compact prompts.
No actual PyBullet/Ollama V1.4.1 run has been performed in the development
workspace. This is still a simulation extension, not hardware software.

Ollama API docs: https://docs.ollama.com/api/chat and
https://docs.ollama.com/faq (keep_alive and model loading).
