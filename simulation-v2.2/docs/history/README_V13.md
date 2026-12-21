# ML-CARP V1.3 — Automatic LLM Integration

Additive simulation-only extension of V1.2. The stable trained models, verified
experience memory, planner, skill contracts, hard budgets, and V1.1B
Recovery Coordinator remain unchanged. V1.3 carries forward the V1.2
assistance loop with two additional provider names and stricter JSON parsing.

## Architecture

Failure -> Recovery Coordinator -> ML-CARP adaptive planner
 -> autonomous recovery / assistance request (if needed)
 -> automatic LLM adviser OR manual human/LLM adviser
 -> select one already offered candidate or decline
 -> live validation + authorization -> execute one skill -> verify
 -> store observed safe outcome -> continue / replan / resume mission
 -> bounded safe stop and human review if recovery cannot continue.

The adviser never submits arbitrary motion commands, invents skills, resets a
stop, bypasses native controls or exceeds the existing 10 actions / 6 plans
budget. No suitable candidate means no API call. Invalid, declined, incomplete
or unavailable responses cause the existing safe-stop/escalation behavior.
The provider makes at most one request per recovery episode; the validated
plan suffix is checked before each action. Safe measured success AND failure
outcomes are eligible for bounded memory; unsafe outcomes and unexecuted
suggestions are not. The 100-record capacity and stable model are unchanged.

## 1. Install and check

Extract the six files directly into C:\robot_research\ML-CARP beside existing
V1.2, V1.1B, V1.1A, V09B, V09C, earlier dependencies and model files.
No original files are replaced. No additional Python dependencies.

```powershell
cd C:\robot_research\ML-CARP
.\.venv\Scripts\python.exe test_v13.py
```

Expected: 16 tests pass. Mock robot and mock API responses test the real
symbolic loop, coordination, persistent outcomes, rejected replies,
transport timeout, stale IDs, duplicate keys, and unavailable candidates.
These tests do not validate a live LLM or physical hardware.

## 2. Local Ollama (recommended)

Start Ollama locally and check which model is installed:

```powershell
ollama list
```

Set the model name to exactly one listed by Ollama. Substitute the example
below if necessary. Start Ollama before running the simulation. If there is
no model installed, install a model using Ollama before running this demo.

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
$model = "qwen2.5:7b"
.\.venv\Scripts\python.exe -u iam_carp_v13.py `
    --iam-root $iam `
    --dataset dataset_v13_auto1 `
    --scenario yaw `
    --seed 2300000 `
    --assist-after 2 `
    --provider ollama `
    --llm-model $model `
    --llm-timeout 90
```

The local client sends a JSON request to 127.0.0.1:11434/api/chat, gets
a JSON answer and validates it without any copy/paste or input prompt.
A 90-second socket timeout is used for this demo; this is not a
safety-certified real-time execution deadline. The intentionally shortened
autonomous phase (two steps instead of the default five) demonstrates the
integration on a familiar regression scene, not a naturally exhausted
autonomous recovery. Use a new empty dataset directory for each run.

## 3. Audit the demo

```powershell
.\.venv\Scripts\python.exe verify_v13.py dataset_v13_auto1
```

Inspect llm_calls, llm_status_counts, mean_llm_latency_ms, mission_success,
collisions, verified_assisted_actions, assisted_outcomes_committed and
successful_assisted_outcomes_committed. The audit matches the request,
provider/model receipt, selected plan, actual executed steps, coordination,
and observed labels in memory. It creates summary_v13.json.

An accepted LLM selection is not itself a successful recovery. A rejected
answer or failed mission must not be discarded or silently labeled success.
A complete simulation may have no eligible request; in that case a live
LLM call is not demonstrated.

## 4. Optional cloud provider

Only when explicitly selected, the observed recovery context (request
including measured state, previous outcomes and candidate plans) is sent to
OpenAI. Supply your own API key privately as the process environment
variable OPENAI_API_KEY and choose a model available to your API account that
supports JSON mode. API usage may cost money. Do not save or paste the key
into chat, datasets, source code or screenshots.

Use the same command in section 2 with a new dataset name and replace
--provider ollama with --provider openai and --llm-model with your
accessible model name. The provider uses the Chat Completions endpoint.
Keys, raw error bodies and raw model responses are not recorded; only
validated candidate IDs, sanitized status and call duration are logged.

Manual operation is still available explicitly using --provider human or
--provider llm_via_operator (these prompt only if eligible). Use --provider
off for autonomous-only comparison and --provider none to stop when the
assistance threshold is reached. The default remains llm_via_operator
to avoid an unexpected network call.

API documentation:
- https://docs.ollama.com/api/chat
- https://platform.openai.com/docs/api-reference/chat/create

## Scope and limitations

This package is a working implementation tested with mock provider
responses and the symbolic coordinator loop. A live Ollama/OpenAI service
and a full PyBullet physics run need separate validation on the user's
Windows installation. Hiwonder and university MiR250–UR5e physical
integration are future work. This is an advisory application interface,
not a safety-rated controller. It cannot learn an unsupported new skill
just because an LLM suggests it.
