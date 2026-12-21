# ML-CARP V1.4.2 — Structured LLM response transport

Additive simulation-only patch for a working V1.4.1 installation. Extract
all files into the existing ML-CARP directory. No previous files are replaced.

## Observed result and reason for this patch

V1.4.1 returned an Ollama response in 13.125 seconds with 19 output tokens,
but rejected it as invalid_response. The exact original validation error
was not recorded. No motion was executed in the read-only probe.

V1.4.2 sends an Ollama JSON Schema (not just generic JSON mode). The model's
response must be an object with exactly one property, actions, which is
an array of currently offered, registered skill names within the budget.
Example:

    {"actions":["RETRY_GRASP_YAW_ALIGNED"]}

Empty actions means decline. Duplicate actions, unregistered skills, extra
fields, excessive length, invalid JSON and incomplete responses are rejected
independently of the server's schema constraint. The synchronous adapter
attaches the exact original request ID after validating the response, then
runs the unchanged V1.4 wire validator. The V1.4 live skill contracts,
scoring, closed-loop execution, independent coordinator, memory, budgets,
and verifier are unchanged. It does not allow arbitrary new primitives.

The probe can show escaped/truncated raw local model content with
--show-response; the regular simulation never logs raw model content.
If schema is unsupported by the installed Ollama server, the operation
fails closed and reports the HTTP status if available. It does not silently
fall back to generic JSON or send data to another provider.

Ollama docs: https://docs.ollama.com/capabilities/structured-outputs
and https://docs.ollama.com/api/chat.

## 1. Test

    cd C:\robot_research\ML-CARP
    .\.venv\Scripts\python.exe test_v142.py

Expected: 10 new tests pass. The 47 prior V1.4.1/V1.4/V1.3 tests are also
run in the development workspace. These are mock robot/API tests, not
live Ollama or physics runs.

## 2. Read-only probe

PowerShell:

    $req = (Get-ChildItem .\dataset_v14_auto1\request_*.json |
        Select-Object -First 1).FullName

    .\.venv\Scripts\python.exe probe_v142.py $req `
        --llm-model qwen2.5:7b `
        --llm-timeout 120 `
        --show-response

A parsed response is not yet a verified motion. valid_symbolic_proposal
means an explicit sequence passed the recorded skill contracts. The
outside_offered_candidates field indicates whether it differs from all
offered candidates. A valid sequence already offered is legitimate but
not evidence that the LLM generated a novel sequence. A probe executes
no motion and retains no recovery experiences.

## 3. Full simulation after a valid probe

    $iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"

    .\.venv\Scripts\python.exe -u iam_carp_v142.py `
        --iam-root $iam `
        --dataset dataset_v142_auto1 `
        --scenario yaw `
        --seed 2300000 `
        --assist-after 2 `
        --provider ollama `
        --llm-model qwen2.5:7b `
        --llm-timeout 120

    .\.venv\Scripts\python.exe verify_v14.py dataset_v142_auto1

The audit schema version remains 1.4, with provider_profile structured_v142.
No physical robot tests or live Ollama V1.4.2 tests have been run by the
development workspace. Keep all previous datasets unchanged.
