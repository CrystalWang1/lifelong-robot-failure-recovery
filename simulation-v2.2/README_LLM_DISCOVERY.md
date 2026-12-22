# ML-CARP V2.2 — Early LLM capability discovery

Exploratory simulation-only case discovery, following the late-consultation pilot
that failed after redocking and a single failed measurement. The goal is to find
well-documented useful combinations, not claim population-level superiority.

## What changes

The existing V2.1 runtime (shipped in V2.2) is unchanged. The local arm uses all
its existing skills and local-first recovery. The treatment uses the already
implemented consult-first policy, i.e., consultation after native failure at
the first recovery request, rather than waiting for a failed local action.
Both arms keep the original two-round budget, ten-step/six-plan hard bounds,
motion and verification checks, stable models, fresh isolated experience memory,
and no composite library loaded. No generated code can execute. Failed burst
consensus and unsafe actions still stop. Ollama Qwen3:1.7B receives think=false
on each actual local HTTP request. Model identity and protocol are in the saved
plan; the report is an audit of the original evidence.

Three new exploratory perturbation profiles:

| Profile | Object XY m | Object yaw deg | Dock XY m | Dock yaw deg | Miss rate | Pixel noise |
|---|---:|---:|---:|---:|---:|---:|
| Borderline dock + yaw | .055 | 32 | .045 | 9 | 0 | 0 |
| Compound light perception | .045 | 30 | .070 | 14 | .08 | 3 |
| Compound moderate perception | .05 | 28 | .075 | 15 | .12 | 5 |

Each number is the existing simulator's distribution setting, not a guaranteed
measured deviation. No forced failures or weakened baseline. Both arms use
identical scene seeds/settings. Earlier consultation is an experimental
ablation, not a change to the production default.

## Install and run

Extract the three new files into the existing simulation-v2.2 directory; no
original file replaced, no Git operation required.

PowerShell:

```powershell
cd C:\robot_research\simulation-v2.2
$py = "C:\robot_research\ML-CARP\.venv\Scripts\python.exe"
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
& $py verify_release.py
& $py -m unittest test_experiment_llm_discovery -v
& $py -u .\experiment_llm_discovery.py run `
    --iam-root $iam `
    --experiment experiment_llm_discovery1 `
    --seed-base 2302000 `
    --per-challenge 2 `
    --llm-model qwen3:1.7b `
    --llm-timeout 120
```

This runs six pairs (12 missions) with two seeds per profile. A fresh output
directory is required. Choose a different seed range before running if already
used; the script checks model fold overlap. All runs logged, including model
failures; arm order alternates. Use the known available local Ollama server.

Re-audit:

```powershell
& $py .\experiment_llm_discovery.py verify experiment_llm_discovery1
Get-Content .\experiment_llm_discovery1\summary_discovery.json -Raw
```

## How to interpret

- llm_only: the treatment completed, baseline did not.
- verified_rescue_pairs: stricter demonstration. Local recovery ends SAFE_STOP,
  full local mission fails; treatment completes all transfers, both collision-free
  and no unsafe recovery receipt; first model call and baseline request share
  recorded observation/state/candidates/skill offers/budget/action history; parsed
  response contributed to selected sequence; every action in that sequence
  was executed and verified; that recovery episode succeeded.
- novel_rescue_pairs: additionally, successful sequence is outside both the
  independent local intent pool and the recorded conventional top candidate pool.
  Novelty is relative to these bounded pools, not every possible planner.
- first_consultation: for every matched scene, records model status, original
  proposals, local selection, LLM-arm selection, compiled LLM-derived candidates
  outside both pools (even if not executed), and action receipts. A novel but
  unexecuted or unsuccessful plan is not a rescue.
- Cases with local failure and treatment success but different checkpoints or
  diagnostic-only selection are not credited as strict verified LLM rescues.
- Zero rescue cases is legitimate. No requirement for LLM success. All
  outcomes retained. For a future presentation, label any selected positive
  case an early-consultation matched demonstration, not proof of rescue after
  exhausting local recovery on the same run or superiority of general AI.
- This experiment isolates discovery; it does not promote or replay composites.
  A separate subsequent test can demonstrate verified reuse if a case succeeds.

Validation: 6 new mock/unit tests, including actual V2.1 recovery loop with
scripted adapter/model; 198 original regression tests. Real PyBullet + live
Ollama run must be done on the user's Windows computer.
