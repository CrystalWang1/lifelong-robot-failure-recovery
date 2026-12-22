# ML-CARP V2.2 — Selective LLM rescue experiment

## Research question

Can a genuine model-generated capability suggestion recover a matched simulated mission that the bounded, unchanged V2.2 local-only policy cannot finish?

This is an **additive experimental extension**, not a replacement release. The runtime is V2.1 as packaged in V2.2. The only experimental routing difference is that an automatic Ollama consultation is allowed at the existing second round after an eligible safe failed recovery action; a first round with no local symbolic completion may also consult under the existing local-first rule. The local-only arm has its full original two-round budget. Neither arm loses access to any installed skill. No new motion code, models, collision settings, sensing tests, or verified-memory rules. No persistent composite library loaded or promoted; each mission starts with separate empty experience memory.

### Challenge distributions, fixed before running

| Challenge | Object XY (m) | Object yaw (deg) | Dock XY (m) | Dock yaw (deg) | Detector miss | Pixel noise |
|---|---:|---:|---:|---:|---:|---:|
| Combined dock + yaw | .06 | 32 | .10 | 20 | 0 | 0 |
| Combined with perception | .05 | 28 | .075 | 15 | .15 | 8 |

These are original simulator perturbation parameters, not guaranteed per-object errors. The same seed and physical scene profile are used in both arms, with seed-based random perturbations and existing valid-scene sampling. No failure is forced. A failed robust consensus, unsafe execution, stale state, or exhausted hard budget still stops. The mock fixture deliberately induces a failure only in the *unit test*, never in the PyBullet experiment.

## Install on Windows

Extract the ZIP directly into the **root of the existing simulation-v2.2 release**. Exactly three new research files plus regression logs; do not overwrite core files. No Git operation is needed. Confirm the IAM path matches your checkout.

```powershell
cd C:\robot_research\simulation-v2.2
$py = "C:\robot_research\ML-CARP\.venv\Scripts\python.exe"
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
& $py .\verify_release.py
& $py -m unittest test_experiment_llm_rescue -v
ollama list
```

Use your installed model. Make sure Ollama is running. If desired, check the model with `ollama run qwen2.5:7b "Reply OK"` before the experiment. Do not replace or tune the model after reviewing outcomes.

## Run the pilot (12 matched scenes / 24 missions)

Prior to execution, compare the seed range 2301000–2301011 with **all** your earlier experiments; if reused, choose a fresh consecutive range before running. The runner separately checks model fold files. The plan is saved before simulation; execution order alternates local-only and escalation-first across scenes to reduce ordering bias. Each directory must be new.

```powershell
& $py -u .\experiment_llm_rescue.py run `
  --iam-root $iam `
  --experiment experiment_llm_rescue_pilot1 `
  --seed-base 2301000 `
  --per-challenge 6 `
  --llm-model qwen2.5:7b `
  --llm-timeout 120
```

Re-audit:
```powershell
& $py .\experiment_llm_rescue.py verify experiment_llm_rescue_pilot1
Get-Content .\experiment_llm_rescue_pilot1\summary_rescue.json -Raw
```

No motions in verification. For progress, use a separate PowerShell window to inspect the trial .log files. The run may take many minutes, depending on LLM latency. Logs remain available even if a trial returns nonzero; an incomplete or audit-error study must not be presented as complete.

## Interpret the output

- `outcomes`: both_success, local_only, llm_only, both_failed over audited matched pairs. Do not discard misses, declines, timeouts, or baseline wins. Engine errors and scene mismatches are explicitly recorded separately.
- `verified_rescue_pairs`: both collision-free histories; local full mission fails and its matched recovery episode ends SAFE_STOP; treatment completes all transfers; first LLM consultation has the same recorded state, observations, local action history, candidates, available skills and budgets as the control request; a parsed LLM proposal contributed to selected path; all selected actions executed, verified, safely retained; assisted recovery episode succeeded.
- `novel_rescue_pairs`: strict rescue plus the verified sequence is absent from both the independently rebuilt bounded local-intent pool and the conventional recorded native candidate pool. This demonstrates novelty relative to the deployed bounded search, **not** impossibility for all symbolic planners. A shared-candidate rescue can still be evidence of changed selection but not an undiscovered path.
- `pairs[].verified_rescues`: seed, cell, failure evidence, local selection, original LLM semantic proposals and final ordered verified path. This is the source of the presentation example if one exists.
- `collisions`, `llm_status_counts`, `errors`: report alongside results. If both arms fail, that is a legitimate result. Do not attribute diagnostic-only fallback to the LLM.

The first matched rescue should be labeled a *demonstration*. To claim a reproducible performance benefit, repeat a predeclared fresh-seed study (e.g., 20 per challenge = 40 pairs) without tuning or cherry-picking. Report full paired counts and uncertainty. A finite local policy cannot prove there is no feasible solution in principle. The study keeps the original small skill set rather than testing new executable primitives. No claim of hardware safety.

## Validation

The 5 new tests check routing, matching, audit evidence rejection, novelty distinction, and a scripted mock through the actual V2.1 recovery loop. All 198 existing regression tests also passed in the development workspace. Neither real PyBullet/IAM nor a live Ollama instance was available in this workspace, so no empirical rescue result is claimed yet.
