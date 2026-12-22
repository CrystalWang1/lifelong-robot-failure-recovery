# ML-CARP V2.3.1 — Confirmatory extended-skill transfer
Simulation-only additive experiment. Requires the original simulation-v2.2
release, the V2.3 extended-skill patch, and the completed acquisition dataset
experiment_extended_skill1. Do not overwrite any original release files.

The verified source composite is reused unchanged, not re-proposed by the LLM.
Functional retrieval uses matching task, failure, cell, backend, all observed
starting flags, live native primitive contracts and planning budgets.
Geometry differences influence ranking but are not treated as clearance.
Native motion checks, coordinator authority, outcome verification and safe
failure behavior are unchanged. No new primitive, arbitrary generated code,
model retraining, threshold modification or hardware execution is introduced.
The original V2.3 similar-policy experiment remains unchanged for provenance.

## PowerShell

Extract the four files into C:\robot_research\simulation-v2.2. Retain the
acquisition results and previous patch. Use the same IAM path and Python as
the previous experiment.

```powershell
cd C:\robot_research\simulation-v2.2
& $py verify_release.py
& $py -m unittest test_extended_skill test_extended_transfer -v
& $py -u .\experiment_extended_transfer.py run `
    --iam-root $iam `
    --source experiment_extended_skill1 `
    --experiment experiment_extended_transfer1 `
    --seed-base 2303005 `
    --scenes 4
& $py .\experiment_extended_transfer.py verify experiment_extended_transfer1
```

The intended fresh seeds are 2303005–2303008. If already used in any exploratory
experiment, pick a new consecutive range before starting. The runner rejects
overlap with the original acquisition/replay plan. No Ollama process is needed.
Use a new experiment directory; all planned trials, including failures, count.
Source paths and hashes are bound to the plan; verify on the same machine with
the original source evidence available. Rechecking does not rewrite the
acquisition summary or registry.

## Reading results

- complete_and_verified: all scheduled evidence was independently audited.
  This is not a guarantee that recovery succeeded.
- planned_fresh_scenes / audited_scenes: denominator and audit coverage.
- cross_seed_reuse_successes: number of missions with at least one fully
  verified, unchanged, source-attributed composite replay and completed
  collision-free mission; no unsafe native action.
- mission_successes: includes local-only successes without composite use.
- llm_calls, collisions, unsafe_actions: measured separately.
- trials: per-seed results; no-match, failure and actual reuse retained.
- beyond_legacy_geometry: previous conservative geometry test would not
  have retrieved the composite, but live native validation still applies.

Do not claim improvement over local-only recovery from this experiment.
There is no paired baseline and earlier successful replays on seeds
2303003/2303004 were exploratory. Report all fresh trials, including any
failures. This is a simulation study, not physical hardware validation.

Validation: two new tests exercise native mocked acquisition/replay under
changed geometry and reject incompatible contracts, unsafe states, insufficient
budget, excluded actions, and overlapping schedule. Actual PyBullet results
must be generated on the user's Windows system.
