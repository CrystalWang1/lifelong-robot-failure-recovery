# ML-CARP V2.3 experimental — Verified Extended Skill Learning

Additive extension of simulation-v2.2 (runtime V2.1). No edits to existing
release files or GitHub. No physical robot motion, new motor code, weakened
preconditions, online model retraining, or changes to coordinator authority.

## Concept

After a new simulated native failure, send structured state, observation,
history, available semantic capabilities and live primitive contracts to
Qwen3:1.7B through the working non-thinking Ollama configuration. The model
can propose up to two named skill definitions:
- hypothesis, grasp mechanism, unordered support capabilities
- proposed preconditions (observed flags including safe=true, grasped=false)
- proposed expected effects (safe=true, grasped=true)

The strict provider validates the definitions and projects their capability
fields into the existing V2.1 intent interface. The unchanged planner
grounds capabilities, inserts/arranges prerequisites, ranks alternatives,
and executes guarded primitives. The original provider event profile
label is retained for V2.1 compatibility; its prompt hash is checked against
the actual extended prompt by this experiment's verifier. Structured model
definitions are separately logged as EXTENDED_SKILL_DEFINITIONS and bound
to the native capability projection. Do not use the standalone legacy
verify_v21.py for acquisition logs; use this experiment's verifier.

A composite becomes a verified extended skill only after a parsed LLM
definition contributed to the selected sequence of at least two installed
actions, every action was independently verified and safely retained,
the observed effects agree with the proposed goal and symbolic prediction,
the recovery episode succeeded, and the whole mission finished all transfers
with zero collisions and no unsafe action. A diagnostic-only fallback is
not credited as LLM skill learning. Invalid/declined/timed-out model
responses and failed actions cannot create verified skills.

The retained record contains proposed name/definition, full observed and
conservatively validated start-flag preconditions, observed terminal flags,
compiled primitive sequence, original live contracts, scope (scene family,
seed, cell, backend), source receipt provenance and log SHA-256 hashes. This
is a named, verified composite planning macro. For compatibility it uses
the existing v15-composites registry envelope and COMPOSITE IDs, but lives
in a separate verified_extended_skills.json file, not the experience memory.

Reuse executes the verified macro's constituent primitives using V2.1
library-only mode and conservative "similar" matching: unchanged full
start flags, same task/cell/failure scope, live contracts, bounded geometry
distance and safe/budget checks; exact same-seed is preferred. The original
planner ranks and checks it again. No LLM calls, no new promotions on replay.
If nothing is applicable, safe stop is allowed. This pilot tests one level
of composite skill, not recursively composed macros, general-purpose
new executable skills, or proof of universally sufficient preconditions.

## Experiment

Fresh seeds under combined docking + object orientation perturbations
(part XY 0.06 m, part yaw 32 deg, dock XY 0.10 m, dock yaw 20 deg; no added
detector misses/noise). Existing simulator valid-scene sampling and motion
checks remain. These are distribution settings, not forced failure values.
Three acquisition missions by default. The experimental consult-first
policy asks the model after a native failure; local-only need not fail.
The normal V2.2 runtime remains local-first.

After acquisition, freeze the verified extended skill library and separately
replay each source seed that produced a verified extended skill. Then try two
fresh transfer seeds. Other seeds may fail or have no eligible recovery.
No claims of improvement over local-only, and no cherry-picking success rates.
Same-seed reuse is a repeatability demonstration; fresh-seed reuse is stronger
but remains limited to matching conditions. If no skill is learned, no replay
is launched, and zero is honestly reported. Unavailable/invalid LLM is allowed.

## Installation in Windows PowerShell

Extract the four additive files into C:\robot_research\simulation-v2.2.
Before running, check the IAM checkout location, ensure Ollama is running,
and confirm seeds 2303000--2303004 have not been used; if necessary choose
a new consecutive seed range before starting. Fold overlap is also checked.

```powershell
cd C:\robot_research\simulation-v2.2
$py = "C:\robot_research\ML-CARP\.venv\Scripts\python.exe"
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
& $py verify_release.py
& $py -m unittest test_extended_skill -v
& $py -u .\experiment_extended_skill.py run `
    --iam-root $iam `
    --experiment experiment_extended_skill1 `
    --seed-base 2303000 `
    --learn-scenes 3 `
    --transfer-scenes 2 `
    --model qwen3:1.7b `
    --timeout 120
```

Use a new experiment directory. All sources/attempts logged. The complete
experiment may take several minutes. Re-audit source evidence and every replay:

```powershell
& $py .\experiment_extended_skill.py verify experiment_extended_skill1
Get-Content .\experiment_extended_skill1\verified_extended_skills.json -Raw
```

Read summary_extended_skills.json: proposed_definitions,
verified_extended_skills, same_seed_reuse_successes, cross_seed_reuse_successes,
collisions, complete_and_verified, trials. A learned skill is not a demonstrated
reused skill until the replay is independently verified. Read the per-trial
logs for failures. All registry entries are reconstructed from native audited
source evidence on verify. A changed registry, protocol, or release file is
rejected.

Validation: three new tests including end-to-end mock acquisition, audited
persistence, same-seed replay, cross-seed replay without LLM, and rejection of
tampered/unsafe/failed evidence; all 198 original regression tests pass; all
269 shipped files verified unchanged. The mock adapter/model responses are
scripted test fixtures, not empirical simulation outcomes. Run the actual
PyBullet/Ollama experiment on Windows before claiming success.
