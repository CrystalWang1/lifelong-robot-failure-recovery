# ML-CARP V2.2 — Simulation research release

**Status:** research software, simulation only. This consolidated snapshot contains
the V2.1 recovery runtime and V2.2 selective-LLM comparison experiment. It is
intended for review on a new Git branch; it is not a physical-robot release.

## Architecture

- Native recovery and frozen offline models control normal operation.
- The local symbolic planner builds ordered, bounded sequences using registered
  primitive skills and live preconditions. The LLM may suggest capability
  mechanisms/support concepts; it cannot issue motor commands, define new
  executable primitives, or bypass local checks.
- In normal local-first operation, the model is optional. Invalid/declined/
  unavailable model answers can fall back to independent local alternatives.
- Coordinator retains execution authority; native safety checks, geometry,
  freshness, budgets, effects and verification remain in the existing code.
- Successful verified composites can be retained and routed on future failures.
  A failed action or unsuccessful mission is not promoted. The test library is
  frozen for the matched experiment. Robust consensus failure can safely stop.

## Entry points

| File | Use |
|---|---|
| iam_carp_v21.py | Operational simulation (local-first default) |
| verify_v21.py | Single-mission audit |
| continual_v22.py | Matched three-arm research evaluation |
| verify_continual_v22.py | Experiment audit and comparison |
| run_regression.py | Selected automated mocked regression suite |
| verify_release.py | Snapshot integrity check |

Historical modules are retained at their original relative paths because
imports, dynamic dispatch and frozen model checks depend on those names.
Historical READMEs are in docs/history. Do not run old scripts as the current
entry point; their commands refer to their historical patch installation.
Model artifacts and fold files are included unchanged from the saved source.
No prior run dataset, personal machine environment, learned mission history,
or third-party IAM source is bundled. The library starts empty in each
experiment by design.

## Windows PowerShell

Extract this folder alongside (not on top of) the working ML-CARP installation.
Use Python 3.12 and a separately installed compatible IAM simulation checkout.
The existing Windows virtual environment can be reused without copying it.

```powershell
cd C:\robot_research\simulation-v2.2
$py = "C:\robot_research\ML-CARP\.venv\Scripts\python.exe"
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
& $py verify_release.py
& $py run_regression.py
```

If using a new environment, install the IAM project's own dependencies and
`requirements-sim.txt`; dependency ranges are inherited from prior releases,
not a tested Windows lockfile. Ollama is optional for normal local-only
operation; use the installed qwen2.5:7b model for the comparison.

### Local-first smoke simulation (no LLM)

Use unique output directories for every run.

```powershell
& $py -u iam_carp_v21.py `
  --iam-root $iam `
  --dataset dataset_release_smoke_1 `
  --scenario perception `
  --seed 2300102 `
  --provider local `
  --assist-after 0 `
  --assist-rounds 2
& $py verify_v21.py dataset_release_smoke_1
```

This is a development regression, not held-out evidence. Safe failure is
allowed: audit collision counts, authority and verification; do not require
all perception missions to succeed.

### Matched V2.2 pilot reproduction

```powershell
& $py -u continual_v22.py `
  --iam-root $iam `
  --experiment experiment_release_v22_1 `
  --families yaw dock perception `
  --seed-base 2300500 `
  --train-per-family 2 `
  --test-per-family 1 `
  --consultation-policy consult-first `
  --llm-model qwen2.5:7b `
  --llm-timeout 120
& $py verify_continual_v22.py experiment_release_v22_1
```

This repeats previously observed pilot seeds; not fresh holdout. Consult-first
is an experimental ablation and not the default operational policy. Use
local-first for selective operational experiments. For a larger new experiment,
preregister fresh seeds after checking all prior experiments, retain all failures,
and do not tune the policy on the test seeds. See docs/README_V21.md and
docs/README_V22.md for more details.

## Evidence and limitations

See evidence/PILOT.md and evidence/REGRESSION.txt. The pilot was provided
from the user's Windows environment; raw datasets are not included, so
the summary is not a substitute for independently re-auditing those runs.
The clean-package automated tests use mocked robot/model responses; neither
live PyBullet/Ollama nor physical Hiwonder behavior is certified by them.
No claim of a new low-level motor skill, superior mission success, or
collision-free physical operation follows from the pilot.

## Git review

See docs/GITHUB_REVIEW.md. The existing Stage 1–7 repository remains unchanged.
No license has been selected here; review authorship and third-party licensing
before making code/model artifacts publicly available.

---

## Latest Research Milestone: ML-CARP V2.3.1

V2.3.1 completes the simulation research phase with
verified extended recovery skill acquisition and
autonomous cross-scene skill transfer.

### Key Results

- 431/431 complete regression test executions passed.
- One verified extended recovery skill acquired and frozen.
- Three successful missions in four previously unseen scenes.
- Three successful reuses when the acquired skill was selected.
- Zero additional LLM calls during transfer.
- Zero collisions and zero unsafe actions during transfer.

### Documentation and Evidence

- [V2.3.1 Release Documentation](docs/README_V231.md)
- [Extended Skill Acquisition](README_EXTENDED_SKILL.md)
- [Extended Skill Transfer](README_EXTENDED_TRANSFER.md)
- [LLM-Assisted Discovery](README_LLM_DISCOVERY.md)
- [LLM-Assisted Rescue](README_LLM_RESCUE.md)
- [Verified Transfer Results](evidence/V2.3.1/verification.json)
- [Complete Transfer Evidence](evidence/V2.3.1/extended_transfer/)
- [Repository Regression Results](evidence/V2.3.1/regression_repository.txt)

### Release Validation

    python verify_release.py
    python run_regression.py

The extended transfer experiment demonstrates feasibility.
Comparative effectiveness and physical robot validation
remain subjects of subsequent research.

Next milestone: V3.0 Hiwonder physical robot integration.
