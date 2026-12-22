# ML-CARP V2.3.1

## Final Simulation Research Milestone

ML-CARP V2.3.1 extends the validated V2.2 research
baseline with verified extended recovery skill
acquisition and autonomous cross-scene skill transfer.

## Architecture

- Frozen machine learning models
- Dynamic multi-step recovery planning
- Closed-loop selective replanning
- Bounded persistent episodic memory
- Selective LLM-assisted recovery discovery
- Verified composite skill acquisition
- Contract-checked cross-scene skill retrieval
- Autonomous reuse without additional LLM calls

## Final Extended Transfer Experiment

One verified four-action composite recovery skill
was frozen after acquisition in training seed 2303001.

The acquired skill consisted of:

1. REDOCK_BASE
2. REACQUIRE_OBJECT
3. REPLAN_ARM
4. RETRY_GRASP_YAW_ALIGNED

Four previously unseen scenes were evaluated.

| Metric | Result |
|---|---:|
| Frozen extended skills | 1 |
| Fresh transfer scenes | 4 |
| Successful missions | 3/4 |
| Successful selected-skill reuses | 3/3 |
| Additional LLM calls | 0 |
| Collisions | 0 |
| Unsafe actions | 0 |

The three successful transfers occurred beyond the
legacy geometry range.

In the remaining scene, no compatible skill was
selected and the mission was unsuccessful.

## Regression Validation

- Test executions: 431
- Failures: 0
- Errors: 0
- Execution time: 42.502 seconds
- Exit code: 0

The regression count includes repeated executions
of some imported test classes.

## External Simulation Dependency

The complete regression suite requires access to
the original IAM-MiR250-UR5e-IsaacSim project,
including its mission.frames and mission.layout
modules.

Add the IAM project root to PYTHONPATH before
running the complete regression suite.

## Research Limitations

The extended transfer experiment demonstrates
feasibility rather than comparative superiority.
It evaluates one acquired skill in four fresh scenes
without a matched local-only control group.

Physical robot validation remains a subsequent
research phase.

## Next Milestone

V3.0: Hiwonder physical robot integration.
