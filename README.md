# Lifelong Robot Failure Recovery

The research and code for verified robot failure recovery, multi-step planning, selective replanning, episodic memory, continual learning, open-world adaptation, and selective assistance.

## Research Program

The project contains seven stages:

1. Verified recovery skills
2. Multi-step recovery planning
3. Selective KEEP-vs-REPLAN decisions
4. Episodic recovery memory
5. Lifelong continual recovery
6. Open-world transfer and adaptation
7. Long-horizon integrated autonomy

## Final Long-Horizon Result

- Frozen Stage 4: 83.33%
- First autonomous recovery: 91.17%
- Final recovery: 91.67%
- Oracle: 91.67%
- Gap to oracle: 0.00 percentage points
- Teacher call rate: 8.83%
- Maximum memory: 100 episodes

## Planned papers

### Paper 1
Verification-Gated Robot Failure Recovery with Multi-Step Planning and Selective Replanning

Stages 1-3.

### Paper 2
Lifelong Open-World Robot Failure Recovery with Verified Episodic Memory and Selective Assistance

Stages 4-7.

## Repository Structure

- `stage1_verified_recovery/`
- `stage2_multistep_planning/`
- `stage3_selective_replanning/`
- `stage4_episodic_memory/`
- `stage5_lifelong_recovery/`
- `stage6_open_world_transfer/`
- `stage7_lifelong_autonomy/`
- `docs/`

## Status

Simulation research is complete and frozen.

Next phase: physical robot validation and manuscript preparation.
