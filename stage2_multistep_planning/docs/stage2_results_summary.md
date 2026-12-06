# Stage 2 Frozen Results Summary

## Core architecture

**KB remembers. Value generalizes. Search plans/composes. History estimates latent recovery state. Execution validates.**

## Headline empirical progression

- Experiment 07 transition-aware search: **100.0%** vs myopic value greedy **40.0%**.
- Experiment 08 oracle-order search: **100.0%**; observation-only search: **51.0%**.
- Experiment 09 history-aware search: **80.0%**.
- Experiment 10 history-aware + original value: **80.0%**; history-aware + transition-adapted value: **100.0%**.

## Experiment 10 retention gate

- Primitive replay states: **28**
- Original value accuracy: **100.0%**
- Adapted value accuracy: **100.0%**
- Retention gate: **PASS**

## Paper-ready interpretation

Stage 2 progresses from validated memory retrieval to learned recovery-value/compatibility, transition-aware search, temporal latent-state estimation, and verification-gated transition adaptation. The oracle-order ablation showed that instantaneous features did not consistently identify which active failure should be handled first. Temporal history repaired first-step ordering, while verified post-transition experience repaired the remaining second-stage value-distribution shift. The final history-aware, transition-adapted system matched the oracle planning ceiling on held-out controlled live-simulator compound tasks.

## Important scope boundaries

- Experiment 05 establishes zero-shot composability, not search advantage, because its score factorizes.
- Experiment 06 is a controlled symbolic transition benchmark with privileged ordered latent-state information.
- Experiments 07–10 use one continuous PyBullet world, but jam and IK remain controlled semantic fault latches.
- Post-grasp object loss is a displacement-based proxy, not contact-rich grasp/slip physics.
- Positive transition examples are execution-verified; alternative-action negatives are ontology-derived.
- Therefore describe the learned model as recovery value/compatibility, not fully empirical P(success|state, action).
- The 100% results apply to the controlled four-mechanism ontology and tested simulator distribution, not universal robot recovery.

## Recommended next phase

Freeze Experiments 01–10 as the Stage 2 core. Further work should emphasize robustness or transfer: sensor noise, wider perturbations, unseen compounds, higher-fidelity simulation, or hardware.

Frozen manifest contains **8** hashed artifacts.
