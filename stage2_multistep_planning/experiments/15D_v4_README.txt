Experiment 15D v4 — optimized feature-repair diagnostic

Why v3 appeared to hang:
For every held-out episode, v3 ran the exact semantic transition tree separately
for 20 selectors (baseline + 18 feature repairs + exact ceiling). A depth-3
4-action tree has 84 exact transition calls, so v3 could perform ~1,680 exact
transition calls before finishing a SINGLE held-out case.

v4 builds the 84-node exact transition tree ONCE per held-out episode and caches
it. All 20 selectors reuse that same tree. It also prints progress after EVERY
held-out case.

Stop v3 with Ctrl+C.

Copy:
  15D_decision_critical_feature_repair_diagnostic_v4.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15D_decision_critical_feature_repair_diagnostic_v4.py
