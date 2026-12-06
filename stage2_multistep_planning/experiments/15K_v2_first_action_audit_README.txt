15K-v2 First-Action Sanity Audit

Purpose
-------
Verify that the corrected 15K-v2 experiment really preserved the frozen 15J
H=3 decision on the same held-out seeds.

It compares:
  results\experiment15J_depth3_ranking_detail.csv
      column: chosen_a1

against:
  results\experiment15K_v2_live_episodes.csv
      column: selected_action1

Copy:
  15K_v2_first_action_audit.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15K_v2_first_action_audit.py

Outputs:
  results\experiment15K_v2_first_action_audit_detail.csv
  results\experiment15K_v2_first_action_audit_summary.csv

Interpretation:
  PASS requires exact agreement on every matched held-out seed.
