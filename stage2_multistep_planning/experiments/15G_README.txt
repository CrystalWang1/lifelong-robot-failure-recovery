Experiment 15G — Planner-Induced Rollout Adaptation

Copy 15G_planner_induced_rollout_adaptation.py to:
C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
cd C:\robot_research\robot_recovery_stage2_kb_value_search
.\.venv\Scripts\activate
py experiments\15G_planner_induced_rollout_adaptation.py

15G trains on states produced by the frozen Exp15B model during recursive depth-3
rollouts. Inputs are predicted current state + Exp15B predicted next state + action.
Targets are exact semantic next states for the same action prefix.

Default training seeds begin at 310027; held-out testing remains at 130027, so the
training and test seed ranges are separated.

Outputs include:
models\stage2_planner_induced_transition_exp15G.joblib
data\experiment15G_planner_induced_rollout_rows.csv
data\experiment15G_combined_training_rows.csv
results\experiment15G_transition_retention_summary.csv
results\experiment15G_depth3_ranking_summary.csv
results\experiment15G_live_depth3_summary.csv
