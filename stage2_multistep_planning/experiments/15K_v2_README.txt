Experiment 15K-v2 — Context-Preserving Direct Outcome Replanning

Corrects the representation problem in original 15K.

Key design:
- H=3 uses the frozen Exp15J model directly.
- H=3 uses the exact same feature construction as Exp15J.
- H=2/H=1 preserve Exp15J temporal/context features.
- H=2/H=1 additionally receive verified post-action state + executed-action prefix.
- No recursive transition rollout for plan scoring.
- No manual patching of temporal state fields.

Critical sanity gate:
First action on the same 60 held-out seeds must match Exp15J exactly.

Copy:
  15K_v2_context_preserving_direct_outcome_replanning.py
to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15K_v2_context_preserving_direct_outcome_replanning.py

Required:
  models\stage2_direct_sequence_outcome_exp15J.joblib
  results\experiment15J_live_depth3_episodes.csv

Outputs:
  models\stage2_context_preserving_direct_outcome_exp15K_v2.joblib
  results\experiment15K_v2_training_sequence_labels.csv
  results\experiment15K_v2_live_episodes.csv
  results\experiment15K_v2_live_steps.csv
  results\experiment15K_v2_live_summary.csv
