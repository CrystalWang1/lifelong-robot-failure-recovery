Experiment 15F — Joint Recovery-State Transition Model

Copy:
  15F_joint_recovery_state_transition.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15F_joint_recovery_state_transition.py

Hypothesis:
Experiment 15E failed because independently accurate feature corrections did
not preserve joint recovery-state coherence. 15F trains one multi-output random
forest to predict six recovery-progress variables together.

Joint outputs:
  repeated_no_progress_flag
  no_progress_count
  estimated_shift_m_filled
  last_action_changed_state
  state_change_magnitude
  ik_failed

Inference uses only:
  current 18-feature state
  frozen Exp15B next-state prediction
  chosen action

No exact future state is used by the learned 15F model.

Main outputs:
  models\stage2_joint_recovery_state_transition_exp15F.joblib
  results\experiment15F_transition_retention_summary.csv
  results\experiment15F_depth3_ranking_summary.csv
  results\experiment15F_live_depth3_summary.csv
