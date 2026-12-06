Experiment 15E — Semantically Structured Hybrid Transition Model

Copy:
  15E_semantic_hybrid_transition_model.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15E_semantic_hybrid_transition_model.py

Scientific design:
- Exp15B transition stays frozen as the base world model.
- Train deployable correctors for:
    repeated_no_progress_flag -> classification
    no_progress_count -> classification
    estimated_shift_m_filled -> regression
- Correctors use only the base next-state prediction + chosen action.
- Compare Exp15B vs Exp15E vs exact-semantic ceiling on held-out depth-3 triples.
- Also report original-distribution transition retention.

Required local files:
  experiments\15A_burden_horizon_adaptation_v2.py
  experiments\15D_decision_critical_feature_repair_diagnostic_v4.py
  models\stage2_rollout_adapted_transition_exp15B.joblib
  models\stage2_residual_burden_model_exp15A.joblib
  data\experiment15B_combined_transition_training_rows.csv
