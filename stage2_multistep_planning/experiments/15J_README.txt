Experiment 15J — Direct Multi-Step Recovery Outcome Model

Copy:
  15J_direct_sequence_outcome_model.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15J_direct_sequence_outcome_model.py

15J directly predicts P(full recovery | current state/history, candidate 3-step sequence)
for all 64 candidate sequences and chooses the highest-probability sequence.

It does NOT recursively roll the learned transition model while scoring plans.

The recurring sklearn.utils.parallel.delayed warning is selectively suppressed.
Suppressing the warning itself does not materially improve runtime. Runtime should
improve mainly because 15J avoids recursive transition rollouts at inference, and
RandomForest training uses all CPU cores with n_jobs=-1.

Outputs:
  models\stage2_direct_sequence_outcome_exp15J.joblib
  results\experiment15J_training_sequence_labels.csv
  results\experiment15J_depth3_ranking_summary.csv
  results\experiment15J_live_depth3_summary.csv
  results\experiment15J_comparison_summary.csv
