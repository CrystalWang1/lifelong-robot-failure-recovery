Experiment 15I — History-Consistent Verified Replanning

Copy:
  15I_history_consistent_verified_replanning.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15I_history_consistent_verified_replanning.py

15I extends 15H by explicitly updating these temporal recovery-history fields
after every executed and verified action:
  last_action_changed_state
  no_progress_count
  repeated_no_progress_flag
  same_action_count

All other physical/semantic fields come from the exact post-execution simulator
state. Exact simulator state is used only AFTER execution, never to select the
current learned action.

Outputs:
  results\experiment15I_history_consistent_episodes.csv
  results\experiment15I_history_consistent_steps.csv
  results\experiment15I_history_consistent_summary.csv
  results\experiment15I_comparison_summary.csv
