Experiment 15E v2 — schema fix

Why v1 failed:
The actual Experiment 15B transition CSV uses:
  s__<feature>   = current state
  sp__<feature>  = next state (s-prime)

v1 did not recognize sp__<feature> as the target column naming convention.
v2 explicitly maps every Stage2 target feature to sp__<feature> first.

Copy:
  15E_semantic_hybrid_transition_model_v2.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15E_semantic_hybrid_transition_model_v2.py

Expected early output should now show mappings such as:
  repeated_no_progress_flag -> sp__repeated_no_progress_flag
  no_progress_count -> sp__no_progress_count
  estimated_shift_m_filled -> sp__estimated_shift_m_filled
