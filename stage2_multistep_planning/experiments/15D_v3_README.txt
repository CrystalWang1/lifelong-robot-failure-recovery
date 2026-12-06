Experiment 15D v3

v1 failure:
  float(dict) because native state objects were treated as raw numeric vectors.

v2 failure:
  state objects were converted to numpy arrays; existing Stage2 helpers expect
  dictionary-like/native states, causing string-index-on-array IndexError.

v3:
  preserves the native state representation throughout the planner and only
  reads/replaces one scalar feature inside a deep-copied state.

Copy:
  15D_decision_critical_feature_repair_diagnostic_v3.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15D_decision_critical_feature_repair_diagnostic_v3.py

If v3 still finds an unexpected backend structure, the first full traceback is
printed and all tracebacks are saved in experiment15D_v3_errors.csv.
