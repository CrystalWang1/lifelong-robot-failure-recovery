Experiment 15D v2

Why v2:
v1 failed on all 60 held-out cases because the semantic transition output was
not always a raw numeric vector; the script attempted float(dict). v2 adds
robust tuple/dict-aware state normalization before numeric conversion.

Copy:
  15D_decision_critical_feature_repair_diagnostic_v2.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15D_decision_critical_feature_repair_diagnostic_v2.py
