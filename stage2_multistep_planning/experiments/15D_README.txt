Stage 2 Experiment 15D — Decision-Critical Feature Repair Diagnostic

Copy 15D_decision_critical_feature_repair_diagnostic.py to:
C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
cd C:\robot_research\robot_recovery_stage2_kb_value_search
.\.venv\Scripts\activate
py experiments\15D_decision_critical_feature_repair_diagnostic.py

The script tests all 18 features one at a time using oracle counterfactual repair,
then live-validates baseline, the best 3 feature repairs, and exact-transition ceiling.
It requires your existing Exp15A, Exp15B model files and Exp15C-era codebase.
