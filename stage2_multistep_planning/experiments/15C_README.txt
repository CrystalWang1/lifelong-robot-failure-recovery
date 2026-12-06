Stage 2 Experiment 15C

Copy:
  15C_search_objective_exact_transition_diagnostic.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Then run from the Stage2 project:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15C_search_objective_exact_transition_diagnostic.py

The script automatically re-runs under the Stage1 Python if PyBullet is not
available in the Stage2 venv.

What it tests:
A) learned Exp15B transition + original Exp12 burden
B) learned Exp15B transition + adapted Exp15A burden
C) exact semantic transition + adapted Exp15A burden

This both audits the burden-model wiring and isolates whether the remaining
depth-3 failure is due to learned transition error or downstream search scoring.
