Experiment 15L — Final Multi-Seed Robustness Validation

Purpose
-------
Final robustness validation of the two strongest frozen Stage 2 methods:

  15J    direct whole-plan outcome scoring, open loop
  15K-v2 direct outcome scoring + verified receding-horizon replanning

Default:
  5 NEW independent seed bases
  x 12 ordered triple conditions
  x 5 trials
  = 300 paired held-out episodes

No retraining occurs.

The script reports:
  - success by seed set
  - mean/SD/min/max success across seed sets
  - paired win/loss counts
  - exact two-sided McNemar/binomial p-value
  - step-clear rates
  - runtime

Copy:
  15L_final_multiseed_robustness_validation.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15L_final_multiseed_robustness_validation.py

Default held-out seed bases:
  230027 330027 530027 730027 830027

These avoid the 15J training base 410027 and 15K-v2 training base 610027.

Main outputs:
  results\experiment15L_multiseed_paired_episodes.csv
  results\experiment15L_multiseed_per_seed_summary.csv
  results\experiment15L_multiseed_aggregate_summary.csv
  results\experiment15L_multiseed_paired_comparison.csv
