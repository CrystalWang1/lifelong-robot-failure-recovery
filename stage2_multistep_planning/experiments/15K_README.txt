Experiment 15K — Variable-Horizon Direct Outcome + Verified Replanning

Copy:
  15K_variable_horizon_direct_outcome_replanning.py

to:
  C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
  cd C:\robot_research\robot_recovery_stage2_kb_value_search
  .\.venv\Scripts\activate
  py experiments\15K_variable_horizon_direct_outcome_replanning.py

15K trains separate H=3, H=2, and H=1 direct outcome classifiers.
At each live step it scores remaining-horizon plans, executes only the first
action, verifies the actual outcome, re-grounds to the exact post-execution
semantic state, and replans.

Unlike 15H/15I, it uses no recursive learned transition rollout for plan scoring
and does not manually patch temporal state fields. It represents recovery history
explicitly through the executed action prefix.

The recurring sklearn parallel warning is selectively suppressed. Suppressing the
warning itself does not materially speed execution.
