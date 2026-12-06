Experiment 15H — Closed-Loop Verified-State Replanning

Purpose:
Test receding-horizon recovery planning:
  plan ahead -> execute one action -> verify actual state -> replan

Primary comparison:
  prior open-loop Exp15B / Exp15G
  vs closed-loop Exp15B / Exp15G with verified simulator-state feedback

Important boundary:
The exact semantic simulator state is used only AFTER the chosen action is executed,
to re-ground the next planning root. It is not used by the learned planner to choose
the current action. This is a controlled diagnostic of closed-loop replanning, not
yet a noisy sensor/hardware validation.

Copy 15H_closed_loop_verified_replanning.py to:
C:\robot_research\robot_recovery_stage2_kb_value_search\experiments\

Run:
cd C:\robot_research\robot_recovery_stage2_kb_value_search
.\.venv\Scripts\activate
py experiments\15H_closed_loop_verified_replanning.py

Primary endpoint:
Full recovery within the same 3-action budget on the same held-out seed design as Exp15G.
