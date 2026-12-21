# ML-CARP V0.1
Python prototype; no physical robot commands. Python 3.10+ recommended.

Windows PowerShell, after extracting the archive into C:\robot_research:

```powershell
cd C:\robot_research\ML-CARP
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe carp.py demo
.\.venv\Scripts\python.exe -m unittest -v
# Optional: regenerate the offline model
.\.venv\Scripts\python.exe carp.py train
```

The bundled model is trained on 12,000 synthetic state-action samples. The mock environment uses hand-defined stochastic success probabilities and symbolic transitions, not physics. The planner searches up to five actions with beam width eight, ranking by negative log predicted action success plus action cost. These scores are not calibrated end-to-end recovery probabilities. The controller verifies each action and uses deterministic KEEP/REPLAN, not a trained gate. Memory stores up to 100 verified positive and negative outcomes in RAM across episodes; it does not persist across restarts. The model is not updated during deployment. Goal is successful grasp, not full task resumption.

Next: implement RobotAdapter using existing Isaac Sim observations and actual skill execution; define sensor-based verification, unknown states, platform-specific feasibility, asynchronous cancellation, timeouts and independent safety interlocks before physical deployment. Replace synthetic training data with actual simulation trajectories and validate on held-out platforms. Do not deploy this mock prototype on hardware as-is.
