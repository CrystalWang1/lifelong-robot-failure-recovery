# ML-CARP V0.8A1 — persistent memory compatibility repair

Extract the four Python files into the existing ML-CARP directory, alongside V0.7D and V0.8A. No model retraining or changes to robot skills, motion guards, or beam search are needed.

The original V0.4 controller assumes Memory.records yields (State, Skill, State, bool). V0.8A instead exposed JSON dictionaries; it could therefore fail while serializing the recovery episode even after actions had executed. V0.8A1 uses JSON internally but restores the public tuple contract, including after reopening the memory in a fresh process. The on-disk record structure is unchanged. A new memory scope version prevents mixing interrupted pilot records with the repaired run. The runner now validates the single trial row and shows the last 80 lines of child output on failure.

Keep dataset_v08a_pilot6 as evidence; do not resume it or reuse its memory. Use a fresh dataset.

From Windows PowerShell in C:\robot_research\ML-CARP:

```powershell
$iam = "C:\robot_research\IAM-MiR250-UR5e-IsaacSim\IAM-MiR250-UR5e-IsaacSim"
.\.venv\Scripts\python.exe test_v08a1.py
.\.venv\Scripts\python.exe -u run_v08a1.py `
    --iam-root $iam `
    --dataset dataset_v08a1_pilot6 `
    --per-family 6 `
    --seed 2200000
```

The first effective seed is 2210000 because perception is the second family. Each run should report exit=0 trial=True; this indicates a recorded mission, not necessarily a successful mission.

If it fails, retain console.txt and inspect the printed child traceback. The V0.8A runner error alone did not establish the exact cause of the Windows failure; this patch addresses a definite code defect. Local regression tests cover the real State and Skill classes and the original log expression without loading a model. XGBoost inference and the complete PyBullet run were not available for local testing.

Memory audit:

```powershell
Get-ChildItem .\dataset_v08a1_pilot6 -Recurse -Filter console.txt | Select-String "V08A1 MEMORY"
if (Test-Path .\dataset_v08a1_pilot6\memory.json) {
    $m = Get-Content .\dataset_v08a1_pilot6\memory.json -Raw | ConvertFrom-Json
    $m.records.Count
    $m.records | Group-Object { $_.action.name } | Select-Object Name, Count
    $m.records | Group-Object ok | Select-Object Name, Count
}
```

A mission without recovery may add no experience. Memory reflects verified safe action outcomes and failures, with a 100-record bound. It adjusts existing local action scores; this pilot establishes persistence and integration, not a measured advantage of adaptation.
