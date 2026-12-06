from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")
CLONE = ROOT / "_experiment6D02_final_clone"

paths = {
    "snapshots_jsonl": ROOT / "results" / "experiment6D02_final_snapshots.jsonl",
    "flat_csv": ROOT / "data" / "experiment6D02_final_decision_points.csv",
    "merged_csv": ROOT / "data" / "experiment6D02_final_paired.csv",
    "seed_manifest": ROOT / "results" / "experiment6D02_final_seed_manifest.json",
    "slip_log": ROOT / "results" / "experiment6D02_final_runtime_slip.jsonl",
    "clone_15L_episodes": CLONE / "results" / "experiment15L_multiseed_paired_episodes.csv",
    "clone_15L_errors": CLONE / "results" / "experiment15L_multiseed_errors.csv",
    "clone_15L_per_seed": CLONE / "results" / "experiment15L_multiseed_per_seed_summary.csv",
}

print("=" * 120)
print("STAGE 6D-02 INTERMEDIATE-FILE AUDIT")
print("=" * 120)

for name, p in paths.items():
    print(f"\n{name}")
    print(" path:", p)
    print(" exists:", p.exists())
    if not p.exists():
        continue
    print(" bytes:", p.stat().st_size)
    if p.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(p)
            print(" rows:", len(df))
            print(" columns:", list(df.columns))
            for cols in [
                ["seed_set", "trial", "seed"],
                ["seed", "trial"],
                ["seed"],
            ]:
                if all(c in df.columns for c in cols):
                    print(f" unique {cols}:", len(df.drop_duplicates(cols)))
                    print(f" duplicate rows by {cols}:", int(df.duplicated(cols).sum()))
                    break
        except Exception as e:
            print(" csv read error:", repr(e))
    elif p.suffix.lower() == ".jsonl":
        lines = [x for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        print(" nonempty lines:", len(lines))
        good = 0
        keys = None
        for line in lines:
            try:
                obj = json.loads(line)
                good += 1
                if keys is None and isinstance(obj, dict):
                    keys = list(obj.keys())
            except Exception:
                pass
        print(" valid json lines:", good)
        if keys is not None:
            print(" first-record keys:", keys)
    elif p.suffix.lower() == ".json":
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            print(" top-level keys:", list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__)
        except Exception as e:
            print(" json read error:", repr(e))

print("\n" + "=" * 120)
print("CLONE RESULTS DIRECTORY")
print("=" * 120)
res = CLONE / "results"
if res.exists():
    for p in sorted(res.glob("*")):
        print(p.name, p.stat().st_size)
else:
    print("Clone results directory missing.")

print("\nSTATUS: AUDIT_COMPLETE")
