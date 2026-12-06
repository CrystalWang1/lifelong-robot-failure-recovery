from pathlib import Path

P = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning\experiments\10B_prospective_frozen_gate_validation.py")

if not P.exists():
    raise FileNotFoundError(P)

lines = P.read_text(encoding="utf-8").splitlines()

print("=" * 110)
print("STAGE 3 10B MERGE-SOURCE AUDIT — NO SIMULATION")
print("=" * 110)
print("File:", P)
print("Total lines:", len(lines))
print()

terms = [
    "merge(",
    "snapshot",
    "decision_points",
    "paired",
    "seed_set",
    "seed_base",
    "trial",
    "failure1",
    "Prospective snapshot/outcome merge",
]

hits = set()
for i, line in enumerate(lines, start=1):
    if any(t.lower() in line.lower() for t in terms):
        hits.add(i)

windows = []
for h in sorted(hits):
    a, b = max(1, h - 5), min(len(lines), h + 8)
    if not windows or a > windows[-1][1] + 1:
        windows.append([a, b])
    else:
        windows[-1][1] = max(windows[-1][1], b)

for a, b in windows:
    print("-" * 110)
    print(f"LINES {a}-{b}")
    print("-" * 110)
    for n in range(a, b + 1):
        print(f"{n:4d}: {lines[n-1]}")
    print()

print("=" * 110)
print("END AUDIT")
print("No files modified. No simulation rerun.")
print("=" * 110)
