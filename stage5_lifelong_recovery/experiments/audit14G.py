from pathlib import Path

P = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning\experiments\14G_true_ood_slip_frozen_gate_validation.py")
if not P.exists():
    raise FileNotFoundError(P)

lines = P.read_text(encoding="utf-8").splitlines()
terms = [
    "NEW_SEEDS", "NEW_SEED_BASES", "10B_prospective",
    "base.", "importlib", "OOD_MIN", "OOD_MAX",
    "main()", "slip", "patch", "experiment10B"
]

print("=" * 112)
print("STAGE 3 14G WRAPPER AUDIT — NO SIMULATION")
print("=" * 112)
print("File:", P)
print("Total lines:", len(lines))

hits = set()
for i, line in enumerate(lines, 1):
    if any(t.lower() in line.lower() for t in terms):
        hits.add(i)

windows = []
for h in sorted(hits):
    a, b = max(1, h-6), min(len(lines), h+10)
    if not windows or a > windows[-1][1] + 1:
        windows.append([a, b])
    else:
        windows[-1][1] = max(windows[-1][1], b)

for a, b in windows:
    print("\n" + "-" * 112)
    print(f"LINES {a}-{b}")
    print("-" * 112)
    for n in range(a, b+1):
        print(f"{n:4d}: {lines[n-1]}")

print("\n" + "=" * 112)
print("END AUDIT — no files modified; no simulation rerun.")
print("=" * 112)
