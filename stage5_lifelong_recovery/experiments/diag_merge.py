from __future__ import annotations

from pathlib import Path
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

SEARCH_ROOTS = [
    STAGE5 / "_experiment5A03_moderate_shift_stage2_clone",
    STAGE5 / "data",
    STAGE5 / "results",
    STAGE3 / "data",
    STAGE3 / "results",
]

KEY_CANDIDATES = [
    ["seed", "trial", "failure1", "failure2", "failure3"],
    ["seed_base", "seed", "trial", "failure1", "failure2", "failure3"],
    ["seed", "failure1", "failure2", "failure3"],
    ["seed_base", "failure1", "failure2", "failure3"],
]

def main():
    print("=" * 110)
    print("STAGE 5A-03 MODERATE-SHIFT MERGE DIAGNOSTIC — NO SIMULATION RERUN")
    print("=" * 110)

    files = []
    seen = set()
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            key = str(p.resolve()).lower()
            if key not in seen:
                seen.add(key)
                files.append(p)

    records = []
    for p in sorted(files):
        try:
            df = pd.read_csv(p)
        except Exception:
            continue

        cols = set(df.columns)
        relevant = (
            "snapshot" in p.name.lower()
            or "paired" in p.name.lower()
            or {"failure1", "failure2", "failure3"}.issubset(cols)
            or "frozen_gate_choice" in cols
        )
        if not relevant:
            continue

        print()
        print("-" * 110)
        print(p)
        print(f"rows={len(df)}  cols={len(df.columns)}")

        if "seed_base" in df.columns:
            vals = pd.to_numeric(df["seed_base"], errors="coerce").dropna()
            if len(vals):
                print("seed_bases:", sorted(set(vals.astype(int))))

        useful = [c for c in [
            "seed_set","seed_base","seed","trial",
            "failure1","failure2","failure3",
            "frozen_gate_choice","frozen_gate_success","oracle_success"
        ] if c in df.columns]
        print("key-ish columns:", useful)

        for keys in KEY_CANDIDATES:
            if all(k in df.columns for k in keys):
                dup = int(df.duplicated(keys, keep=False).sum())
                unique = int(df.drop_duplicates(keys).shape[0])
                print(f"keys={keys}: unique={unique}, rows_in_duplicate_groups={dup}")

        records.append((p, df))

    print()
    print("=" * 110)
    print("PAIRWISE MERGE CHECKS")
    print("=" * 110)

    for i, (p1, d1) in enumerate(records):
        for j, (p2, d2) in enumerate(records):
            if j <= i:
                continue

            n1 = p1.name.lower()
            n2 = p2.name.lower()
            looks_like_pair = (
                (("snapshot" in n1) or ("decision" in n1) or ("points" in n1))
                and (("paired" in n2) or ("outcome" in n2))
            ) or (
                (("snapshot" in n2) or ("decision" in n2) or ("points" in n2))
                and (("paired" in n1) or ("outcome" in n1))
            )
            if not looks_like_pair:
                continue

            for keys in KEY_CANDIDATES:
                if all(k in d1.columns for k in keys) and all(k in d2.columns for k in keys):
                    m = d1.merge(d2, on=keys, how="inner", suffixes=("_A","_B"))
                    print()
                    print(f"{p1.name} ({len(d1)}) + {p2.name} ({len(d2)})")
                    print(f"ON {keys} => merged rows: {len(m)}")
                    if len(m) != 180:
                        print(
                            " unique-left=",
                            d1.drop_duplicates(keys).shape[0],
                            " unique-right=",
                            d2.drop_duplicates(keys).shape[0],
                        )
                    else:
                        print("*** EXACT 180-ROW MERGE FOUND ***")

    print()
    print("=" * 110)
    print("DONE — no files modified; no simulation rerun.")
    print("Paste the full output back into ChatGPT.")
    print("=" * 110)

if __name__ == "__main__":
    main()
