"""
Diagnose Experiment 03 local-action/local-success semantics.

Run from Stage 2 project root:
    py experiments\03b_diagnose_live_result_semantics.py

This reads Experiment 03's saved raw result JSON and prints the first
TRANSIENT_ACTUATOR_JAM row for each selector, including all fields containing
'action', 'success', 'teacher', 'forced', 'error', 'state', or 'task'.

It does not run PyBullet and does not modify any results.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "experiment03_live_matched_episodes.csv"


def main():
    if not CSV.exists():
        raise FileNotFoundError(f"Missing Experiment 03 output:\n  {CSV}")

    df = pd.read_csv(CSV)

    print("=" * 120)
    print("EXPERIMENT 03 RESULT-SEMANTICS DIAGNOSTIC")
    print("=" * 120)
    print(f"Input: {CSV}")
    print()

    jam = df.loc[
        df["failure_family"].astype(str).eq("TRANSIENT_ACTUATOR_JAM")
    ].copy()

    if jam.empty:
        raise RuntimeError("No TRANSIENT_ACTUATOR_JAM rows found.")

    for selector in ["stage1_xgb", "kb_nn1", "kb_weighted_topk"]:
        g = jam.loc[jam["selector"].astype(str).eq(selector)]
        if g.empty:
            continue

        row = g.iloc[0]

        print("-" * 120)
        print(f"SELECTOR: {selector}")
        print(f"selected_action column: {row.get('selected_action')}")
        print(f"selection_correct:       {row.get('selection_correct')}")
        print(f"local_execution_success: {row.get('local_execution_success')}")
        print(f"success source field:    {row.get('local_success_source_field')}")
        print()

        raw = row.get("raw_result_json", "")

        try:
            obj = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
        except Exception as exc:
            print(f"Could not parse raw_result_json: {type(exc).__name__}: {exc}")
            print(raw)
            continue

        interesting = {}
        keywords = [
            "action", "success", "teacher", "forced", "error",
            "task", "state", "failure", "local", "final",
        ]

        for k, v in obj.items():
            lk = str(k).lower()
            if any(word in lk for word in keywords):
                interesting[k] = v

        for k in sorted(interesting):
            print(f"{k}: {interesting[k]!r}")

        print()
        print("ALL RAW KEYS:")
        print(", ".join(sorted(map(str, obj.keys()))))
        print()

    print("=" * 120)
    print("DIAGNOSTIC CHECK")
    print("=" * 120)

    bad = jam.loc[
        jam["selection_correct"].eq(0)
        & jam["local_execution_success"].eq(1)
    ]

    print(
        f"Jam rows with WRONG selected action but local_execution_success=1: "
        f"{len(bad)}/{len(jam)}"
    )

    if len(bad):
        print(
            "This means Experiment 03's current success extraction is not yet "
            "a valid action-specific recovery-success measure. Do NOT use the "
            "1.0 execution-success result scientifically until the raw Stage 1 "
            "field semantics are resolved."
        )


if __name__ == "__main__":
    main()
