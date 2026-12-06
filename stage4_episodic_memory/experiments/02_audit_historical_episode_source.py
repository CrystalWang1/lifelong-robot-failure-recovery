from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

DECISION_PATH = STAGE3 / "data" / "experiment14G_true_ood_decision_points.csv"
PAIRED_PATH = STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv"
OUT_JSON = STAGE4 / "results" / "experiment02_stage3_source_audit.json"


def find_candidates(columns, needles):
    out = []
    for c in columns:
        cl = c.lower()
        if all(n.lower() in cl for n in needles):
            out.append(c)
    return out


def main():
    STAGE4.joinpath("results").mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("STAGE 4 EXPERIMENT 02: AUDIT HISTORICAL EPISODE SOURCE")
    print("=" * 96)

    missing = [str(p) for p in [DECISION_PATH, PAIRED_PATH] if not p.exists()]
    if missing:
        print("STATUS: FAIL")
        print("Missing expected Stage 3 source file(s):")
        for p in missing:
            print(" -", p)
        print("\nDo not copy or rename files yet. Paste this output so the paths can be corrected.")
        raise SystemExit(1)

    d = pd.read_csv(DECISION_PATH)
    p = pd.read_csv(PAIRED_PATH)

    print(f"Decision-point file: {DECISION_PATH}")
    print(f"  rows={len(d)}, cols={len(d.columns)}")
    print(f"Paired-outcome file: {PAIRED_PATH}")
    print(f"  rows={len(p)}, cols={len(p.columns)}")

    print("\n--- DECISION-POINT COLUMNS ---")
    for i, c in enumerate(d.columns):
        print(f"{i:3d}: {c}")

    print("\n--- PAIRED-OUTCOME COLUMNS ---")
    for i, c in enumerate(p.columns):
        print(f"{i:3d}: {c}")

    shared = [c for c in d.columns if c in p.columns]
    print("\n--- EXACTLY SHARED COLUMNS ---")
    for c in shared:
        print(c)

    # Candidate identifiers and scientific fields. This does NOT assume a mapping yet.
    candidates = {
        "episode_id": sorted(set(
            find_candidates(d.columns, ["episode"]) +
            find_candidates(p.columns, ["episode"])
        )),
        "seed": sorted(set(
            find_candidates(d.columns, ["seed"]) +
            find_candidates(p.columns, ["seed"])
        )),
        "failure": sorted(set(
            find_candidates(d.columns, ["failure"]) +
            find_candidates(p.columns, ["failure"])
        )),
        "sequence": sorted(set(
            find_candidates(d.columns, ["sequence"]) +
            find_candidates(p.columns, ["sequence"])
        )),
        "best3_p": sorted(set(
            [c for c in d.columns if c.lower().endswith("best3_p")] +
            [c for c in p.columns if c.lower().endswith("best3_p")]
        )),
        "ik_failed": sorted(set(
            [c for c in d.columns if c.lower().endswith("ik_failed")] +
            [c for c in p.columns if c.lower().endswith("ik_failed")]
        )),
        "state_change_magnitude": sorted(set(
            [c for c in d.columns if "state_change_magnitude" in c.lower()] +
            [c for c in p.columns if "state_change_magnitude" in c.lower()]
        )),
        "estimated_shift": sorted(set(
            [c for c in d.columns if "estimated_shift" in c.lower()] +
            [c for c in p.columns if "estimated_shift" in c.lower()]
        )),
        "last_action_changed_state": sorted(set(
            [c for c in d.columns if "last_action_changed_state" in c.lower()] +
            [c for c in p.columns if "last_action_changed_state" in c.lower()]
        )),
        "keep_outcome": sorted(set(
            [c for c in p.columns if "keep" in c.lower() and ("success" in c.lower() or "outcome" in c.lower())]
        )),
        "replan_outcome": sorted(set(
            [c for c in p.columns if "replan" in c.lower() and ("success" in c.lower() or "outcome" in c.lower())]
        )),
        "gate_decision": sorted(set(
            [c for c in p.columns if "gate" in c.lower() and ("decision" in c.lower() or "choice" in c.lower())]
        )),
        "gate_success": sorted(set(
            [c for c in p.columns if "gate" in c.lower() and "success" in c.lower()]
        )),
        "oracle": sorted(set(
            [c for c in p.columns if "oracle" in c.lower()]
        )),
    }

    print("\n--- CANDIDATE FIELD MAPPINGS ---")
    for k, vals in candidates.items():
        print(f"{k}: {vals if vals else 'NONE FOUND'}")

    # Check likely one-to-one merge keys.
    merge_tests = {}
    for key in shared:
        if d[key].is_unique and p[key].is_unique:
            left = set(d[key].dropna().astype(str))
            right = set(p[key].dropna().astype(str))
            overlap = len(left & right)
            merge_tests[key] = {
                "decision_unique": True,
                "paired_unique": True,
                "overlap": overlap,
                "decision_nonnull": int(d[key].notna().sum()),
                "paired_nonnull": int(p[key].notna().sum()),
            }

    print("\n--- UNIQUE SHARED KEY CANDIDATES ---")
    if merge_tests:
        for key, rec in merge_tests.items():
            print(f"{key}: overlap={rec['overlap']}")
    else:
        print("No single exact shared unique key found.")

    # Save an audit report; no memory rows are written in Experiment 02.
    report = {
        "experiment": "02",
        "decision_path": str(DECISION_PATH),
        "paired_path": str(PAIRED_PATH),
        "decision_rows": len(d),
        "paired_rows": len(p),
        "decision_columns": list(d.columns),
        "paired_columns": list(p.columns),
        "shared_columns": shared,
        "candidate_mappings": candidates,
        "unique_shared_key_candidates": merge_tests,
        "status": "PASS_SOURCE_FOUND",
        "scientific_rule": (
            "Experiment 02 only audits the historical Stage 3 source. "
            "It does not insert any rows into Stage 4 memory."
        ),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nAudit saved: {OUT_JSON}")
    print("STATUS: PASS_SOURCE_FOUND")
    print("\nNext: use this audit to create an explicit, checked column mapping before importing")
    print("historical verified episodes into Stage 4 episodic memory.")


if __name__ == "__main__":
    main()
