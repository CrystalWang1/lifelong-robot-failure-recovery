#!/usr/bin/env python
"""
Stage 3 Experiment 06 — Merge Verified Decision State with KEEP/REPLAN Outcomes
=============================================================================

Purpose
-------
Experiment 05E successfully captured 300 verified post-action-1 snapshots while
reproducing the frozen Stage 2 benchmark exactly.

This script now merges those 300 decision-point snapshots with the frozen
episode-level KEEP-vs-REPLAN outcomes from Stage 2 and constructs a
leakage-controlled Stage 3 modeling table.

Important scientific rule
-------------------------
The selector must use only information available AFTER action 1 is verified
and BEFORE the robot chooses KEEP_PLAN versus REPLAN.

Therefore this script:
- uses seed + failure triple only as merge/provenance keys;
- excludes failure identities from predictive features (privileged simulator
  knowledge, not robot-observable state);
- excludes all final success/oracle/outcome columns;
- excludes obvious future-step variables;
- retains post-action state/history and planner information as candidate
  predictors;
- does NOT train the classifier yet.

Inputs
------
Stage 3:
    data/experiment05E_decision_point_flat.csv

Frozen Stage 2:
    results/experiment15L_multiseed_paired_episodes.csv

Outputs
-------
data/experiment06_merged_decision_outcomes.csv
data/experiment06_gate_training_table.csv
results/experiment06_feature_classification.csv
results/experiment06_merge_summary.json

Run
---
python experiments\\06_merge_decision_state_with_oracle.py --show-features
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

SNAPSHOT_PATH = STAGE3_ROOT / "data" / "experiment05E_decision_point_flat.csv"
PAIRED_PATH = STAGE2_ROOT / "results" / "experiment15L_multiseed_paired_episodes.csv"

DATA_DIR = STAGE3_ROOT / "data"
RESULTS_DIR = STAGE3_ROOT / "results"

# Merge-only privileged keys.
PAIRED_KEY_COLS = ["seed", "failure1", "failure2", "failure3"]

# Final-outcome / target leakage.
LEAKAGE_PATTERNS = [
    r"success",
    r"outcome",
    r"oracle",
    r"correct",
    r"ground_truth",
    r"target",
    r"reward",
    r"final_",
    r"stage3_selective_label",
    r"stage3_oracle_action",
    r"stage3_decision_critical",
]

# Future-step information not available at the KEEP-vs-REPLAN choice.
FUTURE_PATTERNS = [
    r"step2",
    r"step_2",
    r"step3",
    r"step_3",
    r"clear2",
    r"clear3",
    r"a2",
    r"a3",
    r"best2",
    r"best1",
    r"horizon2",
    r"horizon1",
]

# Privileged simulator truth / episode identity. Keep in merged file for audit,
# but not in model input.
PRIVILEGED_PATTERNS = [
    r"(^|[._])seed($|[._])",
    r"seed_base",
    r"seed_set",
    r"trial",
    r"failure1",
    r"failure2",
    r"failure3",
    r"triple",
    r"snapshot_id",
    r"captured_utc",
    r"source_file",
]

# Plausible decision-time predictors.
SAFE_PATTERNS = [
    r"episode_state",
    r"state",
    r"history",
    r"context",
    r"no_progress",
    r"same_action",
    r"last_action_changed",
    r"state_change",
    r"estimated_shift",
    r"shift_measurement",
    r"ik_failed",
    r"visibility",
    r"valid_depth",
    r"perception_confidence",
    r"clearance",
    r"blockage",
    r"lidar",
    r"observed_base_error",
    r"burden",
    r"best3",
    r"sequence",
    r"plan",
    r"score",
    r"prob",
    r"margin",
    r"confidence",
    r"horizon",
    r"a1",
    r"first_action",
    r"selected_action",
    r"clear1",
    r"fault_cleared",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshots", type=Path, default=SNAPSHOT_PATH)
    p.add_argument("--paired", type=Path, default=PAIRED_PATH)
    p.add_argument("--show-features", action="store_true")
    return p.parse_args()


def norm(x: str) -> str:
    s = str(x).strip().lower()
    s = re.sub(r"[^a-z0-9\[\].]+", "_", s)
    return s.strip("_")


def find_col(df: pd.DataFrame, exact_candidates):
    lookup = {norm(c): c for c in df.columns}
    for c in exact_candidates:
        nc = norm(c)
        if nc in lookup:
            return lookup[nc]
    return None


def find_snapshot_keys(df: pd.DataFrame):
    seed = find_col(df, [
        "local.seed", "seed", "local_seed",
    ])

    f1 = find_col(df, [
        "local.triple[0]", "local.triple.0", "triple[0]",
        "local.failure1", "failure1",
    ])
    f2 = find_col(df, [
        "local.triple[1]", "local.triple.1", "triple[1]",
        "local.failure2", "failure2",
    ])
    f3 = find_col(df, [
        "local.triple[2]", "local.triple.2", "triple[2]",
        "local.failure3", "failure3",
    ])

    return {"seed": seed, "failure1": f1, "failure2": f2, "failure3": f3}


def classify_feature(col: str):
    n = norm(col)

    if any(re.search(p, n, flags=re.I) for p in LEAKAGE_PATTERNS):
        return "OUTCOME_LEAKAGE_EXCLUDE"

    if any(re.search(p, n, flags=re.I) for p in FUTURE_PATTERNS):
        return "FUTURE_INFORMATION_EXCLUDE"

    if any(re.search(p, n, flags=re.I) for p in PRIVILEGED_PATTERNS):
        return "PRIVILEGED_OR_ID_EXCLUDE"

    if any(re.search(p, n, flags=re.I) for p in SAFE_PATTERNS):
        return "DECISION_TIME_CANDIDATE"

    return "REVIEW_EXCLUDE"


def to_binary(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().all() and set(n.unique()).issubset({0, 1, 0.0, 1.0}):
        return n.astype(int)

    m = {
        "true": 1, "yes": 1, "success": 1, "succeeded": 1, "1": 1,
        "false": 0, "no": 0, "fail": 0, "failed": 0, "0": 0,
    }
    out = s.astype(str).str.strip().str.lower().map(m)
    if out.isna().any():
        raise RuntimeError(f"Cannot convert to binary: {s.name}")
    return out.astype(int)


def main():
    args = parse_args()
    snapshots_path = args.snapshots.resolve()
    paired_path = args.paired.resolve()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 116)
    print("STAGE 3 — EXPERIMENT 06: MERGE VERIFIED DECISION STATE WITH ORACLE OUTCOMES")
    print("=" * 116)
    print(f"Decision snapshots: {snapshots_path}")
    print(f"Paired outcomes:    {paired_path}")

    if not snapshots_path.is_file():
        raise FileNotFoundError(snapshots_path)
    if not paired_path.is_file():
        raise FileNotFoundError(paired_path)

    snap = pd.read_csv(snapshots_path)
    paired = pd.read_csv(paired_path)

    print(f"\nSnapshot rows: {len(snap)}")
    print(f"Paired rows:   {len(paired)}")

    if len(snap) != 300 or len(paired) != 300:
        raise RuntimeError(
            f"Expected 300 rows in each source; got snapshots={len(snap)}, paired={len(paired)}"
        )

    skeys = find_snapshot_keys(snap)
    missing = [k for k, v in skeys.items() if v is None]
    if missing:
        print("\nSnapshot columns:")
        for c in snap.columns:
            print(" ", c)
        raise RuntimeError(
            "Could not identify snapshot merge keys: "
            + ", ".join(missing)
        )

    for c in PAIRED_KEY_COLS:
        if c not in paired.columns:
            raise RuntimeError(f"Paired outcome file missing key column: {c}")

    print("\nResolved snapshot keys:")
    for k, v in skeys.items():
        print(f"  {k:<10} <- {v}")

    # Canonicalize keys as strings so categorical failure names match exactly.
    left = paired.copy()
    right = snap.copy()

    for key in PAIRED_KEY_COLS:
        left[f"__key_{key}"] = left[key].astype(str)

    for key, scol in skeys.items():
        right[f"__key_{key}"] = right[scol].astype(str)

    merge_keys = [f"__key_{k}" for k in PAIRED_KEY_COLS]

    left_dup = int(left.duplicated(merge_keys, keep=False).sum())
    right_dup = int(right.duplicated(merge_keys, keep=False).sum())

    if left_dup or right_dup:
        raise RuntimeError(
            "Merge keys are not one-to-one. "
            f"paired duplicate rows={left_dup}, snapshot duplicate rows={right_dup}. "
            "Do not fall back to row order; stronger episode identity is required."
        )

    # Prefix snapshot columns to preserve provenance.
    protected_keys = set(skeys.values()) | set(merge_keys)
    rename = {}
    for c in right.columns:
        if c not in protected_keys:
            rename[c] = "dp_" + norm(c).replace(".", "_").replace("[", "_").replace("]", "")

    right_small = right[merge_keys + list(rename.keys())].rename(columns=rename)

    merged = left.merge(
        right_small,
        on=merge_keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = int((merged["_merge"] == "both").sum())
    coverage = matched / len(merged)

    if matched != 300:
        bad = merged.loc[merged["_merge"] != "both", PAIRED_KEY_COLS + merge_keys]
        print("\nUnmatched examples:")
        print(bad.head(20).to_string(index=False))
        raise RuntimeError(f"Only {matched}/300 episodes merged. Refusing partial training table.")

    # Construct oracle target from actual paired outcomes.
    if "15J_success" not in merged.columns or "15K_v2_success" not in merged.columns:
        raise RuntimeError("Paired source missing 15J_success / 15K_v2_success.")

    keep = to_binary(merged["15J_success"])
    replan = to_binary(merged["15K_v2_success"])

    merged["stage3_selective_label"] = [
        "KEEP_BETTER" if k == 1 and r == 0
        else "REPLAN_BETTER" if k == 0 and r == 1
        else "EQUIVALENT"
        for k, r in zip(keep, replan)
    ]
    merged["stage3_oracle_action"] = merged["stage3_selective_label"].map({
        "KEEP_BETTER": "KEEP_PLAN",
        "REPLAN_BETTER": "REPLAN",
        "EQUIVALENT": "EITHER",
    })
    merged["stage3_decision_critical"] = (
        merged["stage3_selective_label"] != "EQUIVALENT"
    ).astype(int)

    merged.drop(columns=merge_keys + ["_merge"], inplace=True)

    # Classify imported decision-point columns only.
    imported = [c for c in merged.columns if c.startswith("dp_")]
    feature_rows = []
    candidates = []

    for c in imported:
        cls = classify_feature(c)
        feature_rows.append({
            "column": c,
            "classification": cls,
            "dtype": str(merged[c].dtype),
            "n_missing": int(merged[c].isna().sum()),
            "n_unique": int(merged[c].nunique(dropna=True)),
            "examples": " | ".join(
                merged[c].dropna().astype(str).unique()[:5]
            ),
        })
        if cls == "DECISION_TIME_CANDIDATE":
            candidates.append(c)

    feature_df = pd.DataFrame(feature_rows)

    # Conservative modeling table:
    # - provenance/group columns retained but clearly separate
    # - only candidate decision-time features used as X
    # - oracle target retained as y
    provenance = [
        c for c in [
            "seed_set", "seed_base", "seed", "trial",
            "failure1", "failure2", "failure3",
        ]
        if c in merged.columns
    ]

    target_cols = [
        "stage3_selective_label",
        "stage3_oracle_action",
        "stage3_decision_critical",
    ]

    modeling_cols = provenance + candidates + target_cols
    modeling = merged[modeling_cols].copy()

    merged_path = DATA_DIR / "experiment06_merged_decision_outcomes.csv"
    modeling_path = DATA_DIR / "experiment06_gate_training_table.csv"
    feature_path = RESULTS_DIR / "experiment06_feature_classification.csv"

    merged.to_csv(merged_path, index=False)
    modeling.to_csv(modeling_path, index=False)
    feature_df.to_csv(feature_path, index=False)

    label_counts = merged["stage3_selective_label"].value_counts().to_dict()
    critical = merged[merged["stage3_decision_critical"] == 1]

    numeric_candidates = [
        c for c in candidates
        if pd.api.types.is_numeric_dtype(modeling[c])
    ]
    categorical_candidates = [
        c for c in candidates
        if not pd.api.types.is_numeric_dtype(modeling[c])
    ]

    summary = {
        "experiment": "Stage 3 Experiment 06 — merge decision state with oracle outcomes",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_rows": len(snap),
        "paired_rows": len(paired),
        "merge_coverage": coverage,
        "matched_rows": matched,
        "snapshot_key_columns": skeys,
        "label_counts": label_counts,
        "decision_critical_rows": int(len(critical)),
        "candidate_feature_count": len(candidates),
        "numeric_candidate_count": len(numeric_candidates),
        "categorical_candidate_count": len(categorical_candidates),
        "candidate_features": candidates,
        "numeric_candidate_features": numeric_candidates,
        "categorical_candidate_features": categorical_candidates,
        "training_ready": bool(
            matched == 300
            and len(critical) == 97
            and len(candidates) >= 3
        ),
        "outputs": {
            "merged_dataset": str(merged_path),
            "training_table": str(modeling_path),
            "feature_classification": str(feature_path),
        },
    }

    summary_path = RESULTS_DIR / "experiment06_merge_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nMERGE SUMMARY")
    print("-" * 116)
    print(f"Matched episodes:          {matched}/300 ({coverage:.1%})")
    print(f"Decision-critical rows:    {len(critical)}")
    print(f"KEEP_BETTER:               {label_counts.get('KEEP_BETTER', 0)}")
    print(f"REPLAN_BETTER:             {label_counts.get('REPLAN_BETTER', 0)}")
    print(f"EQUIVALENT:                {label_counts.get('EQUIVALENT', 0)}")
    print(f"Candidate features:        {len(candidates)}")
    print(f"Numeric candidates:        {len(numeric_candidates)}")
    print(f"Categorical candidates:    {len(categorical_candidates)}")
    print(f"TRAINING READY:            {summary['training_ready']}")

    if args.show_features:
        print("\nDECISION-TIME CANDIDATE FEATURES")
        print("-" * 116)
        for c in candidates:
            print(f"  + {c}")

        print("\nEXCLUDED IMPORTED FEATURES")
        print("-" * 116)
        for row in feature_rows:
            if row["classification"] != "DECISION_TIME_CANDIDATE":
                print(f"  - {row['column']:<70} {row['classification']}")

    print("\nOUTPUTS")
    print("-" * 116)
    print(merged_path)
    print(modeling_path)
    print(feature_path)
    print(summary_path)

    if summary["training_ready"]:
        print(
            "\nExperiment 06 succeeded. Next: Experiment 07 should evaluate "
            "a grouped leakage-safe selective gate against Always KEEP, "
            "Always REPLAN, and the oracle ceiling."
        )
    else:
        print(
            "\nMerge succeeded, but the automatically identified feature set "
            "is not yet sufficient for model training. Review the feature "
            "classification before proceeding."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
