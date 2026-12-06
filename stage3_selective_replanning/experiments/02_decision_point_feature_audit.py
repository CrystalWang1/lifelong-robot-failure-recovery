#!/usr/bin/env python
"""
Stage 3 Experiment 02 — Decision-Point Feature Audit
====================================================

Goal
----
Determine whether the frozen Stage 2 episode-level paired benchmark contains
enough information to train a scientifically valid selective replanning gate.

The Stage 3 gate must make its decision AFTER the first verified recovery
action but BEFORE knowing the final KEEP/REPLAN outcomes.

Therefore this audit separates columns into:
    1. identifiers / grouping variables
    2. decision-time candidate features
    3. outcome / oracle leakage variables
    4. ambiguous columns that require human review

It does NOT train a model.

Primary input
-------------
Stage 3 oracle dataset created by Experiment 01:
    data/experiment01_selective_replanning_oracle.csv

Fallback input
--------------
Frozen Stage 2 row-level paired episodes:
    ../robot_recovery_stage2_kb_value_search/results/
    experiment15L_multiseed_paired_episodes.csv

Outputs
-------
results/experiment02_feature_audit.csv
results/experiment02_feature_audit_summary.json
data/experiment02_candidate_gate_features.csv

Run
---
python experiments\\02_decision_point_feature_audit.py --show-all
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

DATA_DIR = STAGE3_ROOT / "data"
RESULTS_DIR = STAGE3_ROOT / "results"

DEFAULT_STAGE3_ORACLE = DATA_DIR / "experiment01_selective_replanning_oracle.csv"
DEFAULT_STAGE2_PAIRED = (
    STAGE2_ROOT / "results" / "experiment15L_multiseed_paired_episodes.csv"
)

# ---------------------------------------------------------------------------
# Conservative feature timing rules
# ---------------------------------------------------------------------------

ID_PATTERNS = [
    r"(^|_)id($|_)",
    r"episode",
    r"trial",
    r"row_id",
    r"seed",
    r"index",
]

# These should NEVER be used as model inputs.
LEAKAGE_PATTERNS = [
    r"15j.*success",
    r"15k.*success",
    r"keep.*success",
    r"replan.*success",
    r"final.*success",
    r"full.*success",
    r"actual.*success",
    r"oracle",
    r"selective_label",
    r"decision_critical",
    r"both_success",
    r"both_fail",
    r"only_success",
    r"mcnemar",
    r"outcome",
    r"ground_truth",
    r"correct_plan",
    r"correct_sequence",
    r"true_",
    r"target_label",
]

# Strong candidates if present, because these could plausibly exist at the
# verified decision point after action 1.
DECISION_FEATURE_PATTERNS = [
    r"remaining_horizon",
    r"remaining_plan",
    r"original_plan",
    r"first_action",
    r"executed_action",
    r"action_1",
    r"step_1",
    r"plan_score",
    r"score_margin",
    r"margin",
    r"confidence",
    r"entropy",
    r"uncert",
    r"predicted.*success",
    r"predicted.*outcome",
    r"predicted.*value",
    r"state_change",
    r"no_progress",
    r"repeated_no_progress",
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
    r"history",
    r"same_action_count",
    r"last_action_changed_state",
    r"burden",
    r"fault",
    r"failure_order",
    r"failure_type",
    r"recovery_state",
]

# Columns that are scientifically plausible but whose timing cannot be inferred
# from the name alone. They are not automatically included in the model table.
AMBIGUOUS_PATTERNS = [
    r"score",
    r"value",
    r"rank",
    r"plan",
    r"action",
    r"state",
    r"history",
    r"feature",
    r"step",
    r"prediction",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--show-all", action="store_true")
    return p.parse_args()


def norm(x: str) -> str:
    s = str(x).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def matches_any(name: str, patterns: list[str]) -> bool:
    n = norm(name)
    return any(re.search(p, n, flags=re.I) for p in patterns)


def classify(name: str) -> tuple[str, str]:
    """
    Return (classification, rationale).
    Order is intentionally conservative.
    """
    n = norm(name)

    if matches_any(n, LEAKAGE_PATTERNS):
        return (
            "OUTCOME_LEAKAGE_EXCLUDE",
            "Contains final outcome, oracle, or correctness information unavailable at decision time.",
        )

    if matches_any(n, ID_PATTERNS):
        return (
            "IDENTIFIER_OR_GROUPING",
            "Useful for provenance/splitting but should not normally be used as a predictive feature.",
        )

    if matches_any(n, DECISION_FEATURE_PATTERNS):
        return (
            "DECISION_TIME_CANDIDATE",
            "Column name is consistent with information potentially available after verified action 1.",
        )

    if matches_any(n, AMBIGUOUS_PATTERNS):
        return (
            "AMBIGUOUS_REVIEW_REQUIRED",
            "Could be useful, but the name does not prove it was available before the KEEP/REPLAN choice.",
        )

    return (
        "OTHER_REVIEW_REQUIRED",
        "No reliable timing classification can be inferred from the column name.",
    )


def main():
    args = parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.input is not None:
        source = args.input.resolve()
    elif DEFAULT_STAGE3_ORACLE.is_file():
        source = DEFAULT_STAGE3_ORACLE.resolve()
    else:
        source = DEFAULT_STAGE2_PAIRED.resolve()

    print("=" * 110)
    print("STAGE 3 — EXPERIMENT 02: DECISION-POINT FEATURE AUDIT")
    print("=" * 110)
    print(f"Input: {source}")

    if not source.is_file():
        raise FileNotFoundError(
            f"Input not found: {source}\n"
            "Run Experiment 01 first."
        )

    df = pd.read_csv(source)
    if len(df) == 0:
        raise RuntimeError("Input CSV contains zero rows.")

    audit_rows = []
    decision_candidates = []
    leakage = []
    ambiguous = []
    identifiers = []

    for c in df.columns:
        cls, why = classify(c)
        row = {
            "column": c,
            "normalized_name": norm(c),
            "classification": cls,
            "dtype": str(df[c].dtype),
            "n_rows": int(len(df)),
            "n_missing": int(df[c].isna().sum()),
            "missing_fraction": float(df[c].isna().mean()),
            "n_unique": int(df[c].nunique(dropna=True)),
            "example_values": " | ".join(
                map(str, df[c].dropna().astype(str).unique()[:5])
            ),
            "rationale": why,
        }
        audit_rows.append(row)

        if cls == "DECISION_TIME_CANDIDATE":
            decision_candidates.append(c)
        elif cls == "OUTCOME_LEAKAGE_EXCLUDE":
            leakage.append(c)
        elif cls == "IDENTIFIER_OR_GROUPING":
            identifiers.append(c)
        else:
            ambiguous.append(c)

    audit_df = pd.DataFrame(audit_rows)
    audit_path = RESULTS_DIR / "experiment02_feature_audit.csv"
    audit_df.to_csv(audit_path, index=False)

    # Build a conservative candidate table with only decision-time candidates,
    # plus identifiers for traceability and the Stage 3 target if present.
    keep_cols = []
    for c in df.columns:
        if c in identifiers or c in decision_candidates:
            keep_cols.append(c)

    target_cols = [
        c for c in [
            "stage3_selective_label",
            "stage3_oracle_action",
            "stage3_decision_critical",
        ]
        if c in df.columns
    ]

    for c in target_cols:
        if c not in keep_cols:
            keep_cols.append(c)

    candidate_table = df.loc[:, keep_cols].copy()
    candidate_path = DATA_DIR / "experiment02_candidate_gate_features.csv"
    candidate_table.to_csv(candidate_path, index=False)

    # Evaluate readiness conservatively.
    has_target = "stage3_selective_label" in df.columns
    enough_feature_count = len(decision_candidates) >= 3

    # Stronger readiness if there are multiple types of information rather than
    # only one metadata field such as failure_order.
    normalized_candidates = [norm(c) for c in decision_candidates]
    has_state_like = any(
        re.search(
            r"state_change|no_progress|shift|ik_failed|visibility|depth|"
            r"perception|clearance|blockage|lidar|base_error|burden",
            c,
        )
        for c in normalized_candidates
    )
    has_plan_like = any(
        re.search(r"plan|margin|confidence|predicted|score|remaining_horizon", c)
        for c in normalized_candidates
    )

    training_ready = bool(
        has_target
        and enough_feature_count
        and (has_state_like or has_plan_like)
    )

    summary = {
        "experiment": "Stage 3 Experiment 02 — Decision-Point Feature Audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(source),
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "decision_time_candidate_count": len(decision_candidates),
        "decision_time_candidates": decision_candidates,
        "outcome_leakage_count": len(leakage),
        "outcome_leakage_columns": leakage,
        "identifier_grouping_count": len(identifiers),
        "identifier_grouping_columns": identifiers,
        "ambiguous_review_count": len(ambiguous),
        "ambiguous_review_columns": ambiguous,
        "has_stage3_target": has_target,
        "has_state_like_feature": has_state_like,
        "has_plan_like_feature": has_plan_like,
        "training_ready": training_ready,
        "interpretation": (
            "READY FOR EXPERIMENT 03: the current dataset contains a Stage 3 target "
            "and multiple plausible decision-time features."
            if training_ready
            else
            "NOT YET READY FOR GATE TRAINING: reconstruct or merge verified "
            "post-action state/plan information from frozen Stage 2 logs before "
            "training. Do not use outcome/correctness columns as predictors."
        ),
        "outputs": {
            "feature_audit": str(audit_path),
            "candidate_gate_table": str(candidate_path),
        },
    }

    summary_path = RESULTS_DIR / "experiment02_feature_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSUMMARY")
    print("-" * 110)
    print(f"Rows:                         {len(df)}")
    print(f"Columns:                      {len(df.columns)}")
    print(f"Decision-time candidates:     {len(decision_candidates)}")
    print(f"Outcome/leakage columns:       {len(leakage)}")
    print(f"Identifier/grouping columns:   {len(identifiers)}")
    print(f"Ambiguous/review columns:      {len(ambiguous)}")
    print(f"Stage 3 target present:        {has_target}")
    print(f"State-like feature present:    {has_state_like}")
    print(f"Plan-like feature present:     {has_plan_like}")
    print(f"TRAINING READY:                {training_ready}")

    print("\nDECISION-TIME CANDIDATES")
    print("-" * 110)
    if decision_candidates:
        for c in decision_candidates:
            print(f"  + {c}")
    else:
        print("  None detected.")

    print("\nOUTCOME / LEAKAGE EXCLUSIONS")
    print("-" * 110)
    if leakage:
        for c in leakage:
            print(f"  - {c}")
    else:
        print("  None detected.")

    if args.show_all:
        print("\nALL COLUMNS")
        print("-" * 110)
        for row in audit_rows:
            print(
                f"{row['classification']:<27} "
                f"{row['column']:<55} "
                f"unique={row['n_unique']}"
            )

    print("\nOUTPUTS")
    print("-" * 110)
    print(audit_path)
    print(candidate_path)
    print(summary_path)

    if training_ready:
        print(
            "\nExperiment 02 passed: we can proceed to a leakage-safe "
            "Stage 3 baseline gate experiment."
        )
    else:
        print(
            "\nExperiment 02 completed, but gate training should wait. "
            "The next experiment should reconstruct the verified decision-point "
            "feature state from Stage 2 execution logs."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
