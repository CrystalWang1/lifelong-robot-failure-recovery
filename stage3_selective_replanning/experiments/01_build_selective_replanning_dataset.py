#!/usr/bin/env python
"""
Stage 3 Experiment 01 — Build Selective-Replanning Oracle Dataset
================================================================

Research question
-----------------
After the first verified recovery action, when should the robot KEEP the
remaining original recovery plan versus REPLAN from the newly observed state?

This script does NOT train the Stage 3 gate. It constructs the Stage 3
supervision target from the frozen Stage 2 final paired benchmark:

    KEEP_PLAN   = Stage 2 Experiment 15J open-loop direct-outcome planner
    REPLAN      = Stage 2 Experiment 15K-v2 verified receding-horizon planner

Oracle labels
-------------
    REPLAN_BETTER : replan succeeds and keep fails
    KEEP_BETTER   : keep succeeds and replan fails
    EQUIVALENT    : both succeed or both fail

The final Stage 2 15L benchmark reported:
    paired episodes = 300
    KEEP only        = 46
    REPLAN only      = 51
    both succeed     = 203
    both fail        = 0

The script verifies the local CSV instead of assuming those counts.

Critical design rule
--------------------
Outcome columns are used ONLY to create labels. They are explicitly excluded
from the candidate Stage 3 feature list to prevent target leakage.

The script is READ-ONLY with respect to Stage 2. All outputs are written only
under Stage 3/data and Stage 3/results.

Expected Stage 2 input
----------------------
C:\\robot_research\\robot_recovery_stage2_kb_value_search\\results\\
    experiment15L_multiseed_paired_comparison.csv

Run
---
From:
    C:\\robot_research\\robot_recovery_stage3_selective_replanning

    py experiments\\01_build_selective_replanning_dataset.py

Strict validation against the published Stage 2 counts:
    py experiments\\01_build_selective_replanning_dataset.py --strict-reference

Useful diagnostics:
    py experiments\\01_build_selective_replanning_dataset.py --show-columns
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# =============================================================================
# Paths and frozen Stage 2 reference
# =============================================================================

THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

STAGE3_DATA = STAGE3_ROOT / "data"
STAGE3_RESULTS = STAGE3_ROOT / "results"

DEFAULT_PAIRED = (
    DEFAULT_STAGE2_ROOT
    / "results"
    / "experiment15L_multiseed_paired_comparison.csv"
)

REFERENCE_COUNTS = {
    "n": 300,
    "both_succeed": 203,
    "keep_only": 46,
    "replan_only": 51,
    "both_fail": 0,
}

# The script supports likely variants rather than forcing one exact Stage 2 schema.
KEEP_SUCCESS_ALIASES = [
    "15j_success",
    "exp15j_success",
    "open_loop_success",
    "openloop_success",
    "keep_success",
    "keep_final_success",
    "j_success",
    "success_15j",
    "full_success_15j",
    "final_success_15j",
    "15j_full_success",
]

REPLAN_SUCCESS_ALIASES = [
    "15k_success",
    "15k_v2_success",
    "exp15k_success",
    "exp15k_v2_success",
    "receding_horizon_success",
    "replan_success",
    "replan_final_success",
    "k_success",
    "success_15k",
    "success_15k_v2",
    "full_success_15k",
    "final_success_15k",
    "15k_full_success",
]

ID_ALIASES = [
    "paired_episode_id",
    "episode_id",
    "episode",
    "trial_id",
    "trial",
    "case_id",
    "sample_id",
]

SEED_ALIASES = [
    "seed",
    "seed_base",
    "base_seed",
    "test_seed",
    "episode_seed",
]

# Anything matching these patterns is excluded from model inputs.
# The point is to prevent leakage from actual outcomes or oracle labels.
LEAKAGE_PATTERNS = [
    r"(^|_)success($|_)",
    r"(^|_)failure($|_)",
    r"(^|_)outcome($|_)",
    r"(^|_)oracle($|_)",
    r"(^|_)label($|_)",
    r"correct",
    r"actual_",
    r"ground_truth",
    r"gt_",
    r"final_recovery",
    r"task_success",
    r"both_succeed",
    r"both_fail",
    r"keep_only",
    r"replan_only",
]

# Columns that would be especially useful for the future gate if they exist.
PREFERRED_DECISION_FEATURE_PATTERNS = [
    r"remaining_horizon",
    r"plan_score",
    r"score_margin",
    r"margin",
    r"confidence",
    r"entropy",
    r"uncert",
    r"first_action",
    r"first_step",
    r"state_change",
    r"no_progress",
    r"repeated_no_progress",
    r"estimated_shift",
    r"shift",
    r"ik_failed",
    r"visibility",
    r"clearance",
    r"blockage",
    r"perception",
    r"lidar",
    r"history",
    r"burden",
    r"predicted",
    r"candidate",
    r"remaining_plan",
    r"failure_order",
]


# =============================================================================
# Utilities
# =============================================================================

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build Stage 3 KEEP_PLAN vs REPLAN oracle labels from frozen "
            "Stage 2 Experiment 15L paired results."
        )
    )
    p.add_argument(
        "--stage2-root",
        type=Path,
        default=DEFAULT_STAGE2_ROOT,
    )
    p.add_argument(
        "--paired-csv",
        type=Path,
        default=None,
        help=(
            "Override the Stage 2 paired-comparison CSV. "
            "Default is results/experiment15L_multiseed_paired_comparison.csv."
        ),
    )
    p.add_argument(
        "--strict-reference",
        action="store_true",
        help=(
            "Require the loaded Stage 2 paired CSV to exactly reproduce "
            "the recorded 300 / 203 / 46 / 51 / 0 benchmark counts."
        ),
    )
    p.add_argument(
        "--show-columns",
        action="store_true",
        help="Print every input column and its classification.",
    )
    return p.parse_args()


def normalized_name(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def normalized_column_map(df: pd.DataFrame) -> dict[str, str]:
    """
    Map normalized column name -> original column name.

    If two originals collapse to the same normalized name, retain the first.
    """
    result: dict[str, str] = {}
    for c in df.columns:
        result.setdefault(normalized_name(c), c)
    return result


def resolve_alias(
    df: pd.DataFrame,
    aliases: Iterable[str],
    role: str,
    required: bool = True,
) -> str | None:
    cmap = normalized_column_map(df)
    for alias in aliases:
        key = normalized_name(alias)
        if key in cmap:
            return cmap[key]

    if required:
        raise RuntimeError(
            f"Could not identify {role} column.\n"
            f"Tried aliases:\n  {list(aliases)}\n\n"
            f"Available columns:\n  {list(df.columns)}"
        )
    return None


def coerce_binary(series: pd.Series, column_name: str) -> pd.Series:
    """
    Robustly convert common success encodings into nullable integer 0/1.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_nonmissing = numeric.dropna()

    if len(numeric_nonmissing) > 0:
        uniques = set(numeric_nonmissing.unique().tolist())
        if uniques.issubset({0, 1, 0.0, 1.0}):
            return numeric.round().astype("Int64")

    truth = {
        "1": 1,
        "true": 1,
        "t": 1,
        "yes": 1,
        "y": 1,
        "success": 1,
        "succeeded": 1,
        "pass": 1,
        "passed": 1,
        "0": 0,
        "false": 0,
        "f": 0,
        "no": 0,
        "n": 0,
        "fail": 0,
        "failed": 0,
        "failure": 0,
    }

    mapped = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(truth)
        .astype("Int64")
    )

    bad = series.notna() & mapped.isna()
    if bad.any():
        examples = series.loc[bad].astype(str).unique()[:10].tolist()
        raise RuntimeError(
            f"Column {column_name!r} could not be converted to binary success. "
            f"Unrecognized examples: {examples}"
        )
    return mapped


def classify_feature_column(name: str) -> str:
    n = normalized_name(name)

    for pat in LEAKAGE_PATTERNS:
        if re.search(pat, n, flags=re.I):
            return "LEAKAGE_EXCLUDE"

    for pat in PREFERRED_DECISION_FEATURE_PATTERNS:
        if re.search(pat, n, flags=re.I):
            return "PREFERRED_GATE_FEATURE"

    return "OTHER_NONLEAKAGE"


def oracle_label(keep: int, replan: int) -> str:
    if keep == 1 and replan == 0:
        return "KEEP_BETTER"
    if keep == 0 and replan == 1:
        return "REPLAN_BETTER"
    return "EQUIVALENT"


def oracle_action(label: str) -> str:
    if label == "KEEP_BETTER":
        return "KEEP_PLAN"
    if label == "REPLAN_BETTER":
        return "REPLAN"
    return "EITHER"


def print_block(title: str) -> None:
    print()
    print(title)
    print("-" * 104)


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    cli = parse_args()

    stage2_root = cli.stage2_root.resolve()
    paired_csv = (
        cli.paired_csv.resolve()
        if cli.paired_csv is not None
        else (
            stage2_root
            / "results"
            / "experiment15L_multiseed_paired_comparison.csv"
        ).resolve()
    )

    STAGE3_DATA.mkdir(parents=True, exist_ok=True)
    STAGE3_RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print("STAGE 3 — EXPERIMENT 01: BUILD SELECTIVE-REPLANNING ORACLE DATASET")
    print("=" * 104)
    print(f"Stage 2 root: {stage2_root}")
    print(f"Input paired CSV: {paired_csv}")
    print(f"Stage 3 root: {STAGE3_ROOT}")

    if not paired_csv.is_file():
        raise FileNotFoundError(
            "Frozen Stage 2 paired-comparison file not found:\n"
            f"  {paired_csv}\n\n"
            "Run Experiment 00 first and verify the Stage 2 15L result files."
        )

    # Read-only operation on Stage 2.
    source_hash = sha256_file(paired_csv)
    df = pd.read_csv(paired_csv)

    if len(df) == 0:
        raise RuntimeError("The paired-comparison CSV contains zero rows.")

    keep_col = resolve_alias(
        df, KEEP_SUCCESS_ALIASES, "15J / KEEP_PLAN success", required=True
    )
    replan_col = resolve_alias(
        df, REPLAN_SUCCESS_ALIASES, "15K-v2 / REPLAN success", required=True
    )
    id_col = resolve_alias(df, ID_ALIASES, "episode ID", required=False)
    seed_col = resolve_alias(df, SEED_ALIASES, "seed", required=False)

    keep = coerce_binary(df[keep_col], keep_col)
    replan = coerce_binary(df[replan_col], replan_col)

    valid = keep.notna() & replan.notna()
    invalid_count = int((~valid).sum())

    work = df.loc[valid].copy().reset_index(drop=True)
    keep = keep.loc[valid].reset_index(drop=True)
    replan = replan.loc[valid].reset_index(drop=True)

    work["stage3_keep_success"] = keep.astype(int)
    work["stage3_replan_success"] = replan.astype(int)
    work["stage3_selective_label"] = [
        oracle_label(int(k), int(r)) for k, r in zip(keep, replan)
    ]
    work["stage3_oracle_action"] = work["stage3_selective_label"].map(
        oracle_action
    )
    work["stage3_decision_critical"] = (
        work["stage3_selective_label"] != "EQUIVALENT"
    ).astype(int)

    # Preserve an unambiguous Stage 3 row ID.
    if id_col is not None:
        work.insert(
            0,
            "stage3_row_id",
            work[id_col].astype(str),
        )
    else:
        work.insert(
            0,
            "stage3_row_id",
            np.arange(len(work), dtype=int),
        )

    # Summaries.
    both_succeed = int(((keep == 1) & (replan == 1)).sum())
    keep_only = int(((keep == 1) & (replan == 0)).sum())
    replan_only = int(((keep == 0) & (replan == 1)).sum())
    both_fail = int(((keep == 0) & (replan == 0)).sum())
    n = len(work)

    always_keep_success = float(keep.mean())
    always_replan_success = float(replan.mean())
    oracle_success = float(((keep == 1) | (replan == 1)).mean())

    decision_critical_n = keep_only + replan_only
    decision_critical_fraction = (
        decision_critical_n / n if n else float("nan")
    )

    # Identify potential non-leaky features from whatever 15L actually saved.
    protected_created = {
        "stage3_keep_success",
        "stage3_replan_success",
        "stage3_selective_label",
        "stage3_oracle_action",
        "stage3_decision_critical",
    }

    column_classification = []
    candidate_features = []
    preferred_features = []

    for c in work.columns:
        if c in protected_created:
            cls = "TARGET_OR_DERIVED"
        elif c == "stage3_row_id":
            cls = "IDENTIFIER"
        elif id_col is not None and c == id_col:
            cls = "IDENTIFIER"
        elif seed_col is not None and c == seed_col:
            # Keep seed for splitting/provenance, but not normally as a model feature.
            cls = "GROUPING_ONLY"
        else:
            cls = classify_feature_column(c)

        column_classification.append({
            "column": c,
            "classification": cls,
            "dtype": str(work[c].dtype),
            "n_missing": int(work[c].isna().sum()),
            "n_unique": int(work[c].nunique(dropna=True)),
        })

        if cls in {"PREFERRED_GATE_FEATURE", "OTHER_NONLEAKAGE"}:
            candidate_features.append(c)
        if cls == "PREFERRED_GATE_FEATURE":
            preferred_features.append(c)

    # Conservative "training readiness": the oracle labels can always be built,
    # but a scientifically meaningful learned gate needs post-action decision
    # variables, not merely identifiers or final outcomes.
    training_ready = len(preferred_features) > 0

    # Build a compact modeling table that excludes all obvious outcome leakage.
    modeling_columns = ["stage3_row_id"]

    if seed_col is not None and seed_col not in modeling_columns:
        modeling_columns.append(seed_col)

    for c in preferred_features:
        if c not in modeling_columns:
            modeling_columns.append(c)

    for c in candidate_features:
        if c not in modeling_columns:
            modeling_columns.append(c)

    modeling_columns += [
        "stage3_selective_label",
        "stage3_oracle_action",
        "stage3_decision_critical",
    ]

    modeling_df = work.loc[:, modeling_columns].copy()
    critical_df = work.loc[
        work["stage3_decision_critical"].eq(1)
    ].copy()

    # Save outputs.
    oracle_path = STAGE3_DATA / "experiment01_selective_replanning_oracle.csv"
    critical_path = (
        STAGE3_DATA / "experiment01_decision_critical_episodes.csv"
    )
    modeling_path = (
        STAGE3_DATA / "experiment01_gate_modeling_table_no_outcome_leakage.csv"
    )
    columns_path = (
        STAGE3_RESULTS / "experiment01_column_classification.csv"
    )
    summary_path = (
        STAGE3_RESULTS / "experiment01_dataset_summary.json"
    )

    work.to_csv(oracle_path, index=False)
    critical_df.to_csv(critical_path, index=False)
    modeling_df.to_csv(modeling_path, index=False)
    pd.DataFrame(column_classification).to_csv(columns_path, index=False)

    actual_counts = {
        "n": n,
        "both_succeed": both_succeed,
        "keep_only": keep_only,
        "replan_only": replan_only,
        "both_fail": both_fail,
    }

    reference_match = all(
        actual_counts[k] == REFERENCE_COUNTS[k]
        for k in REFERENCE_COUNTS
    )

    summary = {
        "experiment": (
            "Stage 3 Experiment 01 — selective replanning oracle dataset"
        ),
        "timestamp_utc": now_utc(),
        "source_stage2_csv": str(paired_csv),
        "source_sha256": source_hash,
        "source_rows": int(len(df)),
        "valid_paired_rows": n,
        "invalid_or_missing_outcome_rows": invalid_count,
        "resolved_columns": {
            "keep_success_column": keep_col,
            "replan_success_column": replan_col,
            "episode_id_column": id_col,
            "seed_column": seed_col,
        },
        "actual_counts": actual_counts,
        "stage2_reference_counts": REFERENCE_COUNTS,
        "reference_match": reference_match,
        "policy_success_rates": {
            "always_keep_stage2_15J": always_keep_success,
            "always_replan_stage2_15K_v2": always_replan_success,
            "oracle_selective_upper_bound": oracle_success,
        },
        "decision_critical": {
            "n": decision_critical_n,
            "fraction": decision_critical_fraction,
            "keep_better_n": keep_only,
            "replan_better_n": replan_only,
        },
        "candidate_feature_count": len(candidate_features),
        "preferred_decision_feature_count": len(preferred_features),
        "preferred_decision_features": preferred_features,
        "candidate_features": candidate_features,
        "training_ready_from_15L_csv_alone": training_ready,
        "training_readiness_interpretation": (
            "READY: at least one decision-relevant non-outcome feature was "
            "found in the paired CSV."
            if training_ready
            else
            "NOT YET TRAINING-READY: oracle labels are valid, but the paired "
            "CSV does not appear to contain post-action decision-state features. "
            "The next experiment should reconstruct/merge the verified state, "
            "history, plan scores/margins, and remaining-horizon information "
            "from the frozen 15J/15K-v2 episode-level artifacts."
        ),
        "outputs": {
            "full_oracle_dataset": str(oracle_path),
            "decision_critical_subset": str(critical_path),
            "no_leakage_modeling_table": str(modeling_path),
            "column_classification": str(columns_path),
        },
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # Console report.
    print_block("RESOLVED STAGE 2 SCHEMA")
    print(f"KEEP / 15J outcome column:      {keep_col}")
    print(f"REPLAN / 15K-v2 outcome column: {replan_col}")
    print(f"Episode ID column:              {id_col}")
    print(f"Seed/group column:              {seed_col}")

    print_block("ORACLE LABEL COUNTS")
    print(f"Valid paired episodes: {n}")
    print(f"Both succeed:          {both_succeed}")
    print(f"KEEP only succeeds:    {keep_only}")
    print(f"REPLAN only succeeds:  {replan_only}")
    print(f"Both fail:             {both_fail}")
    print(
        f"Decision-critical:     {decision_critical_n}/{n} "
        f"({decision_critical_fraction:.1%})"
    )

    print_block("POLICY SUCCESS RATES")
    print(f"Always KEEP (15J):       {always_keep_success:.1%}")
    print(f"Always REPLAN (15K-v2):  {always_replan_success:.1%}")
    print(f"Oracle selective ceiling:{oracle_success:.1%}")

    print_block("REFERENCE CHECK")
    print(f"Matches recorded Stage 2 15L counts: {reference_match}")
    if not reference_match:
        print(f"Expected: {REFERENCE_COUNTS}")
        print(f"Actual:   {actual_counts}")

    print_block("FEATURE READINESS")
    print(f"Candidate non-leakage columns: {len(candidate_features)}")
    print(f"Preferred decision features:   {len(preferred_features)}")
    if preferred_features:
        for c in preferred_features:
            print(f"  + {c}")
    else:
        print(
            "  No obvious post-action decision-state features were found in "
            "the paired 15L CSV."
        )

    if cli.show_columns:
        print_block("ALL COLUMN CLASSIFICATIONS")
        for row in column_classification:
            print(
                f"{row['classification']:<24} "
                f"{row['column']:<50} "
                f"dtype={row['dtype']}"
            )

    print_block("OUTPUTS")
    print(oracle_path)
    print(critical_path)
    print(modeling_path)
    print(columns_path)
    print(summary_path)

    if cli.strict_reference and not reference_match:
        raise RuntimeError(
            "Strict reference check failed: local 15L paired results do not "
            "match the frozen Stage 2 benchmark counts."
        )

    if training_ready:
        print(
            "\nExperiment 01 complete. Oracle labels and candidate gate "
            "features are available."
        )
    else:
        print(
            "\nExperiment 01 complete for oracle labeling, but NOT yet ready "
            "to train the Stage 3 gate from this CSV alone. This is a useful "
            "result: the next script should reconstruct the decision-point "
            "feature state from frozen Stage 2 episode-level artifacts rather "
            "than inventing features."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
