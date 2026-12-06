#!/usr/bin/env python
"""
Stage 3 Experiment 03 — Reconstruct Verified Decision-Point State
================================================================

Purpose
-------
Experiment 02 showed that the 300 paired Stage 2 benchmark rows contain the
KEEP-vs-REPLAN outcomes, but not the state features available when the decision
must actually be made.

This script reconstructs the Stage 3 decision point by inspecting frozen Stage 2
episode/step logs and merging the best available post-step-1 state/history/plan
features onto the 300 paired episodes.

It is intentionally conservative:
- Stage 2 is READ ONLY.
- No target/outcome variable is used as a predictor.
- A feature is included only when it can be associated with the same episode
  and with step 1 / post-action-1 timing.
- If a safe merge cannot be established, the script stops with a diagnostic
  rather than fabricating features.

Expected Stage 2 artifacts
--------------------------
results/experiment15L_multiseed_paired_episodes.csv
experiments/15K_v2_context_preserving_direct_outcome_replanning.py
experiments/15L_final_multiseed_robustness_validation.py
and one or more step/episode CSVs produced by late Stage 2 experiments.

Run
---
python experiments\\03_reconstruct_decision_point_dataset.py --show-candidates

Outputs
-------
results/experiment03_candidate_log_inventory.csv
results/experiment03_reconstruction_summary.json

If reconstruction succeeds:
data/experiment03_selective_replanning_decision_points.csv
data/experiment03_gate_training_table.csv
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

DATA_DIR = STAGE3_ROOT / "data"
RESULTS_DIR = STAGE3_ROOT / "results"

PAIRED_PATH = (
    STAGE2_ROOT / "results" / "experiment15L_multiseed_paired_episodes.csv"
)

STAGE3_ORACLE_PATH = (
    DATA_DIR / "experiment01_selective_replanning_oracle.csv"
)

# Episode identity columns already observed in the paired Stage 2 benchmark.
KEY_CANDIDATES = [
    "seed_set",
    "seed_base",
    "seed",
    "trial",
    "failure1",
    "failure2",
    "failure3",
]

STEP_ALIASES = [
    "step",
    "step_index",
    "step_idx",
    "recovery_step",
    "plan_step",
    "action_step",
    "t",
]

# Explicitly forbidden as gate predictors.
LEAKAGE_PATTERNS = [
    r"success",
    r"outcome",
    r"oracle",
    r"correct",
    r"ground_truth",
    r"target",
    r"final_",
    r"reward",
    r"label",
    r"selected_by_oracle",
    r"task_complete",
]

# Features that are scientifically meaningful at/after verified action 1.
SAFE_FEATURE_PATTERNS = [
    r"front_min_clearance",
    r"front_blockage",
    r"lidar",
    r"visibility",
    r"valid_depth",
    r"perception_confidence",
    r"estimated_shift",
    r"shift_measurement",
    r"observed_base_error",
    r"ik_failed",
    r"no_progress_count",
    r"same_action_count",
    r"last_action_changed_state",
    r"state_change_magnitude",
    r"repeated_no_progress",
    r"history",
    r"burden",
    r"remaining_horizon",
    r"remaining_plan",
    r"plan_score",
    r"score_margin",
    r"confidence",
    r"entropy",
    r"uncertainty",
    r"predicted_.*success",
    r"predicted_.*value",
    r"predicted_.*outcome",
    r"first_action",
    r"executed_action",
    r"action",
    r"failure_order",
    r"failure_type",
]

PREFERRED_SOURCE_NAME_PATTERNS = [
    r"15k",
    r"15l",
    r"closed_loop",
    r"replan",
    r"step",
    r"episode",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    p.add_argument("--paired", type=Path, default=None)
    p.add_argument("--show-candidates", action="store_true")
    p.add_argument("--min-overlap", type=float, default=0.80)
    return p.parse_args()


def norm(x: str) -> str:
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z0-9]+", "_", x)
    return x.strip("_")


def resolve_column(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    cmap = {norm(c): c for c in df.columns}
    for a in aliases:
        if norm(a) in cmap:
            return cmap[norm(a)]
    return None


def is_leakage(name: str) -> bool:
    n = norm(name)
    return any(re.search(p, n, flags=re.I) for p in LEAKAGE_PATTERNS)


def is_safe_feature(name: str) -> bool:
    if is_leakage(name):
        return False
    n = norm(name)
    return any(re.search(p, n, flags=re.I) for p in SAFE_FEATURE_PATTERNS)


def source_name_bonus(path: Path) -> int:
    s = path.name.lower()
    return sum(1 for p in PREFERRED_SOURCE_NAME_PATTERNS if re.search(p, s))


def read_csv_safe(path: Path):
    try:
        return pd.read_csv(path), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def infer_post_step1_rows(df: pd.DataFrame):
    """
    Return (subset, method, step_column).

    Preference:
      1) explicit step column == 1
      2) explicit step column == 2 if logs represent PRE-action states
         (only used if names suggest 'pre' or 'before')
      3) one-row-per-episode tables are accepted as episode-level, not post-step.
    """
    step_col = resolve_column(df, STEP_ALIASES)
    if step_col is None:
        return None, "NO_STEP_COLUMN", None

    vals = pd.to_numeric(df[step_col], errors="coerce")
    unique = sorted(v for v in vals.dropna().unique().tolist())

    if 1 in unique:
        return df.loc[vals.eq(1)].copy(), "STEP_EQ_1", step_col

    # Some logs may be 0-indexed.
    if 0 in unique:
        return df.loc[vals.eq(0)].copy(), "STEP_EQ_0", step_col

    return None, f"UNUSABLE_STEP_VALUES:{unique[:10]}", step_col


def shared_keys(base: pd.DataFrame, candidate: pd.DataFrame):
    bmap = {norm(c): c for c in base.columns}
    cmap = {norm(c): c for c in candidate.columns}
    pairs = []
    for key in KEY_CANDIDATES:
        nk = norm(key)
        if nk in bmap and nk in cmap:
            pairs.append((bmap[nk], cmap[nk], key))
    return pairs


def canonical_key_frame(df: pd.DataFrame, pairs, use_candidate_side=False):
    out = pd.DataFrame(index=df.index)
    for base_col, cand_col, canonical in pairs:
        col = cand_col if use_candidate_side else base_col
        out[canonical] = df[col].astype(str)
    return out


def evaluate_candidate(base: pd.DataFrame, path: Path, df: pd.DataFrame):
    pairs = shared_keys(base, df)
    safe_features = [c for c in df.columns if is_safe_feature(c)]

    step_subset, step_method, step_col = infer_post_step1_rows(df)

    result = {
        "path": str(path),
        "rows": len(df),
        "columns": len(df.columns),
        "shared_key_count": len(pairs),
        "shared_keys": " | ".join(x[2] for x in pairs),
        "safe_feature_count": len(safe_features),
        "safe_features": " | ".join(safe_features),
        "step_column": step_col,
        "step_method": step_method,
        "post_step_rows": len(step_subset) if step_subset is not None else 0,
        "source_name_bonus": source_name_bonus(path),
        "merge_overlap": 0.0,
        "duplicate_key_rows": None,
        "score": 0.0,
        "status": "",
    }

    if len(pairs) < 2:
        result["status"] = "INSUFFICIENT_SHARED_KEYS"
        return result, None, None

    if step_subset is None:
        result["status"] = "NO_SAFE_POST_STEP1_SUBSET"
        return result, None, None

    if len(safe_features) == 0:
        result["status"] = "NO_DECISION_TIME_FEATURES"
        return result, None, None

    # Compare episode-key overlap.
    bkeys = canonical_key_frame(base, pairs, use_candidate_side=False)
    ckeys = canonical_key_frame(step_subset, pairs, use_candidate_side=True)

    key_names = [p[2] for p in pairs]

    btuples = set(map(tuple, bkeys[key_names].itertuples(index=False, name=None)))
    ctuples = list(map(tuple, ckeys[key_names].itertuples(index=False, name=None)))
    cset = set(ctuples)

    overlap = len(btuples & cset) / max(1, len(btuples))
    duplicates = len(ctuples) - len(cset)

    result["merge_overlap"] = overlap
    result["duplicate_key_rows"] = duplicates

    # Score strongly favors coverage and safe features, then source naming.
    result["score"] = (
        100.0 * overlap
        + 2.0 * min(len(safe_features), 20)
        + 2.0 * len(pairs)
        + float(result["source_name_bonus"])
        - 10.0 * (1 if duplicates > 0 else 0)
    )

    if duplicates > 0:
        result["status"] = "DUPLICATE_DECISION_ROWS"
    elif overlap <= 0:
        result["status"] = "NO_EPISODE_OVERLAP"
    else:
        result["status"] = "MERGE_CANDIDATE"

    return result, step_subset, safe_features


def main():
    args = parse_args()
    stage2 = args.stage2_root.resolve()
    paired = (
        args.paired.resolve()
        if args.paired is not None
        else (
            stage2 / "results" / "experiment15L_multiseed_paired_episodes.csv"
        ).resolve()
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print("STAGE 3 — EXPERIMENT 03: RECONSTRUCT VERIFIED DECISION-POINT STATE")
    print("=" * 112)
    print(f"Stage 2: {stage2}")
    print(f"Paired episode source: {paired}")

    if not paired.is_file():
        raise FileNotFoundError(paired)

    base = pd.read_csv(paired)
    if len(base) != 300:
        print(f"WARNING: paired source contains {len(base)} rows, expected 300.")

    # Bring in Stage 3 oracle labels if available.
    if STAGE3_ORACLE_PATH.is_file():
        oracle = pd.read_csv(STAGE3_ORACLE_PATH)
        if len(oracle) == len(base):
            for c in [
                "stage3_selective_label",
                "stage3_oracle_action",
                "stage3_decision_critical",
            ]:
                if c in oracle.columns and c not in base.columns:
                    base[c] = oracle[c].values

    inventory = []
    evaluated = []

    # Scan Stage 2 result CSVs, excluding aggregate and paired source itself.
    for p in sorted((stage2 / "results").rglob("*.csv")):
        if p.resolve() == paired:
            continue
        df, err = read_csv_safe(p)
        if err:
            inventory.append({
                "path": str(p),
                "rows": None,
                "columns": None,
                "status": f"READ_ERROR:{err}",
                "score": -1,
            })
            continue

        result, subset, features = evaluate_candidate(base, p, df)
        inventory.append(result)

        if subset is not None and features is not None:
            evaluated.append((result, p, subset, features))

    inv_df = pd.DataFrame(inventory)
    inv_path = RESULTS_DIR / "experiment03_candidate_log_inventory.csv"
    if len(inv_df):
        inv_df.sort_values(
            ["score", "merge_overlap", "safe_feature_count"],
            ascending=[False, False, False],
            na_position="last",
        ).to_csv(inv_path, index=False)
    else:
        inv_df.to_csv(inv_path, index=False)

    if args.show_candidates:
        print("\nTOP DECISION-POINT LOG CANDIDATES")
        print("-" * 112)
        top = sorted(
            inventory,
            key=lambda x: float(x.get("score", -1) or -1),
            reverse=True,
        )[:20]
        for r in top:
            print(
                f"score={float(r.get('score',0)):6.1f} "
                f"overlap={float(r.get('merge_overlap',0)):.1%} "
                f"rows={str(r.get('rows')):>5} "
                f"features={str(r.get('safe_feature_count')):>3} "
                f"{Path(r['path']).name}"
            )
            print(
                f"      status={r.get('status')} | "
                f"keys={r.get('shared_keys','')} | "
                f"step={r.get('step_method','')}"
            )

    # Keep only clean candidates with strong enough episode coverage.
    valid = [
        x for x in evaluated
        if x[0]["status"] == "MERGE_CANDIDATE"
        and x[0]["merge_overlap"] >= args.min_overlap
        and x[0]["duplicate_key_rows"] == 0
    ]
    valid.sort(key=lambda x: x[0]["score"], reverse=True)

    summary = {
        "experiment": "Stage 3 Experiment 03 — Reconstruct Verified Decision-Point State",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "paired_episode_source": str(paired),
        "paired_rows": len(base),
        "csv_logs_scanned": len(inventory),
        "valid_merge_candidates": len(valid),
        "selected_source": None,
        "reconstruction_succeeded": False,
    }

    if not valid:
        print("\nNO SAFE HIGH-COVERAGE DECISION-POINT LOG FOUND")
        print("-" * 112)
        print(
            "The script did not find a Stage 2 step log that simultaneously has "
            "episode keys, post-step-1 timing, decision-time features, and at "
            f"least {args.min_overlap:.0%} coverage."
        )
        print(
            "Use experiment03_candidate_log_inventory.csv to inspect the best "
            "candidate. The next step would be to add episode-level logging by "
            "re-running the frozen 15L harness without changing its policy logic."
        )
        summary["next_action"] = (
            "Inspect top inventory candidate or re-run frozen 15L with "
            "decision-point logging enabled."
        )

    else:
        result, source_path, subset, safe_features = valid[0]

        pairs = shared_keys(base, subset)
        base_keys = [p[0] for p in pairs]
        cand_keys = [p[1] for p in pairs]
        canonical = [p[2] for p in pairs]

        left = base.copy()
        right = subset.copy()

        # Canonical merge key names.
        for bcol, ccol, cname in pairs:
            left[f"__key_{cname}"] = left[bcol].astype(str)
            right[f"__key_{cname}"] = right[ccol].astype(str)

        merge_keys = [f"__key_{c}" for c in canonical]

        # Prefix imported Stage 2 features to preserve provenance.
        rename = {}
        for c in safe_features:
            if c not in merge_keys:
                rename[c] = f"dp_{norm(c)}"

        right_keep = merge_keys + list(rename.keys())
        right_small = right[right_keep].rename(columns=rename)

        merged = left.merge(
            right_small,
            on=merge_keys,
            how="left",
            validate="one_to_one",
        )

        imported_cols = list(rename.values())
        matched_mask = merged[imported_cols].notna().any(axis=1)
        matched_n = int(matched_mask.sum())
        coverage = matched_n / len(merged)

        # Remove temporary keys.
        merged.drop(columns=merge_keys, inplace=True)

        # Training table: identifiers + imported decision-time features + target.
        provenance_cols = [
            c for c in [
                "seed_set", "seed_base", "seed", "trial",
                "failure1", "failure2", "failure3"
            ]
            if c in merged.columns
        ]
        target_cols = [
            c for c in [
                "stage3_selective_label",
                "stage3_oracle_action",
                "stage3_decision_critical",
            ]
            if c in merged.columns
        ]

        train_cols = provenance_cols + imported_cols + target_cols
        train_cols = list(dict.fromkeys(train_cols))
        training = merged[train_cols].copy()

        reconstructed_path = (
            DATA_DIR / "experiment03_selective_replanning_decision_points.csv"
        )
        training_path = DATA_DIR / "experiment03_gate_training_table.csv"

        merged.to_csv(reconstructed_path, index=False)
        training.to_csv(training_path, index=False)

        print("\nRECONSTRUCTION SUCCEEDED")
        print("-" * 112)
        print(f"Selected source: {source_path}")
        print(f"Episode coverage: {coverage:.1%} ({matched_n}/{len(merged)})")
        print(f"Imported decision-time features: {len(imported_cols)}")
        for c in imported_cols:
            print(f"  + {c}")

        summary.update({
            "selected_source": str(source_path),
            "selected_step_method": result["step_method"],
            "shared_keys": canonical,
            "coverage": coverage,
            "matched_rows": matched_n,
            "imported_feature_count": len(imported_cols),
            "imported_features": imported_cols,
            "reconstruction_succeeded": True,
            "reconstructed_dataset": str(reconstructed_path),
            "training_table": str(training_path),
            "next_action": (
                "Proceed to Experiment 04: grouped, leakage-safe baseline "
                "classification of KEEP vs REPLAN on decision-critical cases."
            ),
        })

    summary_path = RESULTS_DIR / "experiment03_reconstruction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nOUTPUTS")
    print("-" * 112)
    print(inv_path)
    print(summary_path)
    if summary["reconstruction_succeeded"]:
        print(summary["reconstructed_dataset"])
        print(summary["training_table"])

    print("\nReconstruction succeeded:", summary["reconstruction_succeeded"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
