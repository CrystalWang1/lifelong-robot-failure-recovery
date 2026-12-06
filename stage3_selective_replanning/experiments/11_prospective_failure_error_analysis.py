#!/usr/bin/env python
"""
Stage 3 Experiment 11 — Prospective Failure and Gate-Error Analysis
==================================================================

Purpose
-------
Diagnose the five failures from the frozen prospective Stage 3 test WITHOUT
changing or retraining the gate.

The prospective Experiment 10B result was:
- Always KEEP:          82.33%
- Always REPLAN:        87.00%
- Frozen selective gate 98.33%
- Oracle ceiling:       99.33%

Thus:
- 2 episodes are expected to be ORACLE failures (both KEEP and REPLAN fail)
- 3 episodes are expected to be GATE errors (one baseline succeeds, but the
  frozen gate chooses the failing branch)

This experiment separates those two mechanisms and examines:
1. which failure triples produced them;
2. what the frozen gate probability was;
3. whether gate errors were close to the 0.5 threshold or high-confidence errors;
4. how the five frozen features differ from successful critical episodes;
5. whether the gate errors occupy unusual / outlying feature regions;
6. nearest development examples in standardized five-feature space.

IMPORTANT
---------
This is DIAGNOSTIC ONLY.
It does NOT alter the frozen model, features, threshold, or training data.

Inputs
------
data/experiment10B_prospective_paired_with_gate.csv
data/experiment06_merged_decision_outcomes.csv
models/experiment10A_frozen_compact_gate.joblib

Outputs
-------
results/experiment11_failure_cases.csv
results/experiment11_gate_errors.csv
results/experiment11_oracle_failures.csv
results/experiment11_feature_group_summary.csv
results/experiment11_nearest_development_cases.csv
results/experiment11_summary.json

Run
---
python experiments\\11_prospective_failure_error_analysis.py
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]

PROSPECTIVE_PATH = (
    STAGE3_ROOT / "data" / "experiment10B_prospective_paired_with_gate.csv"
)
DEVELOPMENT_PATH = (
    STAGE3_ROOT / "data" / "experiment06_merged_decision_outcomes.csv"
)
MODEL_PATH = (
    STAGE3_ROOT / "models" / "experiment10A_frozen_compact_gate.joblib"
)
RESULTS_DIR = STAGE3_ROOT / "results"

FEATURES = [
    "dp_local_best3_p",
    "dp_local_s2_state_change_magnitude",
    "dp_local_s2_last_action_changed_state",
    "dp_local_s2_ik_failed",
    "dp_local_s2_estimated_shift_m_filled",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prospective", type=Path, default=PROSPECTIVE_PATH)
    p.add_argument("--development", type=Path, default=DEVELOPMENT_PATH)
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.add_argument("--nearest-k", type=int, default=5)
    return p.parse_args()


def to_binary(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().all():
        return n.astype(int)
    mp = {
        "true": 1, "yes": 1, "success": 1, "succeeded": 1, "1": 1,
        "false": 0, "no": 0, "fail": 0, "failed": 0, "0": 0,
    }
    out = s.astype(str).str.strip().str.lower().map(mp)
    if out.isna().any():
        raise RuntimeError(f"Cannot convert {s.name} to binary.")
    return out.astype(int)


def safe_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def make_case_id(df):
    cols = []
    for c in ["seed_set", "seed_base", "seed", "trial"]:
        if c in df.columns:
            cols.append(c)
    if not cols:
        return pd.Series(np.arange(len(df)).astype(str), index=df.index)
    return df[cols].astype(str).agg("|".join, axis=1)


def failure_group(df):
    cols = [c for c in ["failure1", "failure2", "failure3"] if c in df.columns]
    if len(cols) == 3:
        return df[cols].astype(str).agg(" -> ".join, axis=1)
    return pd.Series(["UNKNOWN"] * len(df), index=df.index)


def classify_cases(df):
    keep = to_binary(df["15J_success"]).to_numpy()
    replan = to_binary(df["15K_v2_success"]).to_numpy()
    gate = to_binary(df["frozen_gate_success"]).to_numpy()

    choice = df["frozen_gate_choice"].astype(str).str.upper()
    gate_replan = choice.str.contains("REPLAN").astype(int).to_numpy()

    oracle = np.maximum(keep, replan)
    critical = (keep != replan).astype(int)

    true_better = np.where(
        (keep == 1) & (replan == 0), "KEEP",
        np.where(
            (keep == 0) & (replan == 1), "REPLAN",
            np.where(
                (keep == 1) & (replan == 1), "EQUIVALENT_SUCCESS",
                "ORACLE_FAIL",
            )
        )
    )

    case_type = np.where(
        oracle == 0,
        "ORACLE_FAILURE",
        np.where(
            gate == 0,
            "GATE_ERROR",
            np.where(critical == 1, "CORRECT_CRITICAL", "EQUIVALENT_SUCCESS")
        )
    )

    out = df.copy()
    out["case_id"] = make_case_id(out)
    out["failure_group"] = failure_group(out)
    out["keep_success"] = keep
    out["replan_success"] = replan
    out["oracle_success_calc"] = oracle
    out["decision_critical_calc"] = critical
    out["true_better_policy"] = true_better
    out["gate_selected_replan"] = gate_replan
    out["case_type"] = case_type

    if "frozen_gate_replan_probability" not in out.columns:
        raise RuntimeError("Missing frozen_gate_replan_probability.")
    out["distance_from_threshold"] = (
        pd.to_numeric(out["frozen_gate_replan_probability"], errors="coerce") - 0.5
    ).abs()
    out["signed_margin_replan"] = (
        pd.to_numeric(out["frozen_gate_replan_probability"], errors="coerce") - 0.5
    )

    # On critical cases, positive = gate assigned more probability to the true better policy.
    p = pd.to_numeric(out["frozen_gate_replan_probability"], errors="coerce")
    out["probability_assigned_to_true_better_policy"] = np.where(
        out["true_better_policy"].eq("REPLAN"),
        p,
        np.where(out["true_better_policy"].eq("KEEP"), 1 - p, np.nan),
    )

    return out


def extract_scaler_stats(model_artifact):
    pipe = model_artifact["pipeline"]
    prep = pipe.named_steps["prep"]

    # Experiment 10A has a single numeric transformer named "num".
    transformer = prep.named_transformers_["num"]
    imputer = transformer.named_steps["imputer"]
    scaler = transformer.named_steps["scale"]

    medians = np.asarray(imputer.statistics_, dtype=float)
    means = np.asarray(scaler.mean_, dtype=float)
    scales = np.asarray(scaler.scale_, dtype=float)

    return medians, means, scales


def standardized_matrix(df, medians, means, scales):
    X = df[FEATURES].copy()
    for c in FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    arr = X.to_numpy(dtype=float)
    for j in range(arr.shape[1]):
        miss = np.isnan(arr[:, j])
        arr[miss, j] = medians[j]

    safe_scales = np.where(scales == 0, 1.0, scales)
    return (arr - means) / safe_scales


def nearest_development_cases(prosp_cases, dev, artifact, k=5):
    medians, means, scales = extract_scaler_stats(artifact)

    dev_z = standardized_matrix(dev, medians, means, scales)
    p_z = standardized_matrix(prosp_cases, medians, means, scales)

    rows = []
    dev_case_ids = make_case_id(dev)
    dev_failures = failure_group(dev)

    dev_label_col = safe_col(
        dev,
        ["stage3_selective_label", "true_better_policy"]
    )

    for local_i, (idx, prow) in enumerate(prosp_cases.iterrows()):
        d = np.sqrt(((dev_z - p_z[local_i]) ** 2).sum(axis=1))
        nearest = np.argsort(d)[:k]

        for rank, j in enumerate(nearest, start=1):
            row = {
                "prospective_case_id": prow["case_id"],
                "prospective_case_type": prow["case_type"],
                "prospective_true_better_policy": prow["true_better_policy"],
                "prospective_gate_probability": prow["frozen_gate_replan_probability"],
                "nearest_rank": rank,
                "euclidean_distance_standardized_5d": float(d[j]),
                "development_case_id": dev_case_ids.iloc[j],
                "development_failure_group": dev_failures.iloc[j],
            }
            if dev_label_col:
                row["development_label"] = dev.iloc[j][dev_label_col]
            for f in FEATURES:
                row[f"prospective__{f}"] = prow[f]
                row[f"development__{f}"] = dev.iloc[j][f]
            rows.append(row)

    return pd.DataFrame(rows)


def feature_group_summary(df):
    groups = [
        "GATE_ERROR",
        "ORACLE_FAILURE",
        "CORRECT_CRITICAL",
        "EQUIVALENT_SUCCESS",
    ]

    rows = []
    for g in groups:
        sub = df[df["case_type"].eq(g)]
        if len(sub) == 0:
            continue
        for f in FEATURES:
            x = pd.to_numeric(sub[f], errors="coerce")
            rows.append({
                "case_type": g,
                "feature": f,
                "n": int(x.notna().sum()),
                "mean": float(x.mean()) if x.notna().any() else math.nan,
                "sd": float(x.std(ddof=1)) if x.notna().sum() > 1 else math.nan,
                "median": float(x.median()) if x.notna().any() else math.nan,
                "min": float(x.min()) if x.notna().any() else math.nan,
                "max": float(x.max()) if x.notna().any() else math.nan,
            })
    return pd.DataFrame(rows)


def compact_case_table(df):
    preferred = [
        "case_id",
        "seed_set",
        "seed_base",
        "seed",
        "trial",
        "failure1",
        "failure2",
        "failure3",
        "failure_group",
        "case_type",
        "true_better_policy",
        "15J_success",
        "15K_v2_success",
        "frozen_gate_choice",
        "frozen_gate_replan_probability",
        "distance_from_threshold",
        "probability_assigned_to_true_better_policy",
    ] + FEATURES

    return df[[c for c in preferred if c in df.columns]].copy()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 124)
    print("STAGE 3 — EXPERIMENT 11: PROSPECTIVE FAILURE AND GATE-ERROR ANALYSIS")
    print("=" * 124)
    print(f"Prospective input: {args.prospective.resolve()}")
    print(f"Development input: {args.development.resolve()}")
    print(f"Frozen model:      {args.model.resolve()}")

    for p in [args.prospective, args.development, args.model]:
        if not p.is_file():
            raise FileNotFoundError(p)

    prospect = pd.read_csv(args.prospective)
    dev = pd.read_csv(args.development)
    artifact = joblib.load(args.model)

    for f in FEATURES:
        if f not in prospect.columns:
            raise RuntimeError(f"Prospective file missing frozen feature: {f}")
        if f not in dev.columns:
            raise RuntimeError(f"Development file missing frozen feature: {f}")

    x = classify_cases(prospect)

    gate_errors = x[x["case_type"].eq("GATE_ERROR")].copy()
    oracle_failures = x[x["case_type"].eq("ORACLE_FAILURE")].copy()
    failure_cases = x[x["case_type"].isin(["GATE_ERROR", "ORACLE_FAILURE"])].copy()

    counts = x["case_type"].value_counts().to_dict()

    out_fail = RESULTS_DIR / "experiment11_failure_cases.csv"
    out_gate = RESULTS_DIR / "experiment11_gate_errors.csv"
    out_oracle = RESULTS_DIR / "experiment11_oracle_failures.csv"
    out_features = RESULTS_DIR / "experiment11_feature_group_summary.csv"
    out_nearest = RESULTS_DIR / "experiment11_nearest_development_cases.csv"
    out_summary = RESULTS_DIR / "experiment11_summary.json"

    compact_case_table(failure_cases).to_csv(out_fail, index=False)
    compact_case_table(gate_errors).to_csv(out_gate, index=False)
    compact_case_table(oracle_failures).to_csv(out_oracle, index=False)

    fsum = feature_group_summary(x)
    fsum.to_csv(out_features, index=False)

    nearest = nearest_development_cases(
        failure_cases,
        dev,
        artifact,
        k=args.nearest_k,
    )
    nearest.to_csv(out_nearest, index=False)

    # Gate-error confidence characterization.
    if len(gate_errors):
        gate_error_mean_true_prob = float(
            gate_errors["probability_assigned_to_true_better_policy"].mean()
        )
        gate_error_mean_margin = float(gate_errors["distance_from_threshold"].mean())
        gate_error_min_margin = float(gate_errors["distance_from_threshold"].min())
        gate_error_max_margin = float(gate_errors["distance_from_threshold"].max())
        close_errors = int((gate_errors["distance_from_threshold"] <= 0.10).sum())
        high_conf_errors = int((gate_errors["distance_from_threshold"] >= 0.25).sum())
    else:
        gate_error_mean_true_prob = math.nan
        gate_error_mean_margin = math.nan
        gate_error_min_margin = math.nan
        gate_error_max_margin = math.nan
        close_errors = 0
        high_conf_errors = 0

    # How many prospective critical decisions existed?
    n_critical = int(x["decision_critical_calc"].sum())
    n_oracle_fail = int((x["oracle_success_calc"] == 0).sum())
    n_gate_errors = len(gate_errors)

    # Gate accuracy only where one policy is actually better.
    crit = x["decision_critical_calc"].eq(1)
    correct_crit = x.loc[crit, "case_type"].eq("CORRECT_CRITICAL")
    critical_gate_accuracy = float(correct_crit.mean()) if crit.any() else math.nan

    summary = {
        "experiment": "Stage 3 Experiment 11 — prospective failure/error analysis",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_prospective_episodes": int(len(x)),
        "case_counts": {k: int(v) for k, v in counts.items()},
        "n_decision_critical": n_critical,
        "n_gate_errors": n_gate_errors,
        "n_oracle_failures": n_oracle_fail,
        "critical_gate_accuracy": critical_gate_accuracy,
        "gate_error_diagnostics": {
            "mean_probability_assigned_to_true_better_policy": gate_error_mean_true_prob,
            "mean_absolute_distance_from_0.5": gate_error_mean_margin,
            "min_absolute_distance_from_0.5": gate_error_min_margin,
            "max_absolute_distance_from_0.5": gate_error_max_margin,
            "n_within_0.10_of_threshold": close_errors,
            "n_high_confidence_errors_abs_margin_ge_0.25": high_conf_errors,
        },
        "interpretation_rule": (
            "Oracle failures are limitations of the underlying KEEP/REPLAN recovery "
            "policies, not selector errors. Gate errors are selector mistakes. "
            "Do not use these cases to retrain or alter the frozen gate; use them "
            "only to characterize limitations and motivate future work."
        ),
        "outputs": {
            "all_failures": str(out_fail),
            "gate_errors": str(out_gate),
            "oracle_failures": str(out_oracle),
            "feature_group_summary": str(out_features),
            "nearest_development_cases": str(out_nearest),
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCASE COUNTS")
    print("-" * 124)
    for name in [
        "EQUIVALENT_SUCCESS",
        "CORRECT_CRITICAL",
        "GATE_ERROR",
        "ORACLE_FAILURE",
    ]:
        print(f"{name:<28} {int(counts.get(name, 0)):>4}")
    print(f"{'DECISION-CRITICAL TOTAL':<28} {n_critical:>4}")
    print(f"{'CRITICAL GATE ACCURACY':<28} {critical_gate_accuracy:.3%}")

    print("\nGATE ERRORS")
    print("-" * 124)
    if len(gate_errors) == 0:
        print("None.")
    else:
        print(compact_case_table(gate_errors).to_string(index=False))

    print("\nORACLE FAILURES")
    print("-" * 124)
    if len(oracle_failures) == 0:
        print("None.")
    else:
        print(compact_case_table(oracle_failures).to_string(index=False))

    print("\nGATE-ERROR CONFIDENCE DIAGNOSTICS")
    print("-" * 124)
    print(f"Gate errors:                            {n_gate_errors}")
    print(f"Mean P(true better policy):             {gate_error_mean_true_prob:.4f}")
    print(f"Mean absolute distance from 0.5:        {gate_error_mean_margin:.4f}")
    print(f"Errors within 0.10 of threshold:        {close_errors}")
    print(f"High-confidence errors (margin >= .25): {high_conf_errors}")

    print("\nNEAREST DEVELOPMENT CASES TO EACH FAILURE")
    print("-" * 124)
    if nearest.empty:
        print("None.")
    else:
        show_cols = [
            "prospective_case_id",
            "prospective_case_type",
            "prospective_true_better_policy",
            "prospective_gate_probability",
            "nearest_rank",
            "euclidean_distance_standardized_5d",
            "development_case_id",
            "development_failure_group",
            "development_label",
        ]
        print(nearest[[c for c in show_cols if c in nearest.columns]].to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 124)
    for p in [
        out_fail, out_gate, out_oracle, out_features, out_nearest, out_summary
    ]:
        print(p)

    print("\nIMPORTANT")
    print("-" * 124)
    print(
        "Experiment 11 is diagnostic only. Do NOT retune the frozen Stage 3 gate "
        "from these prospective failures."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
