#!/usr/bin/env python
"""
Stage 3 Experiment 09 — Minimal Gate and Mechanism Audit
========================================================

Motivation
----------
Experiment 08 showed:
- leave-one-failure-triple-out recovery remains 98.0% for plan_only and
  state_plus_plan;
- verified_state alone reaches 97.33%;
- a simple plan-signature lookup performs poorly;
- the strongest stable logistic coefficient is dp_local_best3_p, with a
  negative sign for REPLAN.

This experiment asks whether selective replanning can be reduced to a much
simpler, interpretable decision rule.

Core hypothesis
---------------
Lower confidence in the original remaining plan should increase the value of
replanning after verified action 1.

Evaluation
----------
Two grouped CV schemes:
1) leave-one-seed-set-out
2) leave-one-exact-failure-triple-out

Models / feature sets:
- confidence_threshold:
    training-only threshold on dp_local_best3_p;
    direction and threshold selected from critical training cases only.
- confidence_logistic:
    logistic regression using only dp_local_best3_p.
- confidence_plus_key_state:
    best3_p + four strongest post-action state signals from Experiment 08.
- key_state_only:
    those four state signals without plan confidence.
- verified_state:
    all 18 post-action verified state variables.
- state_plus_plan:
    full compact 23-feature Stage 3 gate.

No final outcomes, failure identities, or held-out labels are used as inputs.

Input
-----
data/experiment06_merged_decision_outcomes.csv

Outputs
-------
results/experiment09_model_summary.csv
results/experiment09_fold_metrics.csv
results/experiment09_oof_predictions.csv
results/experiment09_thresholds.csv
results/experiment09_summary.json

Run
---
python experiments\\09_minimal_gate_mechanism_audit.py
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
INPUT_PATH = STAGE3_ROOT / "data" / "experiment06_merged_decision_outcomes.csv"
RESULTS_DIR = STAGE3_ROOT / "results"

KEEP_LABEL = "KEEP_BETTER"
REPLAN_LABEL = "REPLAN_BETTER"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=INPUT_PATH)
    p.add_argument("--random-state", type=int, default=20261019)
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


def make_failure_group(df):
    return (
        df["failure1"].astype(str)
        + " -> "
        + df["failure2"].astype(str)
        + " -> "
        + df["failure3"].astype(str)
    )


def build_feature_sets(df):
    state_suffixes = [
        "front_min_clearance_m",
        "front_blockage_fraction",
        "lidar_best_heading_deg",
        "lidar_heading_span_deg",
        "lidar_best_margin_m",
        "lidar_confidence",
        "visibility_fraction",
        "valid_depth_fraction",
        "perception_confidence",
        "estimated_shift_m_filled",
        "shift_measurement_available",
        "observed_base_error_m",
        "ik_failed",
        "no_progress_count",
        "same_action_count",
        "last_action_changed_state",
        "state_change_magnitude",
        "repeated_no_progress_flag",
    ]
    state = [
        "dp_local_s2_" + s
        for s in state_suffixes
        if "dp_local_s2_" + s in df.columns
    ]
    if len(state) != 18:
        raise RuntimeError(f"Expected 18 state variables; found {len(state)}.")

    confidence = "dp_local_best3_p"
    if confidence not in df.columns:
        raise RuntimeError(f"Missing {confidence}")

    plan = [
        c for c in [
            "dp_local_best3_p",
            "dp_local_best3_sequence_0",
            "dp_local_best3_sequence_1",
            "dp_local_best3_sequence_2",
            "dp_local_a1",
        ]
        if c in df.columns
    ]

    key_state = [
        c for c in [
            "dp_local_s2_state_change_magnitude",
            "dp_local_s2_last_action_changed_state",
            "dp_local_s2_ik_failed",
            "dp_local_s2_estimated_shift_m_filled",
        ]
        if c in df.columns
    ]
    if len(key_state) != 4:
        raise RuntimeError(f"Expected four key state features; found {key_state}")

    return {
        "confidence_logistic": [confidence],
        "confidence_plus_key_state": [confidence] + key_state,
        "key_state_only": key_state,
        "verified_state": state,
        "state_plus_plan": state + plan,
    }


def make_logistic(X, random_state):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]

    transformers = []
    if num:
        transformers.append((
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            num,
        ))
    if cat:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat,
        ))

    prep = ColumnTransformer(transformers)
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=1.0,
        solver="liblinear",
        random_state=random_state,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def policy_success(pred_replan, keep_success, replan_success):
    return np.where(
        np.asarray(pred_replan, dtype=int) == 1,
        np.asarray(replan_success, dtype=int),
        np.asarray(keep_success, dtype=int),
    ).astype(int)


def candidate_thresholds(values):
    vals = np.sort(pd.Series(values).dropna().unique())
    if len(vals) == 0:
        return [0.5]
    if len(vals) == 1:
        return [float(vals[0])]
    mids = ((vals[:-1] + vals[1:]) / 2.0).tolist()
    eps = max(1e-9, float(np.ptp(vals)) * 1e-6)
    return [float(vals[0] - eps)] + [float(x) for x in mids] + [float(vals[-1] + eps)]


def fit_threshold_rule(x_train, y_train):
    """
    Select threshold and direction using ONLY critical training cases.
    y=1 means REPLAN_BETTER.

    Tests:
        replan if x < threshold
        replan if x > threshold

    Selection criterion:
      1. balanced accuracy
      2. accuracy
      3. threshold nearest training median (deterministic tie break)
    """
    x = pd.to_numeric(pd.Series(x_train), errors="coerce")
    med = float(x.median())
    x = x.fillna(med).to_numpy()
    y = np.asarray(y_train, dtype=int)

    best = None
    for threshold in candidate_thresholds(x):
        for direction in ("lt", "gt"):
            if direction == "lt":
                pred = (x < threshold).astype(int)
            else:
                pred = (x > threshold).astype(int)

            bal = float(balanced_accuracy_score(y, pred))
            acc = float(accuracy_score(y, pred))
            tie = -abs(float(threshold) - med)
            key = (bal, acc, tie)

            if best is None or key > best["key"]:
                best = {
                    "threshold": float(threshold),
                    "direction": direction,
                    "balanced_accuracy": bal,
                    "accuracy": acc,
                    "median_impute": med,
                    "key": key,
                }
    return best


def apply_threshold_rule(x, rule):
    s = pd.to_numeric(pd.Series(x), errors="coerce").fillna(rule["median_impute"])
    if rule["direction"] == "lt":
        return (s.to_numpy() < rule["threshold"]).astype(int)
    return (s.to_numpy() > rule["threshold"]).astype(int)


def group_schemes(df):
    return {
        "leave_one_seed_set_out": df["seed_set"].astype(str),
        "leave_one_failure_triple_out": df["failure_group"].astype(str),
    }


def evaluate_scheme(df, group_series, scheme_name, feature_sets, random_state):
    keep_success = to_binary(df["15J_success"])
    replan_success = to_binary(df["15K_v2_success"])
    critical = df["stage3_decision_critical"].astype(int).eq(1)

    groups = group_series.drop_duplicates().tolist()
    oof_rows = []
    fold_rows = []
    threshold_rows = []

    model_specs = ["confidence_threshold"] + list(feature_sets.keys())

    for spec in model_specs:
        pred_all = pd.Series(index=df.index, dtype=float)

        for fold_i, g in enumerate(groups):
            test_mask = group_series.eq(g)
            train_mask = ~test_mask
            train_critical = train_mask & critical

            train = df.loc[train_critical]
            test = df.loc[test_mask]

            y_train = train["stage3_selective_label"].map({
                KEEP_LABEL: 0,
                REPLAN_LABEL: 1,
            })

            if y_train.nunique() < 2:
                pred = np.repeat(int(y_train.iloc[0]), len(test))
                fit_note = "single_class_fallback"
            elif spec == "confidence_threshold":
                rule = fit_threshold_rule(
                    train["dp_local_best3_p"],
                    y_train,
                )
                pred = apply_threshold_rule(
                    test["dp_local_best3_p"],
                    rule,
                )
                fit_note = "threshold_fit"
                threshold_rows.append({
                    "cv_scheme": scheme_name,
                    "heldout_group": g,
                    "threshold": rule["threshold"],
                    "direction": rule["direction"],
                    "train_balanced_accuracy": rule["balanced_accuracy"],
                    "train_accuracy": rule["accuracy"],
                    "train_median_impute": rule["median_impute"],
                })
            else:
                features = feature_sets[spec]
                model = make_logistic(
                    train[features],
                    random_state + fold_i,
                )
                model.fit(train[features], y_train)
                pred = model.predict(test[features]).astype(int)
                fit_note = "logistic_fit"

            pred_all.loc[test.index] = pred

            tec = critical.loc[test.index]
            if tec.sum():
                y_true = (
                    test.loc[tec, "stage3_selective_label"]
                    .map({KEEP_LABEL: 0, REPLAN_LABEL: 1})
                )
                y_pred = pd.Series(pred, index=test.index).loc[tec]
                crit_acc = float(accuracy_score(y_true, y_pred))
                crit_bal = float(balanced_accuracy_score(y_true, y_pred))
            else:
                crit_acc = math.nan
                crit_bal = math.nan

            suc = policy_success(
                pred,
                keep_success.loc[test.index],
                replan_success.loc[test.index],
            )

            fold_rows.append({
                "cv_scheme": scheme_name,
                "model_spec": spec,
                "heldout_group": g,
                "n_test": int(test_mask.sum()),
                "n_test_critical": int(tec.sum()),
                "critical_accuracy": crit_acc,
                "critical_balanced_accuracy": crit_bal,
                "policy_success_rate": float(suc.mean()),
                "replan_rate": float(np.mean(pred)),
                "fit_note": fit_note,
            })

        pred_all = pred_all.astype(int)
        learned = policy_success(pred_all, keep_success, replan_success)

        for idx in df.index:
            oof_rows.append({
                "cv_scheme": scheme_name,
                "model_spec": spec,
                "row_index": int(idx),
                "group": group_series.loc[idx],
                "decision_critical": int(critical.loc[idx]),
                "true_label": df.loc[idx, "stage3_selective_label"],
                "predicted_replan": int(pred_all.loc[idx]),
                "predicted_choice": (
                    "REPLAN" if int(pred_all.loc[idx]) == 1 else "KEEP_PLAN"
                ),
                "learned_policy_success": int(learned[idx]),
                "15J_success": int(keep_success.loc[idx]),
                "15K_v2_success": int(replan_success.loc[idx]),
            })

    return (
        pd.DataFrame(oof_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(threshold_rows),
    )


def aggregate(df, oof):
    keep_base = float(to_binary(df["15J_success"]).mean())
    replan_base = float(to_binary(df["15K_v2_success"]).mean())
    oracle = float(
        np.maximum(
            to_binary(df["15J_success"]),
            to_binary(df["15K_v2_success"]),
        ).mean()
    )

    rows = []
    for (scheme, spec), sub in oof.groupby(["cv_scheme", "model_spec"]):
        crit = sub["decision_critical"].eq(1)
        yt = sub.loc[crit, "true_label"].map({
            KEEP_LABEL: 0,
            REPLAN_LABEL: 1,
        })
        yp = sub.loc[crit, "predicted_replan"]

        success = float(sub["learned_policy_success"].mean())

        rows.append({
            "cv_scheme": scheme,
            "model_spec": spec,
            "critical_accuracy": float(accuracy_score(yt, yp)),
            "critical_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "policy_success_rate": success,
            "gain_vs_keep_pp": 100 * (success - keep_base),
            "gain_vs_replan_pp": 100 * (success - replan_base),
            "gap_to_oracle_pp": 100 * (oracle - success),
            "replan_rate": float(sub["predicted_replan"].mean()),
        })

    return pd.DataFrame(rows).sort_values(
        ["cv_scheme", "policy_success_rate", "critical_balanced_accuracy"],
        ascending=[True, False, False],
    )


def main():
    args = parse_args()
    path = args.input.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 122)
    print("STAGE 3 — EXPERIMENT 09: MINIMAL GATE AND MECHANISM AUDIT")
    print("=" * 122)
    print(f"Input: {path}")

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path).copy()
    df["failure_group"] = make_failure_group(df)

    fs = build_feature_sets(df)

    all_oof = []
    all_folds = []
    all_thresholds = []

    for scheme_name, groups in group_schemes(df).items():
        oof, folds, thresholds = evaluate_scheme(
            df,
            groups,
            scheme_name,
            fs,
            args.random_state,
        )
        all_oof.append(oof)
        all_folds.append(folds)
        all_thresholds.append(thresholds)

    oof = pd.concat(all_oof, ignore_index=True)
    folds = pd.concat(all_folds, ignore_index=True)
    thresholds = pd.concat(all_thresholds, ignore_index=True)

    summary = aggregate(df, oof)

    out_summary = RESULTS_DIR / "experiment09_model_summary.csv"
    out_folds = RESULTS_DIR / "experiment09_fold_metrics.csv"
    out_oof = RESULTS_DIR / "experiment09_oof_predictions.csv"
    out_thresholds = RESULTS_DIR / "experiment09_thresholds.csv"
    out_json = RESULTS_DIR / "experiment09_summary.json"

    summary.to_csv(out_summary, index=False)
    folds.to_csv(out_folds, index=False)
    oof.to_csv(out_oof, index=False)
    thresholds.to_csv(out_thresholds, index=False)

    threshold_stats = {}
    if not thresholds.empty:
        for scheme, sub in thresholds.groupby("cv_scheme"):
            threshold_stats[scheme] = {
                "n_folds": len(sub),
                "direction_counts": sub["direction"].value_counts().to_dict(),
                "threshold_mean": float(sub["threshold"].mean()),
                "threshold_sd": float(sub["threshold"].std(ddof=1))
                    if len(sub) > 1 else 0.0,
                "threshold_min": float(sub["threshold"].min()),
                "threshold_max": float(sub["threshold"].max()),
            }

    payload = {
        "experiment": "Stage 3 Experiment 09 — minimal gate mechanism audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "feature_sets": fs,
        "threshold_stats": threshold_stats,
        "interpretation": (
            "If confidence_threshold or confidence_logistic approaches the "
            "full state_plus_plan gate under both grouped CV schemes, the main "
            "mechanism is interpretable: replan when the original remaining "
            "plan has low predicted success after verified execution. If key "
            "state features add a consistent gain, the stronger claim is that "
            "selective replanning combines plan confidence with execution "
            "deviation signals."
        ),
        "outputs": {
            "model_summary": str(out_summary),
            "fold_metrics": str(out_folds),
            "oof_predictions": str(out_oof),
            "thresholds": str(out_thresholds),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nMINIMAL-GATE RESULTS")
    print("-" * 122)
    print(summary.to_string(index=False))

    print("\nTHRESHOLD STABILITY")
    print("-" * 122)
    if thresholds.empty:
        print("No thresholds were fit.")
    else:
        for scheme, st in threshold_stats.items():
            print(f"{scheme}")
            print(f"  directions: {st['direction_counts']}")
            print(
                f"  threshold: mean={st['threshold_mean']:.6f}, "
                f"sd={st['threshold_sd']:.6f}, "
                f"range=[{st['threshold_min']:.6f}, {st['threshold_max']:.6f}]"
            )

    print("\nOUTPUTS")
    print("-" * 122)
    print(out_summary)
    print(out_folds)
    print(out_oof)
    print(out_thresholds)
    print(out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
