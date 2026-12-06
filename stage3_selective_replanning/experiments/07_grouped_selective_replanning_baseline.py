#!/usr/bin/env python
"""
Stage 3 Experiment 07 — Grouped Selective-Replanning Baseline
=============================================================

Scientific question
-------------------
Can the robot use ONLY information available after verified action 1 to decide
whether to KEEP the remaining original plan or REPLAN, and thereby outperform
the Stage 2 unconditional baselines?

Evaluation design
-----------------
- Leave-one-seed-set-out cross-validation (5 independent Stage 2 seed sets).
- Training uses ONLY decision-critical episodes:
      KEEP_BETTER   = 15J succeeds, 15K-v2 fails
      REPLAN_BETTER = 15K-v2 succeeds, 15J fails
  Equivalent episodes are excluded from classifier fitting because either
  decision succeeds there and thus provides no preference signal.
- The learned gate is then applied to ALL held-out episodes.
- Final policy success is computed from the actually observed paired Stage 2
  outcomes:
      choose KEEP   -> use 15J_success
      choose REPLAN -> use 15K_v2_success
- No seed, failure identity, final outcome, oracle label, or future-step
  information is used as a predictor.

Primary compact feature sets
----------------------------
1) verified_state:
   The 18 post-action-1 `dp_local_s2_*` state variables.

2) state_plus_plan:
   verified_state plus the already-available pre-decision plan information:
   - dp_local_best3_p
   - dp_local_best3_sequence_0/1/2
   - dp_local_a1

This compact design is intentional. Experiment 06 exposed hundreds of internal
variables, but 300 total episodes / 97 decision-critical episodes are far too
few to justify training on 430 predictors.

Models
------
- Logistic regression with preprocessing.
- Random forest as a nonlinear comparison.

Baselines
---------
- Always KEEP       = Stage 2 15J
- Always REPLAN     = Stage 2 15K-v2
- Oracle selector   = choose whichever succeeds (upper bound)

Inputs
------
data/experiment06_merged_decision_outcomes.csv

Outputs
-------
results/experiment07_oof_predictions.csv
results/experiment07_fold_metrics.csv
results/experiment07_model_summary.csv
results/experiment07_statistical_comparisons.csv
results/experiment07_summary.json

Run
---
python experiments\\07_grouped_selective_replanning_baseline.py
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)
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


def to_binary(s: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)

    n = pd.to_numeric(s, errors="coerce")
    if n.notna().all() and set(n.unique()).issubset({0, 1, 0.0, 1.0}):
        return n.astype(int)

    mp = {
        "true": 1, "yes": 1, "success": 1, "succeeded": 1, "1": 1,
        "false": 0, "no": 0, "fail": 0, "failed": 0, "0": 0,
    }
    out = s.astype(str).str.strip().str.lower().map(mp)
    if out.isna().any():
        raise RuntimeError(f"Cannot convert {name} to binary.")
    return out.astype(int)


def build_feature_sets(df: pd.DataFrame):
    state = sorted(
        c for c in df.columns
        if c.startswith("dp_local_s2_")
    )

    expected_state_suffixes = [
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

    preferred_state = []
    for suffix in expected_state_suffixes:
        col = "dp_local_s2_" + suffix
        if col in df.columns:
            preferred_state.append(col)

    # Use explicit 18-feature verified state if all are found.
    if len(preferred_state) == 18:
        state = preferred_state

    plan_candidates = [
        "dp_local_best3_p",
        "dp_local_best3_sequence_0",
        "dp_local_best3_sequence_1",
        "dp_local_best3_sequence_2",
        "dp_local_a1",
    ]
    plan = [c for c in plan_candidates if c in df.columns]

    if len(state) < 10:
        raise RuntimeError(
            "Could not identify the verified post-action state feature block. "
            f"Found only {len(state)} dp_local_s2_* columns."
        )

    return {
        "verified_state": state,
        "state_plus_plan": state + plan,
    }


def make_preprocessor(X: pd.DataFrame):
    numeric = [
        c for c in X.columns
        if pd.api.types.is_numeric_dtype(X[c])
    ]
    categorical = [c for c in X.columns if c not in numeric]

    transformers = []

    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, numeric))

    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", cat_pipe, categorical))

    return ColumnTransformer(transformers=transformers), numeric, categorical


def build_model(model_name: str, X_train: pd.DataFrame, random_state: int):
    prep, numeric, categorical = make_preprocessor(X_train)

    if model_name == "logistic":
        clf = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            C=1.0,
            solver="liblinear",
            random_state=random_state,
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(model_name)

    return Pipeline([
        ("prep", prep),
        ("clf", clf),
    ]), numeric, categorical


def exact_paired_test(a_success, b_success):
    """
    Exact two-sided McNemar test using only discordant pairs.
    Returns counts and exact binomial p-value.
    """
    a = np.asarray(a_success, dtype=int)
    b = np.asarray(b_success, dtype=int)

    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    discordant = a_only + b_only

    if discordant == 0:
        p = 1.0
    else:
        p = float(
            binomtest(
                k=min(a_only, b_only),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "a_only_success": a_only,
        "b_only_success": b_only,
        "discordant_pairs": discordant,
        "exact_two_sided_p": p,
    }


def policy_success_from_choice(choice, keep_success, replan_success):
    choice = np.asarray(choice)
    keep_success = np.asarray(keep_success, dtype=int)
    replan_success = np.asarray(replan_success, dtype=int)

    return np.where(
        choice == "REPLAN",
        replan_success,
        keep_success,
    ).astype(int)


def main():
    args = parse_args()
    input_path = args.input.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("STAGE 3 — EXPERIMENT 07: GROUPED SELECTIVE-REPLANNING BASELINE")
    print("=" * 118)
    print(f"Input: {input_path}")

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    df = pd.read_csv(input_path)

    required = [
        "seed_set",
        "15J_success",
        "15K_v2_success",
        "stage3_selective_label",
        "stage3_decision_critical",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    keep_success = to_binary(df["15J_success"], "15J_success")
    replan_success = to_binary(df["15K_v2_success"], "15K_v2_success")
    critical = df["stage3_decision_critical"].astype(int).eq(1)

    n_total = len(df)
    n_critical = int(critical.sum())

    if n_total != 300 or n_critical != 97:
        raise RuntimeError(
            f"Expected 300 total / 97 decision-critical; got "
            f"{n_total} / {n_critical}."
        )

    feature_sets = build_feature_sets(df)

    print("\nFEATURE SETS")
    print("-" * 118)
    for name, cols in feature_sets.items():
        print(f"{name:<24} {len(cols)} feature(s)")
        for c in cols:
            print(f"    {c}")

    groups = sorted(df["seed_set"].dropna().unique().tolist())
    if len(groups) != 5:
        raise RuntimeError(
            f"Expected 5 independent seed sets; found {groups}"
        )

    model_names = ["logistic", "random_forest"]

    oof_rows = []
    fold_rows = []

    for feature_set_name, features in feature_sets.items():
        for model_name in model_names:
            print(
                f"\nEvaluating {model_name} / {feature_set_name} "
                f"with leave-one-seed-set-out CV..."
            )

            for heldout in groups:
                test_mask = df["seed_set"].eq(heldout)
                train_mask = ~test_mask

                # Preference learning only on decision-critical training cases.
                train_critical = train_mask & critical
                test_critical = test_mask & critical

                train_df = df.loc[train_critical].copy()
                test_df = df.loc[test_mask].copy()

                X_train = train_df[features].copy()
                X_test = test_df[features].copy()

                y_train = train_df["stage3_selective_label"].map({
                    KEEP_LABEL: 0,
                    REPLAN_LABEL: 1,
                })

                if y_train.isna().any():
                    raise RuntimeError(
                        "Unexpected EQUIVALENT label in critical training subset."
                    )

                # Fallback if a fold somehow contains one class only.
                if y_train.nunique() < 2:
                    pred_replan = np.repeat(int(y_train.iloc[0]), len(X_test))
                    model_note = "single_class_fallback"
                else:
                    model, _, _ = build_model(
                        model_name,
                        X_train,
                        args.random_state + int(heldout),
                    )
                    model.fit(X_train, y_train)
                    pred_replan = model.predict(X_test).astype(int)
                    model_note = "fit"

                pred_choice = np.where(
                    pred_replan == 1,
                    "REPLAN",
                    "KEEP_PLAN",
                )

                test_keep = keep_success.loc[test_mask].to_numpy()
                test_replan = replan_success.loc[test_mask].to_numpy()

                learned_success = policy_success_from_choice(
                    pred_choice,
                    test_keep,
                    test_replan,
                )

                # Baselines and oracle on same held-out episodes.
                keep_policy = test_keep
                replan_policy = test_replan
                oracle_policy = np.maximum(test_keep, test_replan)

                # Critical-case preference classification.
                heldout_indices = np.flatnonzero(test_mask.to_numpy())
                critical_local = critical.loc[test_mask].to_numpy()

                true_pref = (
                    df.loc[test_mask, "stage3_selective_label"]
                    .map({KEEP_LABEL: 0, REPLAN_LABEL: 1})
                    .to_numpy()
                )

                if critical_local.sum() > 0:
                    crit_true = true_pref[critical_local]
                    crit_pred = pred_replan[critical_local]
                    crit_acc = float(accuracy_score(crit_true, crit_pred))
                    crit_bal = float(
                        balanced_accuracy_score(crit_true, crit_pred)
                    )
                    cm = confusion_matrix(
                        crit_true,
                        crit_pred,
                        labels=[0, 1],
                    )
                    tn, fp, fn, tp = cm.ravel()
                else:
                    crit_acc = math.nan
                    crit_bal = math.nan
                    tn = fp = fn = tp = 0

                fold_rows.append({
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "heldout_seed_set": heldout,
                    "train_critical_n": int(len(train_df)),
                    "test_n": int(test_mask.sum()),
                    "test_critical_n": int(test_critical.sum()),
                    "critical_accuracy": crit_acc,
                    "critical_balanced_accuracy": crit_bal,
                    "critical_keep_correct": int(tn),
                    "critical_keep_misclassified_replan": int(fp),
                    "critical_replan_misclassified_keep": int(fn),
                    "critical_replan_correct": int(tp),
                    "learned_policy_success_rate": float(learned_success.mean()),
                    "always_keep_success_rate": float(keep_policy.mean()),
                    "always_replan_success_rate": float(replan_policy.mean()),
                    "oracle_success_rate": float(oracle_policy.mean()),
                    "learned_replan_rate": float((pred_replan == 1).mean()),
                    "fit_note": model_note,
                })

                test_rows = df.loc[test_mask].copy().reset_index()
                for j in range(len(test_rows)):
                    original_idx = int(test_rows.loc[j, "index"])
                    oof_rows.append({
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "row_index": original_idx,
                        "seed_set": df.loc[original_idx, "seed_set"],
                        "seed_base": df.loc[original_idx, "seed_base"]
                            if "seed_base" in df.columns else None,
                        "seed": df.loc[original_idx, "seed"]
                            if "seed" in df.columns else None,
                        "stage3_selective_label": df.loc[
                            original_idx, "stage3_selective_label"
                        ],
                        "decision_critical": int(critical.loc[original_idx]),
                        "predicted_choice": pred_choice[j],
                        "predicted_replan": int(pred_replan[j]),
                        "15J_success": int(keep_success.loc[original_idx]),
                        "15K_v2_success": int(replan_success.loc[original_idx]),
                        "learned_policy_success": int(learned_success[j]),
                        "oracle_success": int(
                            max(
                                keep_success.loc[original_idx],
                                replan_success.loc[original_idx],
                            )
                        ),
                    })

    oof = pd.DataFrame(oof_rows)
    folds = pd.DataFrame(fold_rows)

    # ------------------------------------------------------------------
    # Aggregate model comparison from pooled OOF predictions.
    # ------------------------------------------------------------------
    summary_rows = []
    stat_rows = []

    for feature_set_name in feature_sets:
        for model_name in model_names:
            sub = oof[
                (oof["feature_set"] == feature_set_name)
                & (oof["model"] == model_name)
            ].copy()

            if len(sub) != 300:
                raise RuntimeError(
                    f"OOF coverage error for {feature_set_name}/{model_name}: "
                    f"{len(sub)} rows."
                )

            crit = sub["decision_critical"].eq(1)
            true = sub.loc[crit, "stage3_selective_label"].map({
                KEEP_LABEL: 0,
                REPLAN_LABEL: 1,
            })
            pred = sub.loc[crit, "predicted_replan"]

            learned_rate = float(sub["learned_policy_success"].mean())
            keep_rate = float(sub["15J_success"].mean())
            replan_rate = float(sub["15K_v2_success"].mean())
            oracle_rate = float(sub["oracle_success"].mean())

            summary_rows.append({
                "feature_set": feature_set_name,
                "model": model_name,
                "n_episodes": len(sub),
                "n_decision_critical": int(crit.sum()),
                "critical_accuracy": float(accuracy_score(true, pred)),
                "critical_balanced_accuracy": float(
                    balanced_accuracy_score(true, pred)
                ),
                "learned_policy_success_rate": learned_rate,
                "always_keep_success_rate": keep_rate,
                "always_replan_success_rate": replan_rate,
                "oracle_success_rate": oracle_rate,
                "gain_vs_keep_pp": 100.0 * (learned_rate - keep_rate),
                "gain_vs_replan_pp": 100.0 * (learned_rate - replan_rate),
                "gap_to_oracle_pp": 100.0 * (oracle_rate - learned_rate),
                "learned_replan_rate": float(
                    sub["predicted_replan"].mean()
                ),
            })

            for baseline_name, baseline_col in [
                ("always_keep", "15J_success"),
                ("always_replan", "15K_v2_success"),
            ]:
                st = exact_paired_test(
                    sub["learned_policy_success"],
                    sub[baseline_col],
                )
                stat_rows.append({
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "comparison": f"learned_vs_{baseline_name}",
                    **st,
                })

    model_summary = pd.DataFrame(summary_rows).sort_values(
        ["learned_policy_success_rate", "critical_balanced_accuracy"],
        ascending=[False, False],
    )
    stats = pd.DataFrame(stat_rows)

    # ------------------------------------------------------------------
    # Select best OOF architecture, without claiming final model yet.
    # ------------------------------------------------------------------
    best = model_summary.iloc[0].to_dict()

    # Baseline/oracle constants from the actual dataset.
    base_keep = float(keep_success.mean())
    base_replan = float(replan_success.mean())
    oracle = float(np.maximum(keep_success, replan_success).mean())

    output_oof = RESULTS_DIR / "experiment07_oof_predictions.csv"
    output_folds = RESULTS_DIR / "experiment07_fold_metrics.csv"
    output_models = RESULTS_DIR / "experiment07_model_summary.csv"
    output_stats = RESULTS_DIR / "experiment07_statistical_comparisons.csv"
    output_json = RESULTS_DIR / "experiment07_summary.json"

    oof.to_csv(output_oof, index=False)
    folds.to_csv(output_folds, index=False)
    model_summary.to_csv(output_models, index=False)
    stats.to_csv(output_stats, index=False)

    payload = {
        "experiment": "Stage 3 Experiment 07 — grouped selective replanning baseline",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "leave-one-seed-set-out cross-validation",
        "n_total": n_total,
        "n_decision_critical": n_critical,
        "seed_sets": groups,
        "feature_sets": feature_sets,
        "baselines": {
            "always_keep_stage2_15J": base_keep,
            "always_replan_stage2_15K_v2": base_replan,
            "oracle_selector": oracle,
        },
        "best_oof_configuration": best,
        "important_interpretation": (
            "This is cross-validated policy evaluation, not a final frozen "
            "Stage 3 model. A learned gate is scientifically interesting only "
            "if it improves held-out recovery over Always REPLAN and the gain "
            "is not driven by one seed set."
        ),
        "outputs": {
            "oof_predictions": str(output_oof),
            "fold_metrics": str(output_folds),
            "model_summary": str(output_models),
            "statistical_comparisons": str(output_stats),
        },
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nBASELINES")
    print("-" * 118)
    print(f"Always KEEP (15J):       {base_keep:.3%}")
    print(f"Always REPLAN (15K-v2):  {base_replan:.3%}")
    print(f"Oracle selector ceiling: {oracle:.3%}")

    print("\nGROUPED OOF MODEL RESULTS")
    print("-" * 118)
    display_cols = [
        "feature_set",
        "model",
        "critical_accuracy",
        "critical_balanced_accuracy",
        "learned_policy_success_rate",
        "gain_vs_keep_pp",
        "gain_vs_replan_pp",
        "gap_to_oracle_pp",
        "learned_replan_rate",
    ]
    print(model_summary[display_cols].to_string(index=False))

    print("\nBEST OOF CONFIGURATION")
    print("-" * 118)
    print(f"Feature set:                 {best['feature_set']}")
    print(f"Model:                       {best['model']}")
    print(f"Critical accuracy:           {best['critical_accuracy']:.3%}")
    print(
        f"Critical balanced accuracy:  "
        f"{best['critical_balanced_accuracy']:.3%}"
    )
    print(
        f"Learned policy success:      "
        f"{best['learned_policy_success_rate']:.3%}"
    )
    print(f"Gain vs Always KEEP:         {best['gain_vs_keep_pp']:+.2f} pp")
    print(
        f"Gain vs Always REPLAN:       "
        f"{best['gain_vs_replan_pp']:+.2f} pp"
    )
    print(f"Gap to oracle:               {best['gap_to_oracle_pp']:.2f} pp")

    print("\nPER-SEED FOLD RESULTS FOR BEST CONFIGURATION")
    print("-" * 118)
    bf = folds[
        (folds["feature_set"] == best["feature_set"])
        & (folds["model"] == best["model"])
    ]
    print(
        bf[
            [
                "heldout_seed_set",
                "test_critical_n",
                "critical_balanced_accuracy",
                "learned_policy_success_rate",
                "always_keep_success_rate",
                "always_replan_success_rate",
                "oracle_success_rate",
                "learned_replan_rate",
            ]
        ].to_string(index=False)
    )

    print("\nPAIRED EXACT TESTS")
    print("-" * 118)
    bst = stats[
        (stats["feature_set"] == best["feature_set"])
        & (stats["model"] == best["model"])
    ]
    print(bst.to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 118)
    print(output_oof)
    print(output_folds)
    print(output_models)
    print(output_stats)
    print(output_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
