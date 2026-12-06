#!/usr/bin/env python
"""
Stage 3 Experiment 08 — Leakage, Memorization, and Structural-Generalization Audit
=================================================================================

Why this experiment is necessary
--------------------------------
Experiment 07 achieved 99.0% recovery under leave-one-seed-set-out CV. That is
very promising, but the same failure triples can recur across independent seed
sets. Therefore seed-set CV tests stochastic robustness, not whether the gate
generalizes to unseen recovery structures.

This audit asks four stricter questions:

1) Does the compact gate still work when an EXACT ordered failure triple is
   never seen during training?  (leave-one-failure-triple-out CV)

2) How much performance comes from:
      a) verified post-action state only,
      b) original plan only,
      c) state + plan?

3) Can a very simple plan-signature rule already explain the labels?
   If yes, the 99% result may be structurally easy rather than a strong learned
   selective-replanning effect.

4) Are there exact/near-duplicate feature signatures spanning train/test groups?

No privileged failure identity is used as a predictor. Failure1/2/3 are used
only for grouping and audit.

Input
-----
data/experiment06_merged_decision_outcomes.csv

Outputs
-------
results/experiment08_structural_cv_summary.csv
results/experiment08_structural_cv_oof.csv
results/experiment08_plan_signature_audit.csv
results/experiment08_feature_signature_audit.csv
results/experiment08_logistic_coefficients.csv
results/experiment08_summary.json

Run
---
python experiments\\08_structural_generalization_audit.py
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


def feature_sets(df):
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

    if len(state) != 18:
        raise RuntimeError(
            f"Expected 18 verified-state features, found {len(state)}."
        )
    if len(plan) < 4:
        raise RuntimeError(
            f"Expected plan features, found only {plan}."
        )

    return {
        "verified_state": state,
        "plan_only": plan,
        "state_plus_plan": state + plan,
    }


def make_model(X, random_state):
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


def make_failure_group(df):
    needed = ["failure1", "failure2", "failure3"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing provenance grouping columns: {missing}")
    return (
        df["failure1"].astype(str)
        + " -> "
        + df["failure2"].astype(str)
        + " -> "
        + df["failure3"].astype(str)
    )


def plan_signature(df):
    cols = [
        c for c in [
            "dp_local_best3_sequence_0",
            "dp_local_best3_sequence_1",
            "dp_local_best3_sequence_2",
            "dp_local_a1",
        ]
        if c in df.columns
    ]
    if not cols:
        return pd.Series(["<none>"] * len(df), index=df.index)
    return df[cols].astype(str).agg(" | ".join, axis=1)


def signature_rule_cv(df, group_col, signature_col):
    """
    Train a lookup table from plan signature -> majority critical preference.
    For unseen signatures, fall back to training critical majority.
    Evaluate on all rows as a policy.
    """
    rows = []
    for g in df[group_col].drop_duplicates():
        tr = df[df[group_col] != g]
        te = df[df[group_col] == g]

        trc = tr[tr["stage3_decision_critical"].astype(int) == 1].copy()
        if trc.empty:
            continue

        majority = trc["stage3_selective_label"].value_counts().idxmax()
        lookup = (
            trc.groupby(signature_col)["stage3_selective_label"]
            .agg(lambda x: x.value_counts().idxmax())
            .to_dict()
        )

        pred_label = te[signature_col].map(lookup).fillna(majority)
        pred_replan = pred_label.eq(REPLAN_LABEL).astype(int)

        ks = to_binary(te["15J_success"])
        rs = to_binary(te["15K_v2_success"])
        suc = policy_success(pred_replan, ks, rs)

        tec = te["stage3_decision_critical"].astype(int).eq(1)
        if tec.sum():
            yt = te.loc[tec, "stage3_selective_label"]
            yp = pred_label.loc[tec]
            acc = float((yt.to_numpy() == yp.to_numpy()).mean())
        else:
            acc = math.nan

        rows.append({
            "heldout_group": g,
            "n_test": len(te),
            "n_critical": int(tec.sum()),
            "critical_accuracy": acc,
            "policy_success_rate": float(suc.mean()),
            "unseen_signature_rate": float((~te[signature_col].isin(lookup)).mean()),
        })

    return pd.DataFrame(rows)


def exact_signature_audit(df, features):
    """
    Hash exact compact feature signatures after string normalization.
    Reports whether identical signatures map to mixed preference labels among
    critical cases and whether they span seed sets / failure triples.
    """
    x = df[features].copy()
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]):
            x[c] = pd.to_numeric(x[c], errors="coerce").round(8).astype(str)
        else:
            x[c] = x[c].astype(str)

    sig = pd.util.hash_pandas_object(x, index=False).astype(str)
    tmp = pd.DataFrame({
        "signature": sig,
        "seed_set": df["seed_set"].astype(str),
        "failure_group": df["failure_group"].astype(str),
        "critical": df["stage3_decision_critical"].astype(int),
        "label": df["stage3_selective_label"].astype(str),
    })

    out = (
        tmp.groupby("signature")
        .agg(
            rows=("signature", "size"),
            seed_sets=("seed_set", "nunique"),
            failure_groups=("failure_group", "nunique"),
            critical_rows=("critical", "sum"),
            label_nunique=("label", "nunique"),
        )
        .reset_index()
        .sort_values(["rows", "seed_sets"], ascending=[False, False])
    )
    return out


def extract_logistic_coefficients(model, feature_set_name, heldout_group):
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    try:
        names = prep.get_feature_names_out()
    except Exception:
        names = [f"x{i}" for i in range(len(clf.coef_[0]))]

    coefs = clf.coef_[0]
    return pd.DataFrame({
        "feature_set": feature_set_name,
        "heldout_group": heldout_group,
        "transformed_feature": names,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    })


def main():
    args = parse_args()
    path = args.input.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 122)
    print("STAGE 3 — EXPERIMENT 08: LEAKAGE, MEMORIZATION, AND STRUCTURAL-GENERALIZATION AUDIT")
    print("=" * 122)
    print(f"Input: {path}")

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["failure_group"] = make_failure_group(df)
    df["plan_signature"] = plan_signature(df)

    keep_success = to_binary(df["15J_success"])
    replan_success = to_binary(df["15K_v2_success"])
    critical = df["stage3_decision_critical"].astype(int).eq(1)

    fs = feature_sets(df)

    print("\nDATA STRUCTURE")
    print("-" * 122)
    print(f"Rows:                         {len(df)}")
    print(f"Decision-critical rows:       {int(critical.sum())}")
    print(f"Unique failure triples:       {df['failure_group'].nunique()}")
    print(f"Unique plan signatures:       {df['plan_signature'].nunique()}")
    print(f"Seed sets:                    {df['seed_set'].nunique()}")

    # ------------------------------------------------------------------
    # Leave-one-exact-failure-triple-out CV.
    # ------------------------------------------------------------------
    oof_rows = []
    summary_rows = []
    coef_frames = []

    groups = df["failure_group"].drop_duplicates().tolist()

    for fs_name, features in fs.items():
        pred_all = pd.Series(index=df.index, dtype=float)
        covered = pd.Series(False, index=df.index)

        fold_critical_acc = []

        for fold_i, g in enumerate(groups):
            test_mask = df["failure_group"].eq(g)
            train_mask = ~test_mask
            train_critical = train_mask & critical

            train = df.loc[train_critical]
            test = df.loc[test_mask]

            if train.empty:
                continue

            y_train = train["stage3_selective_label"].map({
                KEEP_LABEL: 0,
                REPLAN_LABEL: 1,
            })

            if y_train.nunique() < 2:
                pred = np.repeat(int(y_train.iloc[0]), len(test))
                fitted_model = None
            else:
                model = make_model(
                    train[features],
                    args.random_state + fold_i,
                )
                model.fit(train[features], y_train)
                pred = model.predict(test[features]).astype(int)
                fitted_model = model

            pred_all.loc[test.index] = pred
            covered.loc[test.index] = True

            tec = critical.loc[test.index]
            if tec.sum():
                yt = (
                    test.loc[tec, "stage3_selective_label"]
                    .map({KEEP_LABEL: 0, REPLAN_LABEL: 1})
                )
                yp = pd.Series(pred, index=test.index).loc[tec]
                fold_critical_acc.append(float(accuracy_score(yt, yp)))

            if fitted_model is not None:
                coef_frames.append(
                    extract_logistic_coefficients(
                        fitted_model,
                        fs_name,
                        g,
                    )
                )

        if not covered.all():
            raise RuntimeError(
                f"Structural CV did not cover all rows for {fs_name}."
            )

        pred_all = pred_all.astype(int)
        learned = policy_success(
            pred_all,
            keep_success,
            replan_success,
        )

        yt = (
            df.loc[critical, "stage3_selective_label"]
            .map({KEEP_LABEL: 0, REPLAN_LABEL: 1})
        )
        yp = pred_all.loc[critical]

        crit_acc = float(accuracy_score(yt, yp))
        crit_bal = float(balanced_accuracy_score(yt, yp))
        success_rate = float(np.mean(learned))

        summary_rows.append({
            "feature_set": fs_name,
            "cv_scheme": "leave_one_exact_failure_triple_out",
            "n_groups": len(groups),
            "critical_accuracy": crit_acc,
            "critical_balanced_accuracy": crit_bal,
            "policy_success_rate": success_rate,
            "gain_vs_keep_pp": 100 * (success_rate - float(keep_success.mean())),
            "gain_vs_replan_pp": 100 * (success_rate - float(replan_success.mean())),
            "gap_to_oracle_pp": 100 * (
                float(np.maximum(keep_success, replan_success).mean())
                - success_rate
            ),
            "mean_fold_critical_accuracy": (
                float(np.mean(fold_critical_acc))
                if fold_critical_acc else math.nan
            ),
        })

        for idx in df.index:
            oof_rows.append({
                "feature_set": fs_name,
                "row_index": int(idx),
                "seed_set": df.loc[idx, "seed_set"],
                "failure_group": df.loc[idx, "failure_group"],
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

    structural_summary = pd.DataFrame(summary_rows).sort_values(
        "policy_success_rate",
        ascending=False,
    )
    oof = pd.DataFrame(oof_rows)

    # ------------------------------------------------------------------
    # Plan-signature majority-rule audit under same structural grouping.
    # ------------------------------------------------------------------
    plan_rule = signature_rule_cv(
        df,
        "failure_group",
        "plan_signature",
    )

    # ------------------------------------------------------------------
    # Label purity of plan signatures on critical cases.
    # ------------------------------------------------------------------
    crit = df.loc[critical].copy()
    plan_sig_audit = (
        crit.groupby("plan_signature")
        .agg(
            critical_rows=("plan_signature", "size"),
            failure_groups=("failure_group", "nunique"),
            seed_sets=("seed_set", "nunique"),
            labels=("stage3_selective_label", "nunique"),
            keep_better=(
                "stage3_selective_label",
                lambda x: int((x == KEEP_LABEL).sum()),
            ),
            replan_better=(
                "stage3_selective_label",
                lambda x: int((x == REPLAN_LABEL).sum()),
            ),
        )
        .reset_index()
        .sort_values("critical_rows", ascending=False)
    )
    plan_sig_audit["label_pure"] = plan_sig_audit["labels"].eq(1)

    # ------------------------------------------------------------------
    # Exact compact-signature duplicate audit.
    # ------------------------------------------------------------------
    sig_audits = []
    for fs_name, features in fs.items():
        a = exact_signature_audit(df, features)
        a.insert(0, "feature_set", fs_name)
        sig_audits.append(a)
    sig_audit = pd.concat(sig_audits, ignore_index=True)

    # Coefficient stability summary.
    if coef_frames:
        coefs = pd.concat(coef_frames, ignore_index=True)
        coef_summary = (
            coefs.groupby(["feature_set", "transformed_feature"])
            .agg(
                mean_coefficient=("coefficient", "mean"),
                sd_coefficient=("coefficient", "std"),
                mean_abs_coefficient=("abs_coefficient", "mean"),
                folds=("heldout_group", "nunique"),
            )
            .reset_index()
            .sort_values(
                ["feature_set", "mean_abs_coefficient"],
                ascending=[True, False],
            )
        )
    else:
        coef_summary = pd.DataFrame()

    out_summary = RESULTS_DIR / "experiment08_structural_cv_summary.csv"
    out_oof = RESULTS_DIR / "experiment08_structural_cv_oof.csv"
    out_plan = RESULTS_DIR / "experiment08_plan_signature_audit.csv"
    out_sig = RESULTS_DIR / "experiment08_feature_signature_audit.csv"
    out_coef = RESULTS_DIR / "experiment08_logistic_coefficients.csv"
    out_json = RESULTS_DIR / "experiment08_summary.json"

    structural_summary.to_csv(out_summary, index=False)
    oof.to_csv(out_oof, index=False)
    plan_sig_audit.to_csv(out_plan, index=False)
    sig_audit.to_csv(out_sig, index=False)
    coef_summary.to_csv(out_coef, index=False)

    plan_rule_policy_mean = float(plan_rule["policy_success_rate"].mean())
    plan_rule_crit_mean = float(plan_rule["critical_accuracy"].mean())
    plan_rule_unseen_mean = float(plan_rule["unseen_signature_rate"].mean())

    best = structural_summary.iloc[0].to_dict()

    payload = {
        "experiment": "Stage 3 Experiment 08 — structural generalization audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": len(df),
        "n_decision_critical": int(critical.sum()),
        "n_unique_failure_triples": int(df["failure_group"].nunique()),
        "n_unique_plan_signatures": int(df["plan_signature"].nunique()),
        "best_structural_cv": best,
        "plan_signature_rule": {
            "mean_fold_policy_success_rate": plan_rule_policy_mean,
            "mean_fold_critical_accuracy": plan_rule_crit_mean,
            "mean_unseen_signature_rate": plan_rule_unseen_mean,
        },
        "interpretation_rule": (
            "If state_plus_plan remains strong under leave-one-exact-failure-"
            "triple-out CV, the gate is learning a transferable decision rule. "
            "If performance collapses or a simple plan-signature lookup performs "
            "similarly, the Experiment 07 result is better interpreted as "
            "within-task structural interpolation rather than broad selective-"
            "replanning generalization."
        ),
        "outputs": {
            "structural_cv_summary": str(out_summary),
            "oof": str(out_oof),
            "plan_signature_audit": str(out_plan),
            "feature_signature_audit": str(out_sig),
            "logistic_coefficients": str(out_coef),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nSTRUCTURAL GENERALIZATION RESULTS")
    print("-" * 122)
    print(structural_summary.to_string(index=False))

    print("\nPLAN-SIGNATURE RULE AUDIT")
    print("-" * 122)
    print(f"Mean fold critical accuracy:      {plan_rule_crit_mean:.3%}")
    print(f"Mean fold policy success:         {plan_rule_policy_mean:.3%}")
    print(f"Mean unseen-signature rate:       {plan_rule_unseen_mean:.3%}")
    print(
        f"Critical plan signatures pure:    "
        f"{int(plan_sig_audit['label_pure'].sum())}/"
        f"{len(plan_sig_audit)}"
    )

    print("\nTOP COEFFICIENTS FOR STATE+PLAN")
    print("-" * 122)
    if not coef_summary.empty:
        top = coef_summary[
            coef_summary["feature_set"] == "state_plus_plan"
        ].head(20)
        print(top.to_string(index=False))
    else:
        print("No coefficient summary available.")

    print("\nOUTPUTS")
    print("-" * 122)
    print(out_summary)
    print(out_oof)
    print(out_plan)
    print(out_sig)
    print(out_coef)
    print(out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
