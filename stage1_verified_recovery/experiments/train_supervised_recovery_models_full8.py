r"""
experiments/train_supervised_recovery_models_full8.py

Train supervised recovery models on the FULL 8-action dynamically validated
MiR250 + UR5 PyBullet dataset.

Models:
    - Decision Tree
    - XGBoost

Input:
    data/mir250_ur5_dynamic_full8_supervised_validated.csv

Evaluation design:
    - split by EPISODE, not by row
    - report accuracy, macro F1, per-class metrics
    - save confusion matrices, predictions, feature importance, tree rules
    - save trained models for later closed-loop PyBullet deployment

Run:
    py experiments\train_supervised_recovery_models_full8.py --seed 42

Outputs:
    models/decision_tree_recovery_full8.joblib
    models/xgboost_recovery_full8.joblib

    results/full8_supervised_recovery_metrics.csv
    results/full8_supervised_recovery_predictions.csv
    results/full8_decision_tree_confusion_matrix.csv
    results/full8_xgboost_confusion_matrix.csv
    results/full8_decision_tree_feature_importance.csv
    results/full8_xgboost_feature_importance.csv
    results/full8_decision_tree_rules.txt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "\nXGBoost is not installed.\n"
        "Install with:\n"
        "    py -m pip install xgboost\n"
    ) from exc


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "mir250_ur5_dynamic_full8_supervised_validated.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = RESULTS_DIR / "full8_supervised_recovery_metrics.csv"
PREDICTIONS_PATH = RESULTS_DIR / "full8_supervised_recovery_predictions.csv"

DT_CM_PATH = RESULTS_DIR / "full8_decision_tree_confusion_matrix.csv"
XGB_CM_PATH = RESULTS_DIR / "full8_xgboost_confusion_matrix.csv"

DT_IMPORTANCE_PATH = RESULTS_DIR / "full8_decision_tree_feature_importance.csv"
XGB_IMPORTANCE_PATH = RESULTS_DIR / "full8_xgboost_feature_importance.csv"

DT_MODEL_PATH = MODELS_DIR / "decision_tree_recovery_full8.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_recovery_full8.joblib"

DT_RULES_PATH = RESULTS_DIR / "full8_decision_tree_rules.txt"


# =============================================================================
# FEATURES
# =============================================================================

FEATURES = [
    "base_at_pose",
    "base_xy_error_m",
    "base_yaw_error_deg",

    "path_blocked",
    "alternate_path_available",

    "object_detected",
    "perception_confident",
    "object_displaced",
    "object_displacement_m",

    "arm_reachable",
    "ik_feasible",

    "motion_blocked",
    "motion_blocked_transient",
    "motion_blocked_persistent",

    "retry_remaining",
]

TARGET = "recovery_action"
GROUP = "episode_id"


# =============================================================================
# HELPERS
# =============================================================================

def inference_latency_us(model, X, repeats=100):
    if len(X) == 0:
        return np.nan

    X_local = X.reset_index(drop=True)

    _ = model.predict(
        X_local.iloc[: min(10, len(X_local))]
    )

    t0 = time.perf_counter()

    for _ in range(repeats):
        _ = model.predict(X_local)

    elapsed = time.perf_counter() - t0

    return (
        elapsed
        / (repeats * len(X_local))
        * 1_000_000.0
    )


def per_class_metrics(y_true, y_pred, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    rows = []

    for label, p, r, f, s in zip(
        labels,
        precision,
        recall,
        f1,
        support,
    ):
        rows.append({
            "class": label,
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        })

    return rows


def save_confusion_matrix(
    y_true,
    y_pred,
    labels,
    path,
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    df = pd.DataFrame(
        cm,
        index=[f"true_{x}" for x in labels],
        columns=[f"pred_{x}" for x in labels],
    )

    df.to_csv(path)


def feature_importance_df(
    features,
    importances,
):
    return (
        pd.DataFrame({
            "feature": features,
            "importance": importances,
        })
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--dt-max-depth",
        type=int,
        default=8,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nFull-8 training file not found:\n  {DATA_PATH}\n"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET, GROUP]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing)
        )

    labels = sorted(
        df[TARGET].unique()
    )

    if len(labels) != 8:
        raise ValueError(
            f"Expected 8 action classes, found {len(labels)}:\n{labels}"
        )

    print()
    print("=" * 108)
    print("FULL 8-ACTION SUPERVISED RECOVERY MODEL TRAINING")
    print("=" * 108)
    print(f"Rows: {len(df)}")
    print(f"Episodes: {df[GROUP].nunique()}")
    print(f"Classes: {len(labels)}")
    print()

    print("Action distribution:")
    print(
        df[TARGET]
        .value_counts()
        .to_string()
    )
    print()

    # -------------------------------------------------------------------------
    # Grouped split
    # -------------------------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.test_size,
        random_state=args.seed,
    )

    train_idx, test_idx = next(
        splitter.split(
            df[FEATURES],
            df[TARGET],
            groups=df[GROUP],
        )
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_eps = set(
        train_df[GROUP].unique()
    )

    test_eps = set(
        test_df[GROUP].unique()
    )

    overlap = train_eps.intersection(
        test_eps
    )

    if overlap:
        raise RuntimeError(
            f"Episode leakage detected: {len(overlap)}"
        )

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].copy()

    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET].copy()

    print(
        f"Train rows: {len(train_df)} | "
        f"Train episodes: {len(train_eps)}"
    )

    print(
        f"Test rows: {len(test_df)} | "
        f"Test episodes: {len(test_eps)} | "
        f"Episode leakage: 0"
    )

    print()

    # -------------------------------------------------------------------------
    # Decision Tree
    # -------------------------------------------------------------------------

    dt = DecisionTreeClassifier(
        max_depth=args.dt_max_depth,
        class_weight="balanced",
        random_state=args.seed,
    )

    dt.fit(
        X_train,
        y_train,
    )

    dt_pred = dt.predict(
        X_test
    )

    dt_acc = accuracy_score(
        y_test,
        dt_pred,
    )

    dt_macro_f1 = f1_score(
        y_test,
        dt_pred,
        average="macro",
        zero_division=0,
    )

    dt_latency = inference_latency_us(
        dt,
        X_test,
    )

    # -------------------------------------------------------------------------
    # XGBoost
    # -------------------------------------------------------------------------

    label_to_int = {
        label: i
        for i, label in enumerate(labels)
    }

    int_to_label = {
        i: label
        for label, i in label_to_int.items()
    }

    y_train_int = y_train.map(
        label_to_int
    )

    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(labels),
        eval_metric="mlogloss",
        random_state=args.seed,
        n_jobs=-1,
    )

    xgb.fit(
        X_train,
        y_train_int,
    )

    xgb_pred_int = xgb.predict(
        X_test
    )

    xgb_pred = pd.Series(
        [
            int_to_label[int(v)]
            for v in xgb_pred_int
        ],
        index=X_test.index,
    )

    xgb_acc = accuracy_score(
        y_test,
        xgb_pred,
    )

    xgb_macro_f1 = f1_score(
        y_test,
        xgb_pred,
        average="macro",
        zero_division=0,
    )

    xgb_latency = inference_latency_us(
        xgb,
        X_test,
    )

    # -------------------------------------------------------------------------
    # Metrics table
    # -------------------------------------------------------------------------

    metrics_rows = []

    for model_name, pred, acc, macro_f1, latency in [
        (
            "DecisionTree",
            dt_pred,
            dt_acc,
            dt_macro_f1,
            dt_latency,
        ),
        (
            "XGBoost",
            xgb_pred,
            xgb_acc,
            xgb_macro_f1,
            xgb_latency,
        ),
    ]:
        metrics_rows.append({
            "model": model_name,
            "metric_scope": "OVERALL",
            "class": "",
            "accuracy": acc,
            "macro_f1": macro_f1,
            "precision": "",
            "recall": "",
            "f1": "",
            "support": len(y_test),
            "mean_inference_latency_us_per_row": latency,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_episodes": len(train_eps),
            "test_episodes": len(test_eps),
            "episode_leakage": 0,
        })

        for row in per_class_metrics(
            y_test,
            pred,
            labels,
        ):
            metrics_rows.append({
                "model": model_name,
                "metric_scope": "CLASS",
                "class": row["class"],
                "accuracy": "",
                "macro_f1": "",
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "support": row["support"],
                "mean_inference_latency_us_per_row": "",
                "train_rows": "",
                "test_rows": "",
                "train_episodes": "",
                "test_episodes": "",
                "episode_leakage": "",
            })

    pd.DataFrame(
        metrics_rows
    ).to_csv(
        METRICS_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Predictions
    # -------------------------------------------------------------------------

    pred_df = test_df[
        [
            GROUP,
            "scenario_family",
            "step",
            TARGET,
        ] + FEATURES
    ].copy()

    pred_df = pred_df.rename(
        columns={
            TARGET: "true_action"
        }
    )

    pred_df["decision_tree_pred"] = dt_pred
    pred_df["decision_tree_correct"] = (
        pred_df["true_action"]
        == pred_df["decision_tree_pred"]
    ).astype(int)

    pred_df["xgboost_pred"] = list(
        xgb_pred
    )

    pred_df["xgboost_correct"] = (
        pred_df["true_action"]
        == pred_df["xgboost_pred"]
    ).astype(int)

    pred_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Confusion matrices
    # -------------------------------------------------------------------------

    save_confusion_matrix(
        y_test,
        dt_pred,
        labels,
        DT_CM_PATH,
    )

    save_confusion_matrix(
        y_test,
        xgb_pred,
        labels,
        XGB_CM_PATH,
    )

    # -------------------------------------------------------------------------
    # Feature importance
    # -------------------------------------------------------------------------

    dt_imp = feature_importance_df(
        FEATURES,
        dt.feature_importances_,
    )

    xgb_imp = feature_importance_df(
        FEATURES,
        xgb.feature_importances_,
    )

    dt_imp.to_csv(
        DT_IMPORTANCE_PATH,
        index=False,
    )

    xgb_imp.to_csv(
        XGB_IMPORTANCE_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Decision tree rules
    # -------------------------------------------------------------------------

    rules_text = export_text(
        dt,
        feature_names=FEATURES,
    )

    DT_RULES_PATH.write_text(
        rules_text,
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Save model bundles
    # -------------------------------------------------------------------------

    joblib.dump(
        {
            "model": dt,
            "features": FEATURES,
            "labels": labels,
            "seed": args.seed,
            "test_size": args.test_size,
        },
        DT_MODEL_PATH,
    )

    joblib.dump(
        {
            "model": xgb,
            "features": FEATURES,
            "labels": labels,
            "label_to_int": label_to_int,
            "int_to_label": int_to_label,
            "seed": args.seed,
            "test_size": args.test_size,
        },
        XGB_MODEL_PATH,
    )

    # -------------------------------------------------------------------------
    # Console output
    # -------------------------------------------------------------------------

    print("=" * 108)
    print("FULL-8 MODEL RESULTS")
    print("=" * 108)

    print(
        f"Decision Tree | "
        f"accuracy={dt_acc * 100:.2f}% | "
        f"macro_F1={dt_macro_f1:.4f} | "
        f"latency={dt_latency:.3f} us/row"
    )

    print(
        f"XGBoost      | "
        f"accuracy={xgb_acc * 100:.2f}% | "
        f"macro_F1={xgb_macro_f1:.4f} | "
        f"latency={xgb_latency:.3f} us/row"
    )

    print()

    print("Decision Tree feature importance:")
    print(
        dt_imp.head(15).to_string(
            index=False
        )
    )

    print()

    print("XGBoost feature importance:")
    print(
        xgb_imp.head(15).to_string(
            index=False
        )
    )

    print()

    print("Decision Tree classification report:")
    print(
        classification_report(
            y_test,
            dt_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("XGBoost classification report:")
    print(
        classification_report(
            y_test,
            xgb_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("Saved:")
    print(f"  {METRICS_PATH}")
    print(f"  {PREDICTIONS_PATH}")
    print(f"  {DT_CM_PATH}")
    print(f"  {XGB_CM_PATH}")
    print(f"  {DT_IMPORTANCE_PATH}")
    print(f"  {XGB_IMPORTANCE_PATH}")
    print(f"  {DT_RULES_PATH}")
    print(f"  {DT_MODEL_PATH}")
    print(f"  {XGB_MODEL_PATH}")
    print()


if __name__ == "__main__":
    main()
