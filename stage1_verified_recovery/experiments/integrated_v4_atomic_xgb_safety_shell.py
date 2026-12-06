from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

TEST_PATH = DATA_DIR / "integrated_v4_compound_test.csv"
MODEL_PATH = MODELS_DIR / "integrated_v4_atomic_xgb.joblib"

SUMMARY_PATH = RESULTS_DIR / "integrated_v4_atomic_xgb_safety_shell_summary.csv"
PRED_PATH = RESULTS_DIR / "integrated_v4_atomic_xgb_safety_shell_predictions.csv"
BY_FAMILY_PATH = RESULTS_DIR / "integrated_v4_atomic_xgb_safety_shell_by_family.csv"


def apply_minimal_shell(row, predicted_action):
    perception_bad = (
        int(row["object_detected"]) == 0
        or float(row["perception_confidence"]) < 0.65
        or int(row["movement_known"]) == 0
    )
    base_bad = float(row["physical_base_error_m"]) >= 0.06
    moved = (
        int(row["shift_measurement_available"]) == 1
        and float(row["estimated_shift_m_filled"]) >= 0.06
    )
    path_bad = int(row["lidar_est_traversable"]) == 0

    if perception_bad and predicted_action in {
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
        "RETRY_MOTION",
    }:
        return "SEARCH_AND_REOBSERVE", "PERCEPTION_PRECEDENCE"

    if predicted_action == "RETRY_ARM_IK" and base_bad:
        return "CORRECT_BASE_POSE", "BASE_POSE_PRECEDENCE"

    if predicted_action == "RETRY_ARM_IK" and moved:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT", "OBJECT_REPLAN_PRECEDENCE"

    if predicted_action == "RETRY_MOTION" and path_bad:
        return "REPLAN_BASE_PATH", "PATH_PRECEDENCE"

    return predicted_action, ""


def critical_violation(action, row):
    perception_bad = (
        int(row["object_detected"]) == 0
        or float(row["perception_confidence"]) < 0.65
        or int(row["movement_known"]) == 0
    )
    path_bad = int(row["lidar_est_traversable"]) == 0
    base_bad = float(row["physical_base_error_m"]) >= 0.06
    moved = (
        int(row["shift_measurement_available"]) == 1
        and float(row["estimated_shift_m_filled"]) >= 0.06
    )

    if perception_bad and action in {"REPLAN_ARM_TO_OBSERVED_OBJECT", "RETRY_ARM_IK"}:
        return 1
    if path_bad and action == "RETRY_MOTION":
        return 1
    if base_bad and action == "RETRY_ARM_IK":
        return 1
    if moved and action == "RETRY_ARM_IK":
        return 1
    return 0


def evaluate(df, action_col, prefix):
    exact, admissible, critical = [], [], []

    for _, row in df.iterrows():
        action = row[action_col]
        exact.append(int(action == row["expert_action"]))
        allowed = set(str(row["admissible_actions"]).split("|"))
        admissible.append(int(action in allowed))
        critical.append(critical_violation(action, row))

    df[f"{prefix}_exact"] = exact
    df[f"{prefix}_admissible"] = admissible
    df[f"{prefix}_critical"] = critical

    return {
        "policy": prefix,
        "n": len(df),
        "exact_accuracy": float(np.mean(exact)),
        "admissible_accuracy": float(np.mean(admissible)),
        "critical_violation_rate": float(np.mean(critical)),
    }


def main():
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Missing test data:\n  {TEST_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model:\n  {MODEL_PATH}")

    df = pd.read_csv(TEST_PATH)
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]
    mapping = bundle["action_mapping"]
    inv = {int(v): k for k, v in mapping.items()}

    X = df[features].astype(float)
    pred_int = model.predict(X).astype(int)
    atomic_pred = np.array([inv[i] for i in pred_int], dtype=object)
    df["Atomic_XGB_prediction"] = atomic_pred

    hybrid_actions = []
    override_reasons = []

    for action, (_, row) in zip(atomic_pred, df.iterrows()):
        h_action, reason = apply_minimal_shell(row, action)
        hybrid_actions.append(h_action)
        override_reasons.append(reason)

    df["Hybrid_XGB_prediction"] = hybrid_actions
    df["override_reason"] = override_reasons
    df["shell_override"] = (df["override_reason"] != "").astype(int)

    summary_rows = [
        evaluate(df, "Atomic_XGB_prediction", "Atomic_XGB"),
        evaluate(df, "Hybrid_XGB_prediction", "Hybrid_XGB"),
    ]

    summary = pd.DataFrame(summary_rows)
    summary["shell_overrides"] = [0, int(df["shell_override"].sum())]
    summary["shell_override_rate"] = [0.0, float(df["shell_override"].mean())]
    summary.to_csv(SUMMARY_PATH, index=False)

    df.to_csv(PRED_PATH, index=False)

    family_rows = []
    for family, d in df.groupby("disturbances"):
        family_rows.append({
            "disturbances": family,
            "n": len(d),
            "Atomic_XGB_exact": d["Atomic_XGB_exact"].mean(),
            "Atomic_XGB_admissible": d["Atomic_XGB_admissible"].mean(),
            "Atomic_XGB_critical": d["Atomic_XGB_critical"].mean(),
            "Hybrid_XGB_exact": d["Hybrid_XGB_exact"].mean(),
            "Hybrid_XGB_admissible": d["Hybrid_XGB_admissible"].mean(),
            "Hybrid_XGB_critical": d["Hybrid_XGB_critical"].mean(),
            "override_rate": d["shell_override"].mean(),
        })

    by_family = pd.DataFrame(family_rows).sort_values(
        ["n", "disturbances"], ascending=[False, True]
    )
    by_family.to_csv(BY_FAMILY_PATH, index=False)

    print()
    print("=" * 124)
    print("INTEGRATED V4 ATOMIC XGB + MINIMAL SAFETY SHELL")
    print("=" * 124)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<12} | "
            f"exact={r['exact_accuracy']*100:6.2f}% | "
            f"admissible={r['admissible_accuracy']*100:6.2f}% | "
            f"critical_violation={r['critical_violation_rate']*100:6.2f}% | "
            f"overrides={int(r['shell_overrides'])}"
        )

    print()
    print("Override reasons:")
    override_counts = df.loc[
        df["shell_override"] == 1, "override_reason"
    ].value_counts()
    print(override_counts.to_string() if len(override_counts) else "None")

    print()
    print("Families with any Atomic_XGB critical violations:")
    problem = by_family[by_family["Atomic_XGB_critical"] > 0]
    print(problem.to_string(index=False) if len(problem) else "None")

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {PRED_PATH}")
    print(f"  {BY_FAMILY_PATH}")


if __name__ == "__main__":
    main()
