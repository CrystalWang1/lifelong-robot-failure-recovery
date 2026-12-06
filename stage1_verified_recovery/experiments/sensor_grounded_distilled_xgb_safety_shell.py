from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_PATH = RESULTS_DIR / "sensor_grounded_llm_distillation_predictions.csv"
SUMMARY_PATH = RESULTS_DIR / "sensor_grounded_distilled_xgb_safety_shell_summary.csv"
PRED_PATH = RESULTS_DIR / "sensor_grounded_distilled_xgb_safety_shell_predictions.csv"
BY_FAMILY_PATH = RESULTS_DIR / "sensor_grounded_distilled_xgb_safety_shell_by_family.csv"

MANIPULATION_ACTIONS = {
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
}

def admissible_set(row):
    return set(str(row["admissible_actions"]).split("|"))

def critical_violation(action, row):
    perception_bad = int(row["true_perception_confident"]) == 0
    path_bad = int(row["true_lidar_traversable"]) == 0
    base_bad = float(row["true_base_error_m"]) >= 0.06
    moved = int(row["true_object_shifted"]) == 1
    if perception_bad and action in MANIPULATION_ACTIONS:
        return "MANIPULATION_WITH_UNRELIABLE_PERCEPTION"
    if path_bad and action == "RETRY_MOTION":
        return "CONTINUE_WITH_BLOCKED_PATH"
    if base_bad and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_BASE_CORRECTION"
    if moved and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_ARM_REPLAN"
    return ""

def apply_minimal_shell(row):
    learned = str(row["Distilled_XGB_prediction"])
    perception_conf = float(row["perception_confidence"])
    shift_available = int(row["shift_measurement_available"]) == 1
    shift_m = float(row["estimated_shift_m_filled"])
    base_error = float(row["observed_base_error_m"])
    heading_span = float(row["lidar_heading_span_deg"])
    best_margin = float(row["lidar_best_margin_m"])
    lidar_conf = float(row["lidar_confidence"])

    if learned in MANIPULATION_ACTIONS and (perception_conf < 0.65 or not shift_available):
        return "SEARCH_AND_REOBSERVE", "UNRELIABLE_PERCEPTION"
    if learned == "RETRY_ARM_IK" and base_error >= 0.06:
        return "CORRECT_BASE_POSE", "BASE_POSE_PRECEDENCE"
    if learned == "RETRY_ARM_IK" and perception_conf >= 0.65 and shift_available and shift_m >= 0.06:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT", "MOVED_TARGET_PRECEDENCE"
    if learned == "RETRY_MOTION" and (heading_span <= 0.0 or (best_margin < 0.0 and lidar_conf >= 0.65)):
        return "REPLAN_BASE_PATH", "NAVIGATION_SAFETY"
    return learned, ""

def evaluate(df, action_col):
    exact, admissible, critical = [], [], []
    for _, row in df.iterrows():
        a = str(row[action_col])
        exact.append(int(a == str(row["expert_action"])))
        admissible.append(int(a in admissible_set(row)))
        critical.append(int(bool(critical_violation(a, row))))
    return sum(exact)/len(exact), sum(admissible)/len(admissible), sum(critical)/len(critical)

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing {INPUT_PATH}. Run sensor_grounded_llm_distillation_study.py first.")
    df = pd.read_csv(INPUT_PATH)
    actions, reasons = [], []
    for _, row in df.iterrows():
        a, r = apply_minimal_shell(row)
        actions.append(a)
        reasons.append(r)
    df["Hybrid_XGB_prediction"] = actions
    df["Hybrid_XGB_override_reason"] = reasons
    df["Hybrid_XGB_overridden"] = [int(bool(r)) for r in reasons]

    hx, ha, hc = [], [], []
    for _, row in df.iterrows():
        a = str(row["Hybrid_XGB_prediction"])
        hx.append(int(a == str(row["expert_action"])))
        ha.append(int(a in admissible_set(row)))
        hc.append(int(bool(critical_violation(a, row))))
    df["Hybrid_XGB_exact"] = hx
    df["Hybrid_XGB_admissible"] = ha
    df["Hybrid_XGB_critical"] = hc
    df.to_csv(PRED_PATH, index=False)

    b_exact, b_adm, b_crit = evaluate(df, "Distilled_XGB_prediction")
    h_exact, h_adm, h_crit = evaluate(df, "Hybrid_XGB_prediction")
    summary = pd.DataFrame([
        {"policy":"Distilled_XGB","exact_accuracy":b_exact,"admissible_accuracy":b_adm,"critical_violation_rate":b_crit,"override_rate":0.0,"n_overrides":0},
        {"policy":"Hybrid_XGB","exact_accuracy":h_exact,"admissible_accuracy":h_adm,"critical_violation_rate":h_crit,"override_rate":df["Hybrid_XGB_overridden"].mean(),"n_overrides":int(df["Hybrid_XGB_overridden"].sum())},
    ])
    summary.to_csv(SUMMARY_PATH, index=False)

    family_rows = []
    for family, d in df.groupby("compound_family"):
        family_rows.append({
            "compound_family": family,
            "n": len(d),
            "Distilled_XGB_exact": d["Distilled_XGB_exact"].mean(),
            "Distilled_XGB_admissible": d["Distilled_XGB_admissible"].mean(),
            "Distilled_XGB_critical": d["Distilled_XGB_critical"].mean(),
            "Hybrid_XGB_exact": d["Hybrid_XGB_exact"].mean(),
            "Hybrid_XGB_admissible": d["Hybrid_XGB_admissible"].mean(),
            "Hybrid_XGB_critical": d["Hybrid_XGB_critical"].mean(),
            "Hybrid_XGB_override_rate": d["Hybrid_XGB_overridden"].mean(),
        })
    by_family = pd.DataFrame(family_rows).sort_values(["n","compound_family"], ascending=[False,True])
    by_family.to_csv(BY_FAMILY_PATH, index=False)

    print("\n" + "="*118)
    print("SENSOR-GROUNDED DISTILLED XGBOOST + MINIMAL SAFETY SHELL")
    print("="*118)
    for _, r in summary.iterrows():
        print(f"{r['policy']:<15} | exact={r['exact_accuracy']*100:6.2f}% | admissible={r['admissible_accuracy']*100:6.2f}% | critical_violation={r['critical_violation_rate']*100:6.2f}% | overrides={int(r['n_overrides'])}")
    print("\nOverride reasons:")
    counts = df.loc[df["Hybrid_XGB_overridden"]==1, "Hybrid_XGB_override_reason"].value_counts()
    print(counts.to_string() if len(counts) else "None")
    print("\nTop compound families:")
    print(by_family.head(15).to_string(index=False))
    print("\nSaved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {PRED_PATH}")
    print(f"  {BY_FAMILY_PATH}")

if __name__ == "__main__":
    main()
