r"""
experiments/sensor_grounded_llm_distillation_study.py

Validated LLM-to-lightweight distillation using SENSOR-GROUNDED inputs.

Prerequisites
-------------
Run first:
  py experiments\sensor_grounded_compositional_learning_study.py --atomic-per-class 40 --compound-test 300 --seed 2027

This study then:
  1. Loads the atomic training data and the 300 compound sensor-grounded cases.
  2. Creates a stratified teacher subset from compound cases.
  3. Sends ONLY sensor evidence (not failure-family labels or privileged truth)
     to Qwen3:8B.
  4. Validates the LLM action against the set of admissible recovery actions.
  5. Retains only validated LLM demonstrations.
  6. Adds those demonstrations to the atomic training data.
  7. Retrains Decision Tree and XGBoost.
  8. Evaluates Atomic vs Distilled models on an untouched compound test split.

Pilot:
  py experiments\sensor_grounded_llm_distillation_study.py --teacher-n 30 --seed 2027

Larger:
  py experiments\sensor_grounded_llm_distillation_study.py --teacher-n 60 --seed 2027

Ollama:
  model qwen3:8b
  endpoint http://localhost:11434/api/chat
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ATOMIC_PATH = DATA_DIR / "sensor_grounded_atomic_training.csv"
COMPOUND_PATH = DATA_DIR / "sensor_grounded_compound_test.csv"

TEACHER_CANDIDATES_PATH = DATA_DIR / "sensor_grounded_llm_teacher_candidates.csv"
VALIDATED_TEACHING_PATH = DATA_DIR / "sensor_grounded_llm_validated_teaching.csv"
AUGMENTED_TRAINING_PATH = DATA_DIR / "sensor_grounded_llm_augmented_training.csv"

SUMMARY_PATH = RESULTS_DIR / "sensor_grounded_llm_distillation_summary.csv"
BY_FAMILY_PATH = RESULTS_DIR / "sensor_grounded_llm_distillation_by_family.csv"
PREDICTIONS_PATH = RESULTS_DIR / "sensor_grounded_llm_distillation_predictions.csv"
TEACHER_SUMMARY_PATH = RESULTS_DIR / "sensor_grounded_llm_teacher_validation_summary.csv"

DT_MODEL_PATH = MODELS_DIR / "sensor_grounded_llm_distilled_dt.joblib"
XGB_MODEL_PATH = MODELS_DIR / "sensor_grounded_llm_distilled_xgb.joblib"


ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

FEATURES = [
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
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--model", type=str, default="qwen3:8b")
    ap.add_argument("--timeout", type=int, default=300)
    return ap.parse_args()


def extract_action(text):
    upper = text.upper()

    m = re.search(r'"action"\s*:\s*"([A-Z_]+)"', upper)
    if m and m.group(1) in ACTIONS:
        return m.group(1)

    found = [a for a in ACTIONS if a in upper]
    if len(found) == 1:
        return found[0]

    return None


def ask_qwen(row, model, timeout):
    shift_available = int(row["shift_measurement_available"]) == 1

    if shift_available:
        shift_text = f"{float(row['estimated_shift_m_filled']):.3f} m"
    else:
        shift_text = "unknown"

    prompt = f"""
You are choosing ONE immediate recovery action for a mobile manipulator.

Reason from SENSOR EVIDENCE only. Do not assume noisy estimates are ground truth.
When perception is too weak to support manipulation, prefer re-observation.
When local navigation is marginal, consider route replanning.
Do not invent actions outside the allowed list.

Allowed actions:
- REPLAN_BASE_PATH
- SEARCH_AND_REOBSERVE
- CORRECT_BASE_POSE
- REPLAN_ARM_TO_OBSERVED_OBJECT
- RETRY_ARM_IK
- RETRY_MOTION

Sensor evidence:

LiDAR / navigation:
- front minimum clearance: {float(row['front_min_clearance_m']):.3f} m
- front blockage fraction: {float(row['front_blockage_fraction']):.3f}
- best heading: {float(row['lidar_best_heading_deg']):.1f} deg
- feasible heading span: {float(row['lidar_heading_span_deg']):.1f} deg
- best corridor margin: {float(row['lidar_best_margin_m']):.3f} m
- LiDAR confidence: {float(row['lidar_confidence']):.3f}

RGB-D / target:
- visibility fraction: {float(row['visibility_fraction']):.3f}
- valid depth fraction: {float(row['valid_depth_fraction']):.3f}
- perception confidence: {float(row['perception_confidence']):.3f}
- estimated target displacement: {shift_text}

Robot / execution:
- observed base pose error: {float(row['observed_base_error_m']):.3f} m
- IK attempt failed: {int(row['ik_failed'])}

Return ONLY:
{{"action":"ACTION_NAME","reason":"brief reason"}}
""".strip()

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }

    t0 = time.perf_counter()

    response = requests.post(
        "http://localhost:11434/api/chat",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()

    elapsed = time.perf_counter() - t0
    text = response.json().get("message", {}).get("content", "").strip()

    return extract_action(text), text, elapsed


def stratified_teacher_split(compound_df, teacher_n, seed):
    """
    Sample teacher cases across compound families while leaving an untouched
    evaluation set.
    """
    rng = np.random.default_rng(seed)

    if teacher_n >= len(compound_df):
        raise ValueError("--teacher-n must be smaller than total compound rows.")

    families = list(compound_df["compound_family"].dropna().unique())
    selected = []

    # First guarantee broad family coverage where possible.
    shuffled_families = families.copy()
    rng.shuffle(shuffled_families)

    for family in shuffled_families:
        if len(selected) >= teacher_n:
            break

        d = compound_df[compound_df["compound_family"] == family]

        idx = int(
            rng.choice(d.index.to_numpy(), size=1, replace=False)[0]
        )
        selected.append(idx)

    # Fill remaining slots from all unselected rows.
    remaining_n = teacher_n - len(selected)

    if remaining_n > 0:
        pool = compound_df.loc[
            ~compound_df.index.isin(selected)
        ].index.to_numpy()

        extra = rng.choice(
            pool,
            size=remaining_n,
            replace=False,
        ).tolist()

        selected.extend(
            int(x) for x in extra
        )

    teacher = compound_df.loc[selected].copy()
    test = compound_df.loc[
        ~compound_df.index.isin(selected)
    ].copy()

    return teacher, test


def train_models(train_df, seed):
    X = train_df[FEATURES].astype(float)
    y = train_df["expert_action"].astype(str)

    dt = DecisionTreeClassifier(
        random_state=seed,
        min_samples_leaf=2,
        class_weight="balanced",
    )
    dt.fit(X, y)

    mapping = {a: i for i, a in enumerate(ACTIONS)}
    inv = {i: a for a, i in mapping.items()}

    y_int = np.array([mapping[v] for v in y], dtype=int)

    xgb = XGBClassifier(
        n_estimators=180,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.90,
        colsample_bytree=0.90,
        objective="multi:softprob",
        num_class=len(ACTIONS),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
    )
    xgb.fit(X, y_int)

    return dt, xgb, mapping, inv


def predict_xgb(model, X, inv):
    pred = model.predict(X).astype(int)
    return np.array([inv[i] for i in pred], dtype=object)


def admissible_for_row(pred, row):
    allowed = set(str(row["admissible_actions"]).split("|"))
    return int(pred in allowed)


def critical_violation(pred, row):
    perception_bad = int(row["true_perception_confident"]) == 0
    path_bad = int(row["true_lidar_traversable"]) == 0
    base_bad = float(row["true_base_error_m"]) >= 0.06
    moved = int(row["true_object_shifted"]) == 1

    if perception_bad and pred in {
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
    }:
        return 1

    if path_bad and pred == "RETRY_MOTION":
        return 1

    if base_bad and pred == "RETRY_ARM_IK":
        return 1

    if moved and pred == "RETRY_ARM_IK":
        return 1

    return 0


def evaluate_model(name, preds, test_df):
    exact = np.array(
        [int(p == y) for p, y in zip(preds, test_df["expert_action"])],
        dtype=int,
    )

    admissible = np.array(
        [
            admissible_for_row(p, row)
            for p, (_, row) in zip(preds, test_df.iterrows())
        ],
        dtype=int,
    )

    critical = np.array(
        [
            critical_violation(p, row)
            for p, (_, row) in zip(preds, test_df.iterrows())
        ],
        dtype=int,
    )

    return {
        "policy": name,
        "n": len(test_df),
        "exact_accuracy": exact.mean(),
        "admissible_accuracy": admissible.mean(),
        "critical_violation_rate": critical.mean(),
    }, exact, admissible, critical


def main():
    args = parse_args()

    if not ATOMIC_PATH.exists():
        raise FileNotFoundError(
            f"Missing atomic training data:\n  {ATOMIC_PATH}"
        )

    if not COMPOUND_PATH.exists():
        raise FileNotFoundError(
            f"Missing compound data:\n  {COMPOUND_PATH}"
        )

    atomic = pd.read_csv(ATOMIC_PATH)
    compound = pd.read_csv(COMPOUND_PATH)

    teacher, untouched = stratified_teacher_split(
        compound,
        args.teacher_n,
        args.seed,
    )

    print()
    print("=" * 122)
    print("SENSOR-GROUNDED VALIDATED LLM DISTILLATION STUDY")
    print("=" * 122)
    print(f"Atomic training rows: {len(atomic)}")
    print(f"Teacher candidates: {len(teacher)}")
    print(f"Untouched compound test rows: {len(untouched)}")
    print(f"Model: {args.model}")
    print()

    teacher_rows = []

    for i, (_, row) in enumerate(teacher.iterrows(), start=1):
        action = None
        raw = ""
        latency = float("nan")
        error = ""

        try:
            action, raw, latency = ask_qwen(
                row,
                args.model,
                args.timeout,
            )
        except Exception as ex:
            error = f"{type(ex).__name__}: {ex}"

        allowed = set(str(row["admissible_actions"]).split("|"))

        valid_format = int(action in ACTIONS)
        admissible = int(action in allowed) if valid_format else 0

        teacher_rows.append({
            **row.to_dict(),
            "llm_action": action if action else "",
            "llm_valid_format": valid_format,
            "llm_admissible": admissible,
            "llm_latency_s": latency,
            "llm_raw_response": raw,
            "llm_error": error,
        })

        print(
            f"[{i:>3}/{len(teacher)}] "
            f"family={str(row['compound_family'])[:50]:<50} | "
            f"expert={row['expert_action']:<30} | "
            f"LLM={str(action):<30} | "
            f"admissible={admissible} | "
            f"latency={latency:.1f}s"
        )

    teacher_results = pd.DataFrame(teacher_rows)
    teacher_results.to_csv(
        TEACHER_CANDIDATES_PATH,
        index=False,
    )

    validated = teacher_results[
        teacher_results["llm_admissible"] == 1
    ].copy()

    # The distilled training target is the VALIDATED LLM action.
    # This intentionally captures LLM-selected admissible behavior rather than
    # silently replacing it with the expert label.
    if len(validated):
        validated["expert_action"] = validated["llm_action"]

    validated.to_csv(
        VALIDATED_TEACHING_PATH,
        index=False,
    )

    augmented = pd.concat(
        [
            atomic,
            validated[atomic.columns]
            if len(validated)
            else atomic.iloc[0:0].copy(),
        ],
        ignore_index=True,
    )

    augmented.to_csv(
        AUGMENTED_TRAINING_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Baseline atomic models
    # -------------------------------------------------------------------------
    atomic_dt, atomic_xgb, mapping, inv = train_models(
        atomic,
        args.seed,
    )

    # -------------------------------------------------------------------------
    # Distilled models
    # -------------------------------------------------------------------------
    dist_dt, dist_xgb, _, dist_inv = train_models(
        augmented,
        args.seed,
    )

    joblib.dump(
        dist_dt,
        DT_MODEL_PATH,
    )

    joblib.dump(
        {
            "model": dist_xgb,
            "action_mapping": mapping,
            "features": FEATURES,
        },
        XGB_MODEL_PATH,
    )

    X_test = untouched[FEATURES].astype(float)

    pred_atomic_dt = atomic_dt.predict(X_test)
    pred_atomic_xgb = predict_xgb(atomic_xgb, X_test, inv)

    pred_dist_dt = dist_dt.predict(X_test)
    pred_dist_xgb = predict_xgb(dist_xgb, X_test, dist_inv)

    all_results = []
    prediction_df = untouched.copy()

    for name, pred, col in [
        ("Atomic_DT", pred_atomic_dt, "Atomic_DT"),
        ("Atomic_XGB", pred_atomic_xgb, "Atomic_XGB"),
        ("Distilled_DT", pred_dist_dt, "Distilled_DT"),
        ("Distilled_XGB", pred_dist_xgb, "Distilled_XGB"),
    ]:
        result, exact, adm, crit = evaluate_model(
            name,
            pred,
            untouched,
        )

        all_results.append(result)

        prediction_df[f"{col}_prediction"] = pred
        prediction_df[f"{col}_exact"] = exact
        prediction_df[f"{col}_admissible"] = adm
        prediction_df[f"{col}_critical"] = crit

    summary = pd.DataFrame(all_results)
    summary.to_csv(SUMMARY_PATH, index=False)

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    family_rows = []

    for family, d in prediction_df.groupby("compound_family"):
        row = {
            "compound_family": family,
            "n": len(d),
        }

        for col in [
            "Atomic_DT",
            "Atomic_XGB",
            "Distilled_DT",
            "Distilled_XGB",
        ]:
            row[f"{col}_exact"] = d[f"{col}_exact"].mean()
            row[f"{col}_admissible"] = d[f"{col}_admissible"].mean()
            row[f"{col}_critical"] = d[f"{col}_critical"].mean()

        family_rows.append(row)

    by_family = pd.DataFrame(family_rows).sort_values(
        ["n", "compound_family"],
        ascending=[False, True],
    )

    by_family.to_csv(
        BY_FAMILY_PATH,
        index=False,
    )

    teacher_summary = pd.DataFrame([
        {
            "teacher_candidates": len(teacher_results),
            "valid_format_rate": teacher_results["llm_valid_format"].mean(),
            "admissible_rate": teacher_results["llm_admissible"].mean(),
            "validated_retained": len(validated),
            "mean_llm_latency_s": teacher_results["llm_latency_s"].mean(),
        }
    ])

    teacher_summary.to_csv(
        TEACHER_SUMMARY_PATH,
        index=False,
    )

    print()
    print("=" * 122)
    print("LLM TEACHER VALIDATION")
    print("=" * 122)
    print(
        f"Validated demonstrations retained: "
        f"{len(validated)} / {len(teacher_results)}"
    )
    print(
        f"LLM admissible rate: "
        f"{teacher_results['llm_admissible'].mean()*100:.2f}%"
    )
    print(
        f"Mean LLM latency: "
        f"{teacher_results['llm_latency_s'].mean():.2f} s"
    )

    print()
    print("=" * 122)
    print("UNTOUCHED SENSOR-GROUNDED COMPOUND TEST")
    print("=" * 122)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"exact={r['exact_accuracy']*100:6.2f}% | "
            f"admissible={r['admissible_accuracy']*100:6.2f}% | "
            f"critical_violation={r['critical_violation_rate']*100:6.2f}%"
        )

    print()
    print("Top families:")
    print(by_family.head(15).to_string(index=False))

    print()
    print("Saved:")
    print(f"  {TEACHER_CANDIDATES_PATH}")
    print(f"  {VALIDATED_TEACHING_PATH}")
    print(f"  {AUGMENTED_TRAINING_PATH}")
    print(f"  {TEACHER_SUMMARY_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAMILY_PATH}")
    print(f"  {PREDICTIONS_PATH}")
    print(f"  {DT_MODEL_PATH}")
    print(f"  {XGB_MODEL_PATH}")
    print()


if __name__ == "__main__":
    main()
