r"""
experiments/integrated_v4_llm_distillation_study.py

Validated LLM-to-lightweight distillation on the CORRECTED integrated V4 sensor stack.

Prerequisite
------------
Run:
    py experiments\integrated_sensor_retraining_study_v4.py --atomic-per-class 60 --compound-test 400 --seed 2027

Design
------
1) Load integrated atomic training data and integrated compound cases.
2) Split compound cases into:
       - teacher pool
       - untouched final test set
3) Select teacher cases broadly across compound families.
4) Give Qwen3:8B ONLY the corrected integrated sensor evidence.
5) Validate the proposed action against the admissible-action set.
6) Keep only validated demonstrations.
7) Add those demonstrations to the atomic training data.
8) Retrain Decision Tree and XGBoost.
9) Compare Atomic vs Distilled models on untouched compound cases.

No privileged failure-family label is shown to Qwen.

Pilot:
    py experiments\integrated_v4_llm_distillation_study.py --teacher-n 40 --seed 2027

Outputs
-------
data/integrated_v4_llm_teacher_candidates.csv
data/integrated_v4_llm_validated_teaching.csv
data/integrated_v4_llm_augmented_training.csv
results/integrated_v4_llm_distillation_summary.csv
results/integrated_v4_llm_distillation_by_family.csv
results/integrated_v4_llm_distillation_predictions.csv
models/integrated_v4_llm_distilled_dt.joblib
models/integrated_v4_llm_distilled_xgb.joblib
"""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ATOMIC_PATH = DATA_DIR / "integrated_v4_atomic_training.csv"
COMPOUND_PATH = DATA_DIR / "integrated_v4_compound_test.csv"

TEACHER_PATH = DATA_DIR / "integrated_v4_llm_teacher_candidates.csv"
VALIDATED_PATH = DATA_DIR / "integrated_v4_llm_validated_teaching.csv"
AUGMENTED_PATH = DATA_DIR / "integrated_v4_llm_augmented_training.csv"

SUMMARY_PATH = RESULTS_DIR / "integrated_v4_llm_distillation_summary.csv"
BY_FAMILY_PATH = RESULTS_DIR / "integrated_v4_llm_distillation_by_family.csv"
PRED_PATH = RESULTS_DIR / "integrated_v4_llm_distillation_predictions.csv"
TEACHER_SUMMARY_PATH = RESULTS_DIR / "integrated_v4_llm_teacher_summary.csv"

DT_PATH = MODELS_DIR / "integrated_v4_llm_distilled_dt.joblib"
XGB_PATH = MODELS_DIR / "integrated_v4_llm_distilled_xgb.joblib"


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
    ap.add_argument("--teacher-n", type=int, default=40)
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
    shift_text = (
        f"{float(row['estimated_shift_m_filled']):.3f} m"
        if int(row["shift_measurement_available"]) == 1
        else "unknown"
    )

    prompt = f"""
You are choosing ONE immediate recovery action for a mobile manipulator.

Reason only from the sensor evidence below.
Do not assume any noisy measurement is perfect.
Do not invent actions outside the allowed list.

Allowed actions:
- REPLAN_BASE_PATH
- SEARCH_AND_REOBSERVE
- CORRECT_BASE_POSE
- REPLAN_ARM_TO_OBSERVED_OBJECT
- RETRY_ARM_IK
- RETRY_MOTION

Important recovery principles:
- If perception is too weak to support manipulation, re-observe first.
- If the path is not safely usable, replan navigation.
- If base pose error is substantial, correct the base before retrying arm IK.
- If the target has reliably moved, replan the arm to the observed target before retrying IK.
- Retry IK only when perception, target location, and base pose are already acceptable.

Sensor evidence:

LiDAR/navigation:
- front minimum clearance: {float(row['front_min_clearance_m']):.3f} m
- front blockage fraction: {float(row['front_blockage_fraction']):.3f}
- best heading: {float(row['lidar_best_heading_deg']):.1f} deg
- feasible heading span: {float(row['lidar_heading_span_deg']):.1f} deg
- best corridor margin: {float(row['lidar_best_margin_m']):.3f} m
- LiDAR confidence: {float(row['lidar_confidence']):.3f}

RGB-D:
- target visibility: {float(row['visibility_fraction']):.3f}
- valid depth fraction: {float(row['valid_depth_fraction']):.3f}
- perception confidence: {float(row['perception_confidence']):.3f}
- estimated target displacement: {shift_text}

Robot/execution:
- observed base pose error: {float(row['observed_base_error_m']):.3f} m
- IK attempt failed: {int(row['ik_failed'])}

Return ONLY compact JSON:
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

    r = requests.post(
        "http://localhost:11434/api/chat",
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()

    elapsed = time.perf_counter() - t0
    text = r.json().get("message", {}).get("content", "").strip()

    return extract_action(text), text, elapsed


def stratified_teacher_split(compound, teacher_n, seed):
    rng = np.random.default_rng(seed)

    if teacher_n >= len(compound):
        raise ValueError("--teacher-n must be smaller than compound dataset.")

    selected = []

    families = list(
        compound["disturbances"].dropna().unique()
    )

    rng.shuffle(families)

    # At least one from as many families as possible.
    for family in families:
        if len(selected) >= teacher_n:
            break

        d = compound[
            compound["disturbances"] == family
        ]

        idx = int(
            rng.choice(
                d.index.to_numpy(),
                size=1,
                replace=False,
            )[0]
        )

        selected.append(idx)

    # Fill remaining teacher slots.
    remaining = teacher_n - len(selected)

    if remaining > 0:
        pool = compound.loc[
            ~compound.index.isin(selected)
        ].index.to_numpy()

        extra = rng.choice(
            pool,
            size=remaining,
            replace=False,
        ).tolist()

        selected.extend(
            int(x) for x in extra
        )

    teacher = compound.loc[selected].copy()

    untouched = compound.loc[
        ~compound.index.isin(selected)
    ].copy()

    return teacher, untouched


def train_models(df, seed):
    X = df[FEATURES].astype(float)
    y = df["expert_action"].astype(str)

    dt = DecisionTreeClassifier(
        random_state=seed,
        min_samples_leaf=2,
        class_weight="balanced",
    )
    dt.fit(X, y)

    mapping = {
        a: i
        for i, a in enumerate(ACTIONS)
    }

    inv = {
        i: a
        for a, i in mapping.items()
    }

    y_int = np.array(
        [mapping[a] for a in y],
        dtype=int,
    )

    xgb = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.05,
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

    return np.array(
        [inv[i] for i in pred],
        dtype=object,
    )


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

    if perception_bad and action in {
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
    }:
        return 1

    if path_bad and action == "RETRY_MOTION":
        return 1

    if base_bad and action == "RETRY_ARM_IK":
        return 1

    if moved and action == "RETRY_ARM_IK":
        return 1

    return 0


def evaluate(df, pred, name):
    exact = []
    admissible = []
    critical = []

    for action, (_, row) in zip(
        pred,
        df.iterrows(),
    ):
        exact.append(
            int(
                action == row["expert_action"]
            )
        )

        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        admissible.append(
            int(
                action in allowed
            )
        )

        critical.append(
            critical_violation(
                action,
                row,
            )
        )

    return {
        "policy": name,
        "n": len(df),
        "exact_accuracy": np.mean(exact),
        "admissible_accuracy": np.mean(admissible),
        "critical_violation_rate": np.mean(critical),
    }, exact, admissible, critical


def main():
    args = parse_args()

    if not ATOMIC_PATH.exists():
        raise FileNotFoundError(
            f"Missing:\n  {ATOMIC_PATH}"
        )

    if not COMPOUND_PATH.exists():
        raise FileNotFoundError(
            f"Missing:\n  {COMPOUND_PATH}"
        )

    atomic = pd.read_csv(
        ATOMIC_PATH
    )

    compound = pd.read_csv(
        COMPOUND_PATH
    )

    teacher, untouched = stratified_teacher_split(
        compound,
        args.teacher_n,
        args.seed,
    )

    print()
    print("=" * 124)
    print("INTEGRATED V4 VALIDATED LLM DISTILLATION STUDY")
    print("=" * 124)
    print(
        f"Atomic training rows: {len(atomic)}"
    )
    print(
        f"Teacher candidates: {len(teacher)}"
    )
    print(
        f"Untouched compound test rows: {len(untouched)}"
    )
    print(
        f"Model: {args.model}"
    )
    print()

    teacher_rows = []

    for i, (_, row) in enumerate(
        teacher.iterrows(),
        start=1,
    ):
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
            error = (
                f"{type(ex).__name__}: {ex}"
            )

        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        valid_format = int(
            action in ACTIONS
        )

        admissible = int(
            action in allowed
        ) if valid_format else 0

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
            f"family={str(row['disturbances'])[:55]:<55} | "
            f"expert={row['expert_action']:<30} | "
            f"LLM={str(action):<30} | "
            f"adm={admissible} | "
            f"latency={latency:.1f}s"
        )

    teacher_results = pd.DataFrame(
        teacher_rows
    )

    teacher_results.to_csv(
        TEACHER_PATH,
        index=False,
    )

    validated = teacher_results[
        teacher_results["llm_admissible"] == 1
    ].copy()

    # Distill the LLM-selected admissible action.
    if len(validated):
        validated["expert_action"] = validated[
            "llm_action"
        ]

    validated.to_csv(
        VALIDATED_PATH,
        index=False,
    )

    # Keep columns shared by original atomic data.
    valid_for_training = (
        validated[atomic.columns]
        if len(validated)
        else atomic.iloc[0:0].copy()
    )

    augmented = pd.concat(
        [
            atomic,
            valid_for_training,
        ],
        ignore_index=True,
    )

    augmented.to_csv(
        AUGMENTED_PATH,
        index=False,
    )

    # Baseline atomic models.
    atomic_dt, atomic_xgb, mapping, inv = train_models(
        atomic,
        args.seed,
    )

    # Distilled models.
    dist_dt, dist_xgb, _, dist_inv = train_models(
        augmented,
        args.seed,
    )

    joblib.dump(
        {
            "model": dist_dt,
            "features": FEATURES,
        },
        DT_PATH,
    )

    joblib.dump(
        {
            "model": dist_xgb,
            "action_mapping": mapping,
            "features": FEATURES,
        },
        XGB_PATH,
    )

    X_test = untouched[
        FEATURES
    ].astype(float)

    pred_atomic_dt = atomic_dt.predict(
        X_test
    )

    pred_atomic_xgb = predict_xgb(
        atomic_xgb,
        X_test,
        inv,
    )

    pred_dist_dt = dist_dt.predict(
        X_test
    )

    pred_dist_xgb = predict_xgb(
        dist_xgb,
        X_test,
        dist_inv,
    )

    result_rows = []
    pred_df = untouched.copy()

    for name, pred, prefix in [
        ("Atomic_DT", pred_atomic_dt, "Atomic_DT"),
        ("Atomic_XGB", pred_atomic_xgb, "Atomic_XGB"),
        ("Distilled_DT", pred_dist_dt, "Distilled_DT"),
        ("Distilled_XGB", pred_dist_xgb, "Distilled_XGB"),
    ]:
        result, exact, adm, crit = evaluate(
            untouched,
            pred,
            name,
        )

        result_rows.append(
            result
        )

        pred_df[f"{prefix}_prediction"] = pred
        pred_df[f"{prefix}_exact"] = exact
        pred_df[f"{prefix}_admissible"] = adm
        pred_df[f"{prefix}_critical"] = crit

    summary = pd.DataFrame(
        result_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    pred_df.to_csv(
        PRED_PATH,
        index=False,
    )

    family_rows = []

    for family, d in pred_df.groupby(
        "disturbances"
    ):
        row = {
            "disturbances": family,
            "n": len(d),
        }

        for prefix in [
            "Atomic_DT",
            "Atomic_XGB",
            "Distilled_DT",
            "Distilled_XGB",
        ]:
            row[f"{prefix}_exact"] = d[
                f"{prefix}_exact"
            ].mean()

            row[f"{prefix}_admissible"] = d[
                f"{prefix}_admissible"
            ].mean()

            row[f"{prefix}_critical"] = d[
                f"{prefix}_critical"
            ].mean()

        family_rows.append(
            row
        )

    by_family = pd.DataFrame(
        family_rows
    ).sort_values(
        [
            "n",
            "disturbances",
        ],
        ascending=[
            False,
            True,
        ],
    )

    by_family.to_csv(
        BY_FAMILY_PATH,
        index=False,
    )

    teacher_summary = pd.DataFrame([
        {
            "teacher_candidates": len(
                teacher_results
            ),
            "valid_format_rate": teacher_results[
                "llm_valid_format"
            ].mean(),
            "admissible_rate": teacher_results[
                "llm_admissible"
            ].mean(),
            "validated_retained": len(
                validated
            ),
            "mean_llm_latency_s": teacher_results[
                "llm_latency_s"
            ].mean(),
        }
    ])

    teacher_summary.to_csv(
        TEACHER_SUMMARY_PATH,
        index=False,
    )

    print()
    print("=" * 124)
    print("LLM TEACHER VALIDATION")
    print("=" * 124)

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
    print("=" * 124)
    print("UNTOUCHED INTEGRATED COMPOUND TEST")
    print("=" * 124)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"exact={r['exact_accuracy']*100:6.2f}% | "
            f"admissible={r['admissible_accuracy']*100:6.2f}% | "
            f"critical_violation={r['critical_violation_rate']*100:6.2f}%"
        )

    print()
    print("Top families:")
    print(
        by_family.head(20).to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {TEACHER_PATH}")
    print(f"  {VALIDATED_PATH}")
    print(f"  {AUGMENTED_PATH}")
    print(f"  {TEACHER_SUMMARY_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAMILY_PATH}")
    print(f"  {PRED_PATH}")
    print(f"  {DT_PATH}")
    print(f"  {XGB_PATH}")


if __name__ == "__main__":
    main()
