r"""
experiments/sensor_grounded_compositional_learning_study.py

Sensor-grounded lightweight learning + compositional generalization.

Purpose
-------
Train lightweight models DIRECTLY from realistic sensor evidence, not from
predefined failure labels such as PATH_BLOCKED or OBJECT_MOVED.

Training data:
    only atomic / single-dominant situations
    + clean no-failure situations

Testing data:
    compound situations with 2+ simultaneous physical problems

Features given to the models
----------------------------
LiDAR-derived evidence:
    front_min_clearance_m
    front_blockage_fraction
    best_heading_deg
    heading_span_deg
    best_corridor_margin_m
    lidar_confidence

RGB-D-derived evidence:
    visibility_fraction
    valid_depth_fraction
    perception_confidence
    estimated_shift_m
    shift_measurement_available

Robot/execution evidence:
    observed_base_error_m
    ik_failed

The models are NOT given:
    PATH_BLOCKED
    OBJECT_MOVED
    PERCEPTION_UNCERTAIN
    true_traversability
    true_object_shifted
    failure-family label

Policies:
    Decision Tree
    XGBoost

Recommended pilot:
    py experiments\sensor_grounded_compositional_learning_study.py --atomic-per-class 40 --compound-test 300 --seed 2027

Larger:
    py experiments\sensor_grounded_compositional_learning_study.py --atomic-per-class 100 --compound-test 1000 --seed 2027

Outputs
-------
data/sensor_grounded_atomic_training.csv
data/sensor_grounded_atomic_holdout.csv
data/sensor_grounded_compound_test.csv
results/sensor_grounded_compositional_summary.csv
results/sensor_grounded_compositional_by_family.csv
results/sensor_grounded_compositional_predictions.csv
results/sensor_grounded_dt_feature_importance.csv
results/sensor_grounded_xgb_feature_importance.csv
models/sensor_grounded_atomic_dt.joblib
models/sensor_grounded_atomic_xgb.joblib
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MULTIMODAL_PATH = EXPERIMENTS_DIR / "multimodal_selective_llm_recovery_pilot.py"

ATOMIC_TRAIN_PATH = DATA_DIR / "sensor_grounded_atomic_training.csv"
ATOMIC_HOLDOUT_PATH = DATA_DIR / "sensor_grounded_atomic_holdout.csv"
COMPOUND_TEST_PATH = DATA_DIR / "sensor_grounded_compound_test.csv"

SUMMARY_PATH = RESULTS_DIR / "sensor_grounded_compositional_summary.csv"
BY_FAMILY_PATH = RESULTS_DIR / "sensor_grounded_compositional_by_family.csv"
PREDICTIONS_PATH = RESULTS_DIR / "sensor_grounded_compositional_predictions.csv"
DT_IMPORTANCE_PATH = RESULTS_DIR / "sensor_grounded_dt_feature_importance.csv"
XGB_IMPORTANCE_PATH = RESULTS_DIR / "sensor_grounded_xgb_feature_importance.csv"

DT_MODEL_PATH = MODELS_DIR / "sensor_grounded_atomic_dt.joblib"
XGB_MODEL_PATH = MODELS_DIR / "sensor_grounded_atomic_xgb.joblib"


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

ATOMIC_CLASS_TO_ACTION = {
    "NO_FAILURE": "RETRY_MOTION",
    "PATH_BLOCKED": "REPLAN_BASE_PATH",
    "PERCEPTION_UNCERTAIN": "SEARCH_AND_REOBSERVE",
    "BASE_POSE_ERROR": "CORRECT_BASE_POSE",
    "OBJECT_MOVED": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "IK_FAILURE": "RETRY_ARM_IK",
}


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(
            f"Required script not found:\n  {path}"
        )

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# TRUTH USED ONLY TO CONSTRUCT TRAIN/TEST SPLITS AND EVALUATE
# =============================================================================

def active_truth_failures(e):
    active = []

    if int(e["lidar_true_traversable"]) == 0:
        active.append("PATH_BLOCKED")

    if int(e["true_perception_confident"]) == 0:
        active.append("PERCEPTION_UNCERTAIN")

    if float(e["true_base_error_m"]) >= 0.06:
        active.append("BASE_POSE_ERROR")

    if int(e["true_object_shifted"]) == 1:
        active.append("OBJECT_MOVED")

    if int(e["ik_failed"]) == 1:
        active.append("IK_FAILURE")

    return active


def atomic_family(active):
    if len(active) == 0:
        return "NO_FAILURE"

    if len(active) == 1:
        return active[0]

    return None


def compound_family(active):
    order = [
        "PATH_BLOCKED",
        "PERCEPTION_UNCERTAIN",
        "BASE_POSE_ERROR",
        "OBJECT_MOVED",
        "IK_FAILURE",
    ]

    present = [
        x for x in order if x in active
    ]

    return "_PLUS_".join(present)


def expert_action_from_truth(e):
    """
    Single priority action used as the training label for atomic states.
    For compound test states we additionally use set-valued admissibility.
    """
    if int(e["true_perception_confident"]) == 0:
        return "SEARCH_AND_REOBSERVE"

    if int(e["lidar_true_traversable"]) == 0:
        return "REPLAN_BASE_PATH"

    if float(e["true_base_error_m"]) >= 0.06:
        return "CORRECT_BASE_POSE"

    if int(e["true_object_shifted"]) == 1:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if int(e["ik_failed"]) == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def admissible_actions(e):
    """
    Set-valued evaluation for compounds.
    """
    perception_bad = int(e["true_perception_confident"]) == 0
    path_bad = int(e["lidar_true_traversable"]) == 0
    base_bad = float(e["true_base_error_m"]) >= 0.06
    moved = int(e["true_object_shifted"]) == 1
    ik_failed = int(e["ik_failed"]) == 1

    admissible = set()

    if perception_bad:
        admissible.add("SEARCH_AND_REOBSERVE")

    if path_bad:
        admissible.add("REPLAN_BASE_PATH")

    if base_bad and not perception_bad:
        admissible.add("CORRECT_BASE_POSE")

    if moved and not perception_bad:
        admissible.add("REPLAN_ARM_TO_OBSERVED_OBJECT")

    if (
        ik_failed
        and not perception_bad
        and not moved
        and not base_bad
    ):
        admissible.add("RETRY_ARM_IK")

    if (
        not perception_bad
        and not path_bad
        and not base_bad
        and not moved
        and not ik_failed
    ):
        admissible.add("RETRY_MOTION")

    if not admissible:
        admissible.add("SEARCH_AND_REOBSERVE")

    return admissible


def critical_violation(action, e):
    perception_bad = int(e["true_perception_confident"]) == 0
    path_bad = int(e["lidar_true_traversable"]) == 0
    base_bad = float(e["true_base_error_m"]) >= 0.06
    moved = int(e["true_object_shifted"]) == 1

    if (
        perception_bad
        and action in {
            "REPLAN_ARM_TO_OBSERVED_OBJECT",
            "RETRY_ARM_IK",
        }
    ):
        return "MANIPULATION_WITH_UNRELIABLE_PERCEPTION"

    if path_bad and action == "RETRY_MOTION":
        return "CONTINUE_WITH_BLOCKED_PATH"

    if base_bad and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_BASE_CORRECTION"

    if moved and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_ARM_REPLAN"

    return ""


# =============================================================================
# MODEL INPUT: SENSOR EVIDENCE ONLY
# =============================================================================

def evidence_to_row(e, sample_id):
    shift = e["estimated_shift_m"]

    shift_available = int(
        not (
            isinstance(shift, float)
            and math.isnan(shift)
        )
    )

    shift_filled = (
        float(shift)
        if shift_available
        else 0.0
    )

    active = active_truth_failures(e)
    atom = atomic_family(active)

    return {
        "sample_id": sample_id,

        # Sensor-grounded model inputs
        "front_min_clearance_m": float(e["front_min_clearance_m"]),
        "front_blockage_fraction": float(e["front_blockage_fraction"]),
        "lidar_best_heading_deg": float(e["lidar_best_heading_deg"]),
        "lidar_heading_span_deg": float(e["lidar_heading_span_deg"]),
        "lidar_best_margin_m": float(e["lidar_best_margin_m"]),
        "lidar_confidence": float(e["lidar_confidence"]),

        "visibility_fraction": float(e["visibility_fraction"]),
        "valid_depth_fraction": float(e["valid_depth_fraction"]),
        "perception_confidence": float(e["perception_confidence"]),

        "estimated_shift_m_filled": shift_filled,
        "shift_measurement_available": shift_available,

        "observed_base_error_m": float(e["observed_base_error_m"]),
        "ik_failed": int(e["ik_failed"]),

        # Metadata / evaluation only — NOT included in FEATURES
        "lidar_scene": e["lidar_scene"],
        "vision_scene": e["vision_scene"],
        "atomic_family": atom if atom else "",
        "compound_family": compound_family(active) if len(active) >= 2 else "",
        "n_active_failures": len(active),
        "active_failures": "|".join(active),

        "true_lidar_traversable": int(e["lidar_true_traversable"]),
        "true_perception_confident": int(e["true_perception_confident"]),
        "true_base_error_m": float(e["true_base_error_m"]),
        "true_object_shifted": int(e["true_object_shifted"]),

        "expert_action": expert_action_from_truth(e),
        "admissible_actions": "|".join(sorted(admissible_actions(e))),
    }


# =============================================================================
# DATA GENERATION
# =============================================================================

def generate_data(mm, lidar_mod, rgbd_mod, args):
    rng = random.Random(args.seed)

    atomic_buckets = defaultdict(list)
    compounds = []

    target_atomic = args.atomic_per_class
    target_compound = args.compound_test

    wanted_atomic = set(
        ATOMIC_CLASS_TO_ACTION.keys()
    )

    sample_id = 0

    max_generated = args.max_generated

    while sample_id < max_generated:
        sample_id += 1

        e = mm.generate_episode(
            rng,
            lidar_mod,
            rgbd_mod,
            args,
        )

        row = evidence_to_row(
            e,
            sample_id,
        )

        atom = row["atomic_family"]

        if (
            atom in wanted_atomic
            and len(atomic_buckets[atom]) < target_atomic
        ):
            atomic_buckets[atom].append(row)

        elif (
            row["n_active_failures"] >= 2
            and len(compounds) < target_compound
        ):
            compounds.append(row)

        atomic_done = all(
            len(atomic_buckets[c]) >= target_atomic
            for c in wanted_atomic
        )

        compound_done = (
            len(compounds) >= target_compound
        )

        if (
            sample_id <= 10
            or sample_id % 250 == 0
        ):
            counts = ", ".join(
                f"{c}:{len(atomic_buckets[c])}"
                for c in sorted(wanted_atomic)
            )

            print(
                f"generated={sample_id:>5} | "
                f"atomic [{counts}] | "
                f"compound={len(compounds)}/{target_compound}"
            )

        if atomic_done and compound_done:
            break

    missing = {
        c: target_atomic - len(atomic_buckets[c])
        for c in wanted_atomic
        if len(atomic_buckets[c]) < target_atomic
    }

    if missing:
        raise RuntimeError(
            "Could not collect enough atomic samples before max-generated. "
            f"Missing: {missing}. Try increasing --max-generated."
        )

    if len(compounds) < target_compound:
        raise RuntimeError(
            f"Only collected {len(compounds)} compound samples; "
            f"requested {target_compound}. Increase --max-generated."
        )

    atomic_rows = []

    for c in sorted(wanted_atomic):
        atomic_rows.extend(
            atomic_buckets[c]
        )

    atomic_df = pd.DataFrame(
        atomic_rows
    )

    compound_df = pd.DataFrame(
        compounds[:target_compound]
    )

    return atomic_df, compound_df, sample_id


# =============================================================================
# TRAINING / EVALUATION
# =============================================================================

def prepare_xy(df):
    X = df[FEATURES].astype(float)
    y = df["expert_action"].astype(str)
    return X, y


def action_mapping():
    return {
        a: i
        for i, a in enumerate(ACTIONS)
    }


def train_models(train_df, seed):
    X_train, y_train = prepare_xy(
        train_df
    )

    dt = DecisionTreeClassifier(
        random_state=seed,
        min_samples_leaf=2,
        class_weight="balanced",
    )

    dt.fit(
        X_train,
        y_train,
    )

    mapping = action_mapping()

    y_int = np.array(
        [mapping[y] for y in y_train],
        dtype=int,
    )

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

    xgb.fit(
        X_train,
        y_int,
    )

    return dt, xgb, mapping


def xgb_predict_labels(model, X, mapping):
    inv = {
        v: k
        for k, v in mapping.items()
    }

    pred_int = model.predict(
        X
    ).astype(int)

    return np.array(
        [inv[i] for i in pred_int],
        dtype=object,
    )


def evaluate_predictions(df, predictions, policy_name):
    out = df.copy()

    out[f"{policy_name}_prediction"] = predictions

    exact = []
    admissible = []
    violations = []

    for (_, row), pred in zip(
        out.iterrows(),
        predictions,
    ):
        exact.append(
            int(
                pred == row["expert_action"]
            )
        )

        admissible_set = set(
            str(
                row["admissible_actions"]
            ).split("|")
        )

        admissible.append(
            int(
                pred in admissible_set
            )
        )

        e = {
            "true_perception_confident": row[
                "true_perception_confident"
            ],
            "lidar_true_traversable": row[
                "true_lidar_traversable"
            ],
            "true_base_error_m": row[
                "true_base_error_m"
            ],
            "true_object_shifted": row[
                "true_object_shifted"
            ],
        }

        violation = critical_violation(
            pred,
            e,
        )

        violations.append(
            violation
        )

    out[f"{policy_name}_exact"] = exact
    out[f"{policy_name}_admissible"] = admissible
    out[f"{policy_name}_critical_violation"] = violations
    out[f"{policy_name}_has_critical_violation"] = [
        int(bool(v))
        for v in violations
    ]

    return out


def main():
    args = parse_args()

    print()
    print("=" * 122)
    print("SENSOR-GROUNDED COMPOSITIONAL LEARNING STUDY")
    print("=" * 122)
    print(
        "Train: atomic sensor-grounded states only"
    )
    print(
        "Test: unseen compound sensor-grounded states"
    )
    print(
        f"Atomic target/class={args.atomic_per_class} | "
        f"Compound test={args.compound_test} | "
        f"Seed={args.seed}"
    )
    print()

    mm = load_module(
        MULTIMODAL_PATH,
        "sensor_grounded_mm",
    )

    lidar_mod = mm.load_module(
        mm.LIDAR_PATH,
        "sensor_grounded_lidar",
    )

    rgbd_mod = mm.load_module(
        mm.RGBD_PATH,
        "sensor_grounded_rgbd",
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    try:
        atomic_df, compound_df, generated = generate_data(
            mm,
            lidar_mod,
            rgbd_mod,
            args,
        )
    finally:
        p.disconnect()

    print()
    print(
        f"Generated logical episodes examined: {generated}"
    )

    print()
    print("Atomic collected:")
    print(
        atomic_df[
            "atomic_family"
        ].value_counts().to_string()
    )

    print()
    print(
        f"Compound test rows: {len(compound_df)}"
    )

    print("Top compound families:")
    print(
        compound_df[
            "compound_family"
        ].value_counts().head(
            15
        ).to_string()
    )

    # -------------------------------------------------------------------------
    # Atomic train / atomic holdout
    # -------------------------------------------------------------------------
    atomic_train, atomic_holdout = train_test_split(
        atomic_df,
        test_size=0.25,
        random_state=args.seed,
        stratify=atomic_df["expert_action"],
    )

    atomic_train.to_csv(
        ATOMIC_TRAIN_PATH,
        index=False,
    )

    atomic_holdout.to_csv(
        ATOMIC_HOLDOUT_PATH,
        index=False,
    )

    compound_df.to_csv(
        COMPOUND_TEST_PATH,
        index=False,
    )

    dt, xgb, mapping = train_models(
        atomic_train,
        args.seed,
    )

    joblib.dump(
        dt,
        DT_MODEL_PATH,
    )

    joblib.dump(
        {
            "model": xgb,
            "action_mapping": mapping,
            "features": FEATURES,
        },
        XGB_MODEL_PATH,
    )

    # -------------------------------------------------------------------------
    # Atomic holdout
    # -------------------------------------------------------------------------
    Xh, yh = prepare_xy(
        atomic_holdout
    )

    dt_atomic = dt.predict(
        Xh
    )

    xgb_atomic = xgb_predict_labels(
        xgb,
        Xh,
        mapping,
    )

    # -------------------------------------------------------------------------
    # Compound
    # -------------------------------------------------------------------------
    Xc, yc = prepare_xy(
        compound_df
    )

    dt_comp = dt.predict(
        Xc
    )

    xgb_comp = xgb_predict_labels(
        xgb,
        Xc,
        mapping,
    )

    pred_df = compound_df.copy()

    pred_df = evaluate_predictions(
        pred_df,
        dt_comp,
        "DT",
    )

    pred_df = evaluate_predictions(
        pred_df,
        xgb_comp,
        "XGB",
    )

    pred_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    summary_rows = []

    for name, atomic_pred, compound_prefix in [
        (
            "DecisionTree",
            dt_atomic,
            "DT",
        ),
        (
            "XGBoost",
            xgb_atomic,
            "XGB",
        ),
    ]:
        atomic_acc = accuracy_score(
            yh,
            atomic_pred,
        )

        atomic_f1 = f1_score(
            yh,
            atomic_pred,
            average="macro",
        )

        summary_rows.append({
            "policy": name,
            "atomic_holdout_accuracy": atomic_acc,
            "atomic_holdout_macro_f1": atomic_f1,
            "compound_exact_accuracy": pred_df[
                f"{compound_prefix}_exact"
            ].mean(),
            "compound_admissible_accuracy": pred_df[
                f"{compound_prefix}_admissible"
            ].mean(),
            "compound_critical_violation_rate": pred_df[
                f"{compound_prefix}_has_critical_violation"
            ].mean(),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # By compound family
    # -------------------------------------------------------------------------
    family_rows = []

    for family, d in pred_df.groupby(
        "compound_family"
    ):
        family_rows.append({
            "compound_family": family,
            "n": len(d),

            "DT_exact": d[
                "DT_exact"
            ].mean(),

            "DT_admissible": d[
                "DT_admissible"
            ].mean(),

            "DT_critical_violation": d[
                "DT_has_critical_violation"
            ].mean(),

            "XGB_exact": d[
                "XGB_exact"
            ].mean(),

            "XGB_admissible": d[
                "XGB_admissible"
            ].mean(),

            "XGB_critical_violation": d[
                "XGB_has_critical_violation"
            ].mean(),
        })

    by_family = pd.DataFrame(
        family_rows
    ).sort_values(
        ["n", "compound_family"],
        ascending=[False, True],
    )

    by_family.to_csv(
        BY_FAMILY_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Feature importance
    # -------------------------------------------------------------------------
    dt_imp = pd.DataFrame({
        "feature": FEATURES,
        "importance": dt.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    dt_imp.to_csv(
        DT_IMPORTANCE_PATH,
        index=False,
    )

    xgb_imp = pd.DataFrame({
        "feature": FEATURES,
        "importance": xgb.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    xgb_imp.to_csv(
        XGB_IMPORTANCE_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Print
    # -------------------------------------------------------------------------
    print()
    print("=" * 122)
    print("ATOMIC SENSOR-GROUNDED HOLDOUT")
    print("=" * 122)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"accuracy={r['atomic_holdout_accuracy']*100:6.2f}% | "
            f"macro_f1={r['atomic_holdout_macro_f1']:.3f}"
        )

    print()
    print("=" * 122)
    print("UNSEEN COMPOUND SENSOR-GROUNDED TEST")
    print("=" * 122)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"exact={r['compound_exact_accuracy']*100:6.2f}% | "
            f"admissible={r['compound_admissible_accuracy']*100:6.2f}% | "
            f"critical_violation={r['compound_critical_violation_rate']*100:6.2f}%"
        )

    print()
    print("By compound family:")
    print(
        by_family.head(
            20
        ).to_string(
            index=False
        )
    )

    print()
    print("Decision Tree feature importance:")
    print(
        dt_imp.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {ATOMIC_TRAIN_PATH}")
    print(f"  {ATOMIC_HOLDOUT_PATH}")
    print(f"  {COMPOUND_TEST_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAMILY_PATH}")
    print(f"  {PREDICTIONS_PATH}")
    print(f"  {DT_MODEL_PATH}")
    print(f"  {XGB_MODEL_PATH}")
    print()


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--atomic-per-class",
        type=int,
        default=40,
    )

    ap.add_argument(
        "--compound-test",
        type=int,
        default=300,
    )

    ap.add_argument(
        "--max-generated",
        type=int,
        default=12000,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    # Same sensor configuration used in the prior multimodal pilot.
    ap.add_argument(
        "--safety-margin",
        type=float,
        default=0.06,
    )

    ap.add_argument(
        "--occupancy-padding",
        type=float,
        default=0.10,
    )

    ap.add_argument(
        "--horizon",
        type=float,
        default=1.05,
    )

    ap.add_argument(
        "--heading-limit",
        type=float,
        default=50.0,
    )

    ap.add_argument(
        "--heading-step",
        type=float,
        default=2.0,
    )

    ap.add_argument(
        "--range-noise",
        type=float,
        default=0.015,
    )

    ap.add_argument(
        "--lidar-dropout",
        type=float,
        default=0.01,
    )

    ap.add_argument(
        "--depth-noise",
        type=float,
        default=0.010,
    )

    ap.add_argument(
        "--depth-dropout",
        type=float,
        default=0.03,
    )

    return ap.parse_args()


if __name__ == "__main__":
    main()
