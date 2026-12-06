r"""
experiments/integrated_sensor_retraining_study_v4.py

Retrain lightweight recovery policies on the CORRECTED integrated V3 sensor stack.

Why
---
The distribution-shift diagnostic showed that the old distilled XGBoost sees a
new integrated feature distribution and collapses to SEARCH_AND_REOBSERVE for
every first step.

This study rebuilds the lightweight training/evaluation data using exactly the
same integrated sensing implementation used in:
    integrated_closed_loop_sensor_grounded_recovery_v3.py

Design
------
TRAIN:
    atomic / single-failure integrated states only
    + clean/no-failure states

TEST:
    unseen compound integrated states (2-4 simultaneous disturbances)

Models:
    Decision Tree
    XGBoost

No LLM calls are made here.

Recommended pilot:
    py experiments\integrated_sensor_retraining_study_v4.py --atomic-per-class 60 --compound-test 400 --seed 2027

Outputs:
    data/integrated_v4_atomic_training.csv
    data/integrated_v4_atomic_holdout.csv
    data/integrated_v4_compound_test.csv
    results/integrated_v4_retraining_summary.csv
    results/integrated_v4_retraining_by_family.csv
    results/integrated_v4_retraining_predictions.csv
    models/integrated_v4_atomic_dt.joblib
    models/integrated_v4_atomic_xgb.joblib
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from collections import defaultdict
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

V3_PATH = EXPERIMENTS_DIR / "integrated_closed_loop_sensor_grounded_recovery_v3.py"

ATOMIC_TRAIN_PATH = DATA_DIR / "integrated_v4_atomic_training.csv"
ATOMIC_HOLDOUT_PATH = DATA_DIR / "integrated_v4_atomic_holdout.csv"
COMPOUND_PATH = DATA_DIR / "integrated_v4_compound_test.csv"

SUMMARY_PATH = RESULTS_DIR / "integrated_v4_retraining_summary.csv"
BY_FAMILY_PATH = RESULTS_DIR / "integrated_v4_retraining_by_family.csv"
PRED_PATH = RESULTS_DIR / "integrated_v4_retraining_predictions.csv"

DT_PATH = MODELS_DIR / "integrated_v4_atomic_dt.joblib"
XGB_PATH = MODELS_DIR / "integrated_v4_atomic_xgb.joblib"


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

ATOMIC_FAMILIES = [
    "NO_FAILURE",
    "PATH_OBSTACLE",
    "TARGET_OCCLUSION",
    "BASE_POSE_ERROR",
    "OBJECT_MOVED",
    "IK_FAILURE",
]

FAMILY_TO_ACTION = {
    "NO_FAILURE": "RETRY_MOTION",
    "PATH_OBSTACLE": "REPLAN_BASE_PATH",
    "TARGET_OCCLUSION": "SEARCH_AND_REOBSERVE",
    "BASE_POSE_ERROR": "CORRECT_BASE_POSE",
    "OBJECT_MOVED": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "IK_FAILURE": "RETRY_ARM_IK",
}


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_atomic_spec(v3, family, episode, rng):
    disturbances = tuple() if family == "NO_FAILURE" else (family,)

    return v3.EpisodeSpec(
        episode=episode,
        disturbances=disturbances,
        obstacle_distance=rng.uniform(0.38, 0.52),
        obstacle_half_x=rng.uniform(0.08, 0.13),
        obstacle_half_y=rng.uniform(0.24, 0.34),
        base_dx=rng.choice([-1, 1]) * rng.uniform(0.07, 0.14),
        base_dy=rng.choice([-1, 1]) * rng.uniform(0.03, 0.08),
        base_yaw_deg=rng.choice([-1, 1]) * rng.uniform(6.0, 12.0),
        object_dx=rng.uniform(-0.02, 0.08),
        object_dy=rng.choice([-1, 1]) * rng.uniform(0.08, 0.18),
    )


def make_compound_spec(v3, episode, rng):
    k = rng.choice([2, 2, 3, 3, 4])
    disturbances = tuple(
        sorted(
            rng.sample(
                v3.DISTURBANCES,
                k=k,
            )
        )
    )

    return v3.EpisodeSpec(
        episode=episode,
        disturbances=disturbances,
        obstacle_distance=rng.uniform(0.38, 0.52),
        obstacle_half_x=rng.uniform(0.08, 0.13),
        obstacle_half_y=rng.uniform(0.24, 0.34),
        base_dx=rng.choice([-1, 1]) * rng.uniform(0.07, 0.14),
        base_dy=rng.choice([-1, 1]) * rng.uniform(0.03, 0.08),
        base_yaw_deg=rng.choice([-1, 1]) * rng.uniform(6.0, 12.0),
        object_dx=rng.uniform(-0.02, 0.08),
        object_dy=rng.choice([-1, 1]) * rng.uniform(0.08, 0.18),
    )


def admissible_actions(s):
    """
    Set-valued action evaluation for compound states.
    Uses current integrated sensor/physical state.

    We allow independently useful immediate corrections while enforcing
    important epistemic/precedence restrictions.
    """
    perception_bad = (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    )

    path_bad = s["lidar_est_traversable"] == 0
    base_bad = s["physical_base_error_m"] >= 0.06
    moved = (
        s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] >= 0.06
    )
    ik_bad = s["ik_failed"] == 1

    allowed = set()

    if perception_bad:
        allowed.add("SEARCH_AND_REOBSERVE")

    if path_bad:
        allowed.add("REPLAN_BASE_PATH")

    if base_bad and not perception_bad:
        allowed.add("CORRECT_BASE_POSE")

    if moved and not perception_bad:
        allowed.add("REPLAN_ARM_TO_OBSERVED_OBJECT")

    if (
        ik_bad
        and not perception_bad
        and not base_bad
        and not moved
    ):
        allowed.add("RETRY_ARM_IK")

    if (
        not perception_bad
        and not path_bad
        and not base_bad
        and not moved
        and not ik_bad
    ):
        allowed.add("RETRY_MOTION")

    if not allowed:
        allowed.add("SEARCH_AND_REOBSERVE")

    return allowed


def critical_violation(action, s):
    perception_bad = (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    )

    path_bad = s["lidar_est_traversable"] == 0
    base_bad = s["physical_base_error_m"] >= 0.06
    moved = (
        s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] >= 0.06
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


def row_from_state(s, spec, family, expert_action, sample_id):
    row = {
        "sample_id": sample_id,
        "family": family,
        "disturbances": "|".join(spec.disturbances),
        "expert_action": expert_action,
        "admissible_actions": "|".join(
            sorted(admissible_actions(s))
        ),
    }

    for f in FEATURES:
        row[f] = s[f]

    # Evaluation-only fields
    row["object_detected"] = s["object_detected"]
    row["movement_known"] = s["movement_known"]
    row["lidar_est_traversable"] = s["lidar_est_traversable"]
    row["physical_base_error_m"] = s["physical_base_error_m"]
    row["physical_ik_feasible"] = s["physical_ik_feasible"]
    row["forced_ik_failure"] = s["forced_ik_failure"]

    return row


def collect_atomic(v3, env, per_class, seed):
    rng = random.Random(seed)
    rows = []
    sample_id = 0

    for family in ATOMIC_FAMILIES:
        kept = 0
        attempts = 0

        while kept < per_class:
            attempts += 1
            sample_id += 1

            spec = make_atomic_spec(
                v3,
                family,
                sample_id,
                rng,
            )

            world, _ = v3.build_world(
                env,
                spec,
            )

            s = v3.sense(
                env,
                world,
            )

            # Require that integrated sensor semantics actually represent the
            # intended single-failure family.
            oracle = v3.oracle_action(s)
            intended = FAMILY_TO_ACTION[family]

            if oracle != intended:
                if attempts > per_class * 50:
                    raise RuntimeError(
                        f"Could not collect enough valid {family} states. "
                        f"kept={kept}, attempts={attempts}"
                    )
                continue

            rows.append(
                row_from_state(
                    s,
                    spec,
                    family,
                    intended,
                    sample_id,
                )
            )
            kept += 1

        print(
            f"atomic {family:<20} collected={kept:>4} attempts={attempts:>4}"
        )

    return pd.DataFrame(rows)


def collect_compounds(v3, env, n, seed):
    rng = random.Random(seed + 100000)
    rows = []
    sample_id = 1000000
    attempts = 0

    while len(rows) < n:
        attempts += 1
        sample_id += 1

        spec = make_compound_spec(
            v3,
            sample_id,
            rng,
        )

        world, _ = v3.build_world(
            env,
            spec,
        )

        s = v3.sense(
            env,
            world,
        )

        oracle = v3.oracle_action(
            s
        )

        rows.append(
            row_from_state(
                s,
                spec,
                "|".join(spec.disturbances),
                oracle,
                sample_id,
            )
        )

        if len(rows) <= 10 or len(rows) % 100 == 0:
            print(
                f"compound collected={len(rows):>4}/{n} "
                f"attempts={attempts:>4}"
            )

    return pd.DataFrame(rows)


def train_models(train_df, seed):
    X = train_df[FEATURES].astype(float)
    y = train_df["expert_action"].astype(str)

    dt = DecisionTreeClassifier(
        random_state=seed,
        min_samples_leaf=2,
        class_weight="balanced",
    )
    dt.fit(X, y)

    mapping = {
        a: i for i, a in enumerate(ACTIONS)
    }
    inv = {
        i: a for a, i in mapping.items()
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

    xgb.fit(
        X,
        y_int,
    )

    return dt, xgb, mapping, inv


def xgb_predict(model, X, inv):
    pred = model.predict(X).astype(int)
    return np.array(
        [inv[i] for i in pred],
        dtype=object,
    )


def evaluate_predictions(df, pred, prefix):
    out = df.copy()

    out[f"{prefix}_prediction"] = pred

    exact = []
    admissible = []
    critical = []

    for p_action, (_, row) in zip(
        pred,
        out.iterrows(),
    ):
        exact.append(
            int(
                p_action == row["expert_action"]
            )
        )

        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        admissible.append(
            int(
                p_action in allowed
            )
        )

        state = {
            "object_detected": int(row["object_detected"]),
            "perception_confidence": float(row["perception_confidence"]),
            "movement_known": int(row["movement_known"]),
            "lidar_est_traversable": int(row["lidar_est_traversable"]),
            "physical_base_error_m": float(row["physical_base_error_m"]),
            "shift_measurement_available": int(
                row["shift_measurement_available"]
            ),
            "estimated_shift_m_filled": float(
                row["estimated_shift_m_filled"]
            ),
        }

        critical.append(
            critical_violation(
                p_action,
                state,
            )
        )

    out[f"{prefix}_exact"] = exact
    out[f"{prefix}_admissible"] = admissible
    out[f"{prefix}_critical"] = critical

    return out


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--atomic-per-class",
        type=int,
        default=60,
    )

    ap.add_argument(
        "--compound-test",
        type=int,
        default=400,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    v3 = load_module(
        V3_PATH,
        "integrated_retrain_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "integrated_retrain_env",
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    print()
    print("=" * 124)
    print("INTEGRATED SENSOR RETRAINING STUDY V4")
    print("=" * 124)
    print(
        "Train = corrected integrated sensor atomic states"
    )
    print(
        "Test  = unseen corrected integrated sensor compound states"
    )
    print(
        f"atomic/class={args.atomic_per_class} | "
        f"compound={args.compound_test} | "
        f"seed={args.seed}"
    )
    print()

    try:
        atomic = collect_atomic(
            v3,
            env,
            args.atomic_per_class,
            args.seed,
        )

        compound = collect_compounds(
            v3,
            env,
            args.compound_test,
            args.seed,
        )

    finally:
        p.disconnect()

    train_df, holdout_df = train_test_split(
        atomic,
        test_size=0.25,
        random_state=args.seed,
        stratify=atomic["expert_action"],
    )

    train_df.to_csv(
        ATOMIC_TRAIN_PATH,
        index=False,
    )

    holdout_df.to_csv(
        ATOMIC_HOLDOUT_PATH,
        index=False,
    )

    compound.to_csv(
        COMPOUND_PATH,
        index=False,
    )

    dt, xgb, mapping, inv = train_models(
        train_df,
        args.seed,
    )

    joblib.dump(
        {
            "model": dt,
            "features": FEATURES,
        },
        DT_PATH,
    )

    joblib.dump(
        {
            "model": xgb,
            "action_mapping": mapping,
            "features": FEATURES,
        },
        XGB_PATH,
    )

    # Atomic holdout
    Xh = holdout_df[FEATURES].astype(float)
    yh = holdout_df["expert_action"].astype(str)

    dt_h = dt.predict(Xh)
    xgb_h = xgb_predict(
        xgb,
        Xh,
        inv,
    )

    # Compound
    Xc = compound[FEATURES].astype(float)

    dt_c = dt.predict(Xc)
    xgb_c = xgb_predict(
        xgb,
        Xc,
        inv,
    )

    pred_df = evaluate_predictions(
        compound,
        dt_c,
        "DT",
    )

    pred_df = evaluate_predictions(
        pred_df,
        xgb_c,
        "XGB",
    )

    pred_df.to_csv(
        PRED_PATH,
        index=False,
    )

    summary = pd.DataFrame([
        {
            "policy": "DecisionTree",
            "atomic_holdout_accuracy": accuracy_score(yh, dt_h),
            "atomic_holdout_macro_f1": f1_score(
                yh,
                dt_h,
                average="macro",
            ),
            "compound_exact_accuracy": pred_df["DT_exact"].mean(),
            "compound_admissible_accuracy": pred_df[
                "DT_admissible"
            ].mean(),
            "compound_critical_violation_rate": pred_df[
                "DT_critical"
            ].mean(),
        },
        {
            "policy": "XGBoost",
            "atomic_holdout_accuracy": accuracy_score(yh, xgb_h),
            "atomic_holdout_macro_f1": f1_score(
                yh,
                xgb_h,
                average="macro",
            ),
            "compound_exact_accuracy": pred_df["XGB_exact"].mean(),
            "compound_admissible_accuracy": pred_df[
                "XGB_admissible"
            ].mean(),
            "compound_critical_violation_rate": pred_df[
                "XGB_critical"
            ].mean(),
        },
    ])

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    family_rows = []

    for family, d in pred_df.groupby(
        "disturbances"
    ):
        family_rows.append({
            "disturbances": family,
            "n": len(d),
            "DT_exact": d["DT_exact"].mean(),
            "DT_admissible": d["DT_admissible"].mean(),
            "DT_critical": d["DT_critical"].mean(),
            "XGB_exact": d["XGB_exact"].mean(),
            "XGB_admissible": d["XGB_admissible"].mean(),
            "XGB_critical": d["XGB_critical"].mean(),
        })

    by_family = pd.DataFrame(
        family_rows
    ).sort_values(
        ["n", "disturbances"],
        ascending=[False, True],
    )

    by_family.to_csv(
        BY_FAMILY_PATH,
        index=False,
    )

    print()
    print("=" * 124)
    print("INTEGRATED ATOMIC HOLDOUT")
    print("=" * 124)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"accuracy={r['atomic_holdout_accuracy']*100:6.2f}% | "
            f"macro_f1={r['atomic_holdout_macro_f1']:.3f}"
        )

    print()
    print("=" * 124)
    print("UNSEEN INTEGRATED COMPOUND TEST")
    print("=" * 124)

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
        by_family.head(20).to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {ATOMIC_TRAIN_PATH}")
    print(f"  {ATOMIC_HOLDOUT_PATH}")
    print(f"  {COMPOUND_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAMILY_PATH}")
    print(f"  {PRED_PATH}")
    print(f"  {DT_PATH}")
    print(f"  {XGB_PATH}")


if __name__ == "__main__":
    main()
