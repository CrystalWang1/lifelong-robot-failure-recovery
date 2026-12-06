r"""
experiments/emergent_v6_transition_augmentation.py

Closed-loop transition-state augmentation for the emergent V5 benchmark.

Why
---
The V5 failure diagnostic showed that all learned-policy failures were repeated
action loops. The static Atomic_XGB was correct on the initial state of many
episodes, but after one or two recoveries it entered NEW transitional states
such as:
    OBJECT after SEARCH/BASE recovery
    BASE after object replanning
and then repeatedly predicted RETRY_MOTION or SEARCH_AND_REOBSERVE.

This indicates a closed-loop state-distribution problem:
the classifier was trained on initial atomic states, not the states generated
by its own actions.

This script performs ONE DAgger-style dataset-aggregation iteration:

TRAINING WORLDS (fresh seed, separate from V5 test):
    randomized physical world
      -> current Atomic_XGB rollout
      -> collect every visited sensor state
      -> label that state with the sensor-grounded oracle action
      -> add useful disagreement / no-progress states to training set

Then retrain XGBoost and evaluate on the ORIGINAL saved V5 randomized worlds
(seed 2027) without training on them.

Policies evaluated:
    Original_Atomic_XGB
    Transition_XGB
    Transition_Hybrid_XGB

No LLM calls.

Recommended:
    py experiments\emergent_v6_transition_augmentation.py --train-episodes 300 --train-seed 3027 --max-steps 8

Outputs:
    data/emergent_v6_transition_teaching.csv
    data/emergent_v6_augmented_training.csv
    results/emergent_v6_summary.csv
    results/emergent_v6_by_failure.csv
    results/emergent_v6_failure_episodes.csv
    models/emergent_v6_transition_xgb.joblib
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

V5_PATH = EXPERIMENTS_DIR / "emergent_failure_randomized_world_study_v5.py"
ATOMIC_TRAIN_PATH = DATA_DIR / "integrated_v4_atomic_training.csv"
TEST_SPEC_PATH = DATA_DIR / "emergent_v5_episode_specs.csv"
ORIGINAL_MODEL_PATH = MODELS_DIR / "integrated_v4_atomic_xgb.joblib"

TEACHING_PATH = DATA_DIR / "emergent_v6_transition_teaching.csv"
AUGMENTED_PATH = DATA_DIR / "emergent_v6_augmented_training.csv"

SUMMARY_PATH = RESULTS_DIR / "emergent_v6_summary.csv"
BY_FAILURE_PATH = RESULTS_DIR / "emergent_v6_by_failure.csv"
FAILURES_PATH = RESULTS_DIR / "emergent_v6_failure_episodes.csv"

MODEL_OUT = MODELS_DIR / "emergent_v6_transition_xgb.joblib"


ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-episodes", type=int, default=300)
    ap.add_argument("--train-seed", type=int, default=3027)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def make_saved_spec(v5, row):
    return v5.WorldSpec(
        episode=int(row["episode"]),
        obstacle_present=int(row["obstacle_present"]),
        obstacle_distance=float(row["obstacle_distance"]),
        obstacle_lateral=float(row["obstacle_lateral"]),
        obstacle_half_x=float(row["obstacle_half_x"]),
        obstacle_half_y=float(row["obstacle_half_y"]),
        occluder_present=int(row["occluder_present"]),
        occluder_fraction=float(row["occluder_fraction"]),
        occluder_lateral=float(row["occluder_lateral"]),
        occluder_half_x=float(row["occluder_half_x"]),
        occluder_half_y=float(row["occluder_half_y"]),
        occluder_half_z=float(row["occluder_half_z"]),
        base_dx=float(row["base_dx"]),
        base_dy=float(row["base_dy"]),
        base_yaw_deg=float(row["base_yaw_deg"]),
        object_dx=float(row["object_dx"]),
        object_dy=float(row["object_dy"]),
        ik_degradation=int(row["ik_degradation"]),
    )


def predict_action(model, features, inv, s):
    X = pd.DataFrame(
        [[s[f] for f in features]],
        columns=features,
    ).astype(float)

    pred = int(model.predict(X)[0])
    return inv[pred]


def train_xgb(df, features, seed):
    mapping = {a: i for i, a in enumerate(ACTIONS)}
    inv = {i: a for a, i in mapping.items()}

    X = df[features].astype(float)
    y = np.array(
        [mapping[a] for a in df["expert_action"].astype(str)],
        dtype=int,
    )

    model = XGBClassifier(
        n_estimators=260,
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
    model.fit(X, y)

    return model, mapping, inv


def material_change(before, after):
    if int(before["lidar_est_traversable"]) != int(after["lidar_est_traversable"]):
        return True
    if int(before["object_detected"]) != int(after["object_detected"]):
        return True
    if int(before["movement_known"]) != int(after["movement_known"]):
        return True
    if int(before["ik_failed"]) != int(after["ik_failed"]):
        return True

    if abs(
        float(before["physical_base_error_m"])
        - float(after["physical_base_error_m"])
    ) >= 0.02:
        return True

    if (
        int(before["shift_measurement_available"]) == 1
        and int(after["shift_measurement_available"]) == 1
        and abs(
            float(before["estimated_shift_m_filled"])
            - float(after["estimated_shift_m_filled"])
        ) >= 0.02
    ):
        return True

    if abs(
        float(before["perception_confidence"])
        - float(after["perception_confidence"])
    ) >= 0.10:
        return True

    return False


def collect_transition_teaching(
    v5,
    v3,
    env,
    original_model,
    features,
    inv,
    train_episodes,
    train_seed,
    max_steps,
):
    specs = v5.sample_specs(
        train_episodes,
        train_seed,
    )

    rows = []
    sample_id = 0

    for spec in specs:
        world, occluder_id = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        previous_action = None
        repeated_count = 0

        for step in range(1, max_steps + 1):
            s = v3.sense(env, world)

            if v5.task_complete(s):
                break

            expert = v5.oracle_action(s)
            predicted = predict_action(
                original_model,
                features,
                inv,
                s,
            )

            if predicted == previous_action:
                repeated_count += 1
            else:
                repeated_count = 1

            pre_sig = v5.emergent_failure_signature(s)

            ok, occluder_id = v5.execute_action(
                v3,
                env,
                world,
                occluder_id,
                predicted,
            )

            after = v3.sense(env, world)
            changed = material_change(s, after)

            # Keep states that reveal closed-loop weaknesses:
            # disagreement with expert OR repeated no-progress behavior.
            useful = (
                predicted != expert
                or (repeated_count >= 2 and not changed)
            )

            if useful:
                sample_id += 1

                row = {
                    "sample_id": sample_id,
                    "source": "transition_aggregation",
                    "train_episode": spec.episode,
                    "step": step,
                    "emergent_failure": pre_sig,
                    "original_prediction": predicted,
                    "expert_action": expert,
                    "execution_ok": int(ok),
                    "material_state_change": int(changed),
                    "repeated_count": repeated_count,
                }

                for f in features:
                    row[f] = s[f]

                rows.append(row)

            previous_action = predicted

        if spec.episode <= 5 or spec.episode % 50 == 0:
            print(
                f"training rollout {spec.episode:>3}/{train_episodes} | "
                f"teaching rows so far={len(rows)}"
            )

    return pd.DataFrame(rows)


def deduplicate_teaching(teaching, features):
    if len(teaching) == 0:
        return teaching

    # Round continuous features before duplicate detection so repeated loop
    # states do not overwhelm the original training distribution.
    d = teaching.copy()

    round_cols = [
        f for f in features
        if f not in {
            "shift_measurement_available",
            "ik_failed",
        }
    ]

    for c in round_cols:
        d[f"_round_{c}"] = pd.to_numeric(
            d[c],
            errors="coerce",
        ).round(3)

    key_cols = (
        [f"_round_{c}" for c in round_cols]
        + ["shift_measurement_available", "ik_failed", "expert_action"]
    )

    d = d.drop_duplicates(
        subset=key_cols,
        keep="first",
    )

    return d.drop(
        columns=[c for c in d.columns if c.startswith("_round_")]
    )


def apply_shell(v5, s, raw):
    return v5.apply_minimal_shell(s, raw)


def run_policy(
    policy,
    specs,
    v5,
    v3,
    env,
    model,
    features,
    inv,
    max_steps,
):
    episode_rows = []

    for spec in specs:
        world, occluder_id = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        overrides = 0
        action_sequence = []

        initial = v3.sense(env, world)
        initial_sig = v5.emergent_failure_signature(initial)

        for step in range(1, max_steps + 1):
            s = v3.sense(env, world)

            if v5.task_complete(s):
                break

            raw = predict_action(
                model,
                features,
                inv,
                s,
            )

            action = raw
            reason = ""

            if policy.endswith("Hybrid_XGB"):
                action, reason = apply_shell(
                    v5,
                    s,
                    raw,
                )
                if reason:
                    overrides += 1

            action_sequence.append(action)

            _, occluder_id = v5.execute_action(
                v3,
                env,
                world,
                occluder_id,
                action,
            )

        final = v3.sense(env, world)

        episode_rows.append({
            "policy": policy,
            "episode": spec.episode,
            "initial_emergent_failure": initial_sig,
            "task_success": int(v5.task_complete(final)),
            "steps": len(action_sequence),
            "overrides": overrides,
            "final_emergent_failure": v5.emergent_failure_signature(final),
            "action_sequence": " -> ".join(action_sequence),
        })

    return pd.DataFrame(episode_rows)


def main():
    args = parse_args()

    if not ATOMIC_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Missing atomic training data:\n  {ATOMIC_TRAIN_PATH}"
        )
    if not TEST_SPEC_PATH.exists():
        raise FileNotFoundError(
            f"Missing V5 saved test specs:\n  {TEST_SPEC_PATH}"
        )
    if not ORIGINAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing original Atomic XGB:\n  {ORIGINAL_MODEL_PATH}"
        )

    v5 = load_module(
        V5_PATH,
        "emergent_v6_v5",
    )

    v3 = load_module(
        v5.V3_PATH,
        "emergent_v6_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "emergent_v6_env",
    )

    original_bundle = joblib.load(
        ORIGINAL_MODEL_PATH
    )

    original_model = original_bundle["model"]
    features = original_bundle["features"]
    mapping = original_bundle["action_mapping"]
    inv = {int(v): k for k, v in mapping.items()}

    atomic = pd.read_csv(
        ATOMIC_TRAIN_PATH
    )

    test_specs_df = pd.read_csv(
        TEST_SPEC_PATH
    )

    test_specs = [
        make_saved_spec(v5, row)
        for _, row in test_specs_df.iterrows()
    ]

    p.connect(p.DIRECT)

    print()
    print("=" * 128)
    print("EMERGENT V6 CLOSED-LOOP TRANSITION AUGMENTATION")
    print("=" * 128)
    print(
        f"Fresh training worlds={args.train_episodes} | "
        f"train_seed={args.train_seed} | "
        f"held-out V5 test worlds={len(test_specs)}"
    )

    try:
        teaching = collect_transition_teaching(
            v5,
            v3,
            env,
            original_model,
            features,
            inv,
            args.train_episodes,
            args.train_seed,
            args.max_steps,
        )

        teaching = deduplicate_teaching(
            teaching,
            features,
        )

        teaching.to_csv(
            TEACHING_PATH,
            index=False,
        )

        # Convert teaching rows to the atomic training schema where possible.
        teaching_train = pd.DataFrame()

        if len(teaching):
            teaching_train = pd.DataFrame({
                c: (
                    teaching[c]
                    if c in teaching.columns
                    else np.nan
                )
                for c in atomic.columns
            })

            teaching_train["expert_action"] = teaching[
                "expert_action"
            ].values

        augmented = pd.concat(
            [atomic, teaching_train],
            ignore_index=True,
            sort=False,
        )

        augmented.to_csv(
            AUGMENTED_PATH,
            index=False,
        )

        transition_model, new_mapping, new_inv = train_xgb(
            augmented,
            features,
            args.train_seed,
        )

        joblib.dump(
            {
                "model": transition_model,
                "action_mapping": new_mapping,
                "features": features,
            },
            MODEL_OUT,
        )

        original_results = run_policy(
            "Original_Atomic_XGB",
            test_specs,
            v5,
            v3,
            env,
            original_model,
            features,
            inv,
            args.max_steps,
        )

        transition_results = run_policy(
            "Transition_XGB",
            test_specs,
            v5,
            v3,
            env,
            transition_model,
            features,
            new_inv,
            args.max_steps,
        )

        hybrid_results = run_policy(
            "Transition_Hybrid_XGB",
            test_specs,
            v5,
            v3,
            env,
            transition_model,
            features,
            new_inv,
            args.max_steps,
        )

    finally:
        p.disconnect()

    results = pd.concat(
        [
            original_results,
            transition_results,
            hybrid_results,
        ],
        ignore_index=True,
    )

    summary_rows = []

    for policy, d in results.groupby("policy"):
        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
            "task_success_rate": d["task_success"].mean(),
            "mean_steps": d["steps"].mean(),
            "mean_overrides": d["overrides"].mean(),
            "failures": int((d["task_success"] == 0).sum()),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    family_rows = []

    for (policy, sig), d in results.groupby(
        ["policy", "initial_emergent_failure"]
    ):
        family_rows.append({
            "policy": policy,
            "initial_emergent_failure": sig,
            "n": len(d),
            "task_success_rate": d["task_success"].mean(),
            "mean_steps": d["steps"].mean(),
            "mean_overrides": d["overrides"].mean(),
        })

    by_failure = pd.DataFrame(family_rows).sort_values(
        ["n", "initial_emergent_failure"],
        ascending=[False, True],
    )
    by_failure.to_csv(BY_FAILURE_PATH, index=False)

    failed = results[
        results["task_success"] == 0
    ].copy()
    failed.to_csv(FAILURES_PATH, index=False)

    print()
    print("=" * 128)
    print("TRANSITION TEACHING")
    print("=" * 128)
    print(f"Collected/deduplicated corrective states: {len(teaching)}")

    if len(teaching):
        print()
        print("Expert action distribution:")
        print(
            teaching["expert_action"]
            .value_counts()
            .to_string()
        )

    print()
    print("=" * 128)
    print("HELD-OUT EMERGENT V5 TEST RESULTS")
    print("=" * 128)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<23} | "
            f"success={r['task_success_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f} | "
            f"failures={int(r['failures'])} | "
            f"overrides/ep={r['mean_overrides']:.3f}"
        )

    print()
    print("Remaining failures:")

    if len(failed):
        print(
            failed[
                [
                    "policy",
                    "episode",
                    "initial_emergent_failure",
                    "final_emergent_failure",
                    "action_sequence",
                ]
            ].to_string(index=False)
        )
    else:
        print("None")

    print()
    print("Saved:")
    print(f"  {TEACHING_PATH}")
    print(f"  {AUGMENTED_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAILURE_PATH}")
    print(f"  {FAILURES_PATH}")
    print(f"  {MODEL_OUT}")


if __name__ == "__main__":
    main()
