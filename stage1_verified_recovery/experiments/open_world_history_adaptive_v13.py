r"""
experiments/open_world_history_adaptive_v13.py

V13: History-aware adaptive XGBoost for learned open-world failures.

Purpose
-------
V12 solved the routing problem: familiar states go to Core XGB and learned
open-world states go to the Adaptive XGB with ~100% routing accuracy.

The main remaining weakness was REPEATED_NO_PROGRESS because the current
adaptive model sees almost entirely static sensor features. V13 gives the
adaptive expert explicit temporal/history features and trains it from the
validated LLM demonstrations retained in V8.

IMPORTANT:
- The stable Core XGB is NOT modified.
- The V12 router is NOT modified.
- Only the Adaptive XGB is retrained.
- Existing validated LLM demonstrations remain the supervision source.
- History variants are data augmentation around those validated demonstrations,
  not new oracle labels.

Extended adaptive features
--------------------------
no_progress_count
same_action_count
last_action_changed_state
state_change_magnitude
repeated_no_progress_flag

Training
--------
Base V6 transition data:
    history = normal/default values

Validated V8 LLM examples:
    retain the LLM-validated action
    create multiple history variants around each example
    REPEATED_NO_PROGRESS examples receive explicit repeated/no-change history

Evaluation
----------
200 NEW learned-open-world states by default:
- LIDAR_DEGRADED
- RGBD_DEGRADED
- SENSOR_CONTRADICTION
- REPEATED_NO_PROGRESS

Compare:
1) Current Adaptive_XGB (V9)
2) History_Adaptive_XGB (V13)

No LLM calls are made during testing.

Run
---
py experiments\open_world_history_adaptive_v13.py --novel-per-type 50 --augment-per-demo 12 --teaching-weight 6 --seed 14027

Outputs
-------
models/open_world_v13_history_adaptive_xgb.joblib
data/open_world_v13_history_training.csv
data/open_world_v13_novel_test.csv
results/open_world_v13_summary.csv
results/open_world_v13_by_type.csv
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


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V8_PATH = EXP / "open_world_selective_llm_pilot_v8.py"
BASE_TRAIN_PATH = DATA / "emergent_v6_augmented_training.csv"
TEACH_PATH = DATA / "open_world_v8_validated_llm_teaching.csv"
CURRENT_ADAPTIVE_PATH = MOD / "open_world_v9_transfer_xgb.joblib"

MODEL_OUT = MOD / "open_world_v13_history_adaptive_xgb.joblib"
TRAIN_OUT = DATA / "open_world_v13_history_training.csv"
TEST_OUT = DATA / "open_world_v13_novel_test.csv"
SUMMARY_OUT = RES / "open_world_v13_summary.csv"
BY_TYPE_OUT = RES / "open_world_v13_by_type.csv"

HISTORY_FEATURES = [
    "no_progress_count",
    "same_action_count",
    "last_action_changed_state",
    "state_change_magnitude",
    "repeated_no_progress_flag",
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
    ap.add_argument("--novel-per-type", type=int, default=50)
    ap.add_argument("--augment-per-demo", type=int, default=12)
    ap.add_argument("--teaching-weight", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=14027)
    return ap.parse_args()


def load_current_adaptive():
    b = joblib.load(CURRENT_ADAPTIVE_PATH)
    return (
        b["model"],
        list(b["features"]),
        {int(v): k for k, v in b["action_mapping"].items()},
    )


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    return inv[int(model.predict(X)[0])]


def add_normal_history(row, rng=None):
    x = dict(row)
    if rng is None:
        x["no_progress_count"] = 0.0
        x["same_action_count"] = 0.0
        x["last_action_changed_state"] = 1.0
        x["state_change_magnitude"] = 0.10
        x["repeated_no_progress_flag"] = 0.0
    else:
        x["no_progress_count"] = float(rng.integers(0, 2))
        x["same_action_count"] = float(rng.integers(0, 2))
        x["last_action_changed_state"] = 1.0
        x["state_change_magnitude"] = float(rng.uniform(0.03, 0.18))
        x["repeated_no_progress_flag"] = 0.0
    return x


def augment_validated_teaching(
    teaching,
    policy_features,
    augment_per_demo,
    seed,
):
    rng = np.random.default_rng(seed)
    rows = []

    for _, demo in teaching.iterrows():
        novel_type = str(demo["novel_type"])
        action = str(demo["validated_action"])

        for j in range(augment_per_demo):
            x = {f: demo[f] for f in policy_features}

            # Small sensor jitter prevents exact-row memorization while
            # preserving the validated failure neighborhood.
            for f in policy_features:
                try:
                    val = float(x[f])
                except Exception:
                    continue

                if f in {
                    "object_detected",
                    "movement_known",
                    "shift_measurement_available",
                    "lidar_est_traversable",
                    "ik_failed",
                }:
                    continue

                scale = max(abs(val) * 0.015, 0.002)
                x[f] = float(val + rng.normal(0.0, scale))

            if novel_type == "REPEATED_NO_PROGRESS":
                n = int(rng.integers(2, 7))
                x["no_progress_count"] = float(n)
                x["same_action_count"] = float(n)
                x["last_action_changed_state"] = 0.0
                x["state_change_magnitude"] = float(rng.uniform(0.0, 0.01))
                x["repeated_no_progress_flag"] = 1.0
            else:
                x["no_progress_count"] = float(rng.integers(0, 2))
                x["same_action_count"] = float(rng.integers(0, 2))
                x["last_action_changed_state"] = 1.0
                x["state_change_magnitude"] = float(rng.uniform(0.03, 0.18))
                x["repeated_no_progress_flag"] = 0.0

            x["expert_action"] = action
            x["source"] = "VALIDATED_LLM_AUGMENT"
            x["novel_type"] = novel_type
            rows.append(x)

    return pd.DataFrame(rows)


def train_history_adaptive(
    base,
    augmented,
    features,
    actions,
    teaching_weight,
    seed,
):
    mapping = {a: i for i, a in enumerate(actions)}
    inv = {i: a for a, i in mapping.items()}

    train = pd.concat(
        [
            base[features + ["expert_action", "source", "novel_type"]],
            augmented[features + ["expert_action", "source", "novel_type"]],
        ],
        ignore_index=True,
    )

    X = train[features].astype(float)
    y = np.array(
        [mapping[a] for a in train["expert_action"].astype(str)],
        dtype=int,
    )

    weights = np.where(
        train["source"].to_numpy() == "VALIDATED_LLM_AUGMENT",
        float(teaching_weight),
        1.0,
    )

    model = XGBClassifier(
        n_estimators=320,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.90,
        colsample_bytree=0.90,
        objective="multi:softprob",
        num_class=len(actions),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
    )

    model.fit(
        X,
        y,
        sample_weight=weights,
    )

    return model, mapping, inv, train


def add_test_history(state, novel_type, rng):
    s = dict(state)

    if novel_type == "REPEATED_NO_PROGRESS":
        n = int(s.get("no_progress_count", rng.integers(2, 6)))
        n = max(2, n)
        s["no_progress_count"] = float(n)
        s["same_action_count"] = float(n)
        s["last_action_changed_state"] = 0.0
        s["state_change_magnitude"] = float(rng.uniform(0.0, 0.01))
        s["repeated_no_progress_flag"] = 1.0
    else:
        s["no_progress_count"] = float(s.get("no_progress_count", 0))
        s["same_action_count"] = float(rng.integers(0, 2))
        s["last_action_changed_state"] = float(
            s.get("last_action_changed_state", 1)
        )
        s["state_change_magnitude"] = float(rng.uniform(0.03, 0.18))
        s["repeated_no_progress_flag"] = 0.0

    return s


def main():
    args = parse_args()

    for path in [
        V8_PATH,
        BASE_TRAIN_PATH,
        TEACH_PATH,
        CURRENT_ADAPTIVE_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file:\n  {path}")

    v8 = load_module(V8_PATH, "v13_v8")
    v5 = load_module(v8.V5_PATH, "v13_v5")
    v3 = load_module(v5.V3_PATH, "v13_v3")
    env = load_module(v3.ENV_PATH, "v13_env")

    current_model, policy_features, current_inv = load_current_adaptive()

    teaching = pd.read_csv(TEACH_PATH)
    teaching = teaching[
        teaching["case_type"] == "OPEN_WORLD"
    ].copy()

    if len(teaching) == 0:
        raise RuntimeError("No validated OPEN_WORLD LLM demonstrations found.")

    rng = np.random.default_rng(args.seed)

    # Existing transition training with normal history defaults.
    raw_base = pd.read_csv(BASE_TRAIN_PATH)
    base_rows = []

    for _, row in raw_base.iterrows():
        x = {f: row[f] for f in policy_features}
        x = add_normal_history(x, rng=None)
        x["expert_action"] = row["expert_action"]
        x["source"] = "CORE_TRANSITION"
        x["novel_type"] = ""
        base_rows.append(x)

    base = pd.DataFrame(base_rows)

    augmented = augment_validated_teaching(
        teaching,
        policy_features,
        args.augment_per_demo,
        args.seed + 1,
    )

    extended_features = policy_features + HISTORY_FEATURES

    model, mapping, inv, train = train_history_adaptive(
        base,
        augmented,
        extended_features,
        v8.ACTIONS,
        args.teaching_weight,
        args.seed,
    )

    train.to_csv(TRAIN_OUT, index=False)

    joblib.dump(
        {
            "model": model,
            "features": extended_features,
            "policy_features": policy_features,
            "history_features": HISTORY_FEATURES,
            "action_mapping": mapping,
            "n_validated_llm_demos": len(teaching),
            "augment_per_demo": args.augment_per_demo,
            "teaching_weight": args.teaching_weight,
        },
        MODEL_OUT,
    )

    # ------------------------------------------------------------
    # Fresh held-out learned-open-world evaluation
    # ------------------------------------------------------------
    total = args.novel_per_type * len(v8.NOVEL_TYPES)
    specs = v5.sample_specs(
        max(total * 2, total + 100),
        args.seed + 1000,
    )

    base_states = []

    p.connect(p.DIRECT)
    try:
        for spec in specs:
            world, _ = v5.build_randomized_world(v3, env, spec)
            s = dict(v3.sense(env, world))
            s["oracle_action"] = v5.oracle_action(s)
            s["object_detected"] = int(s["object_detected"])
            s["movement_known"] = int(s["movement_known"])
            s["lidar_est_traversable"] = int(s["lidar_est_traversable"])
            base_states.append(s)
            if len(base_states) >= total:
                break
    finally:
        p.disconnect()

    test_rows = []
    k = 0

    for novel_type in v8.NOVEL_TYPES:
        for _ in range(args.novel_per_type):
            s, expected, admissible = v8.make_novel_state(
                base_states[k],
                novel_type,
                rng,
            )
            k += 1

            s = add_test_history(
                s,
                novel_type,
                rng,
            )

            allowed = set(admissible)

            current_action = predict(
                current_model,
                policy_features,
                current_inv,
                s,
            )

            history_action = predict(
                model,
                extended_features,
                inv,
                s,
            )

            test_rows.append({
                **s,
                "case_type": "LEARNED_OPEN_WORLD",
                "novel_type": novel_type,
                "expected_action": expected,
                "admissible_actions": "|".join(sorted(allowed)),
                "Current_Adaptive_action": current_action,
                "Current_Adaptive_admissible": int(
                    current_action in allowed
                ),
                "History_Adaptive_action": history_action,
                "History_Adaptive_admissible": int(
                    history_action in allowed
                ),
            })

    test = pd.DataFrame(test_rows).sample(
        frac=1.0,
        random_state=args.seed,
    ).reset_index(drop=True)

    test.to_csv(TEST_OUT, index=False)

    summary = pd.DataFrame([
        {
            "policy": "Current_Adaptive_XGB",
            "n": len(test),
            "open_world_admissible": test[
                "Current_Adaptive_admissible"
            ].mean(),
        },
        {
            "policy": "History_Adaptive_XGB",
            "n": len(test),
            "open_world_admissible": test[
                "History_Adaptive_admissible"
            ].mean(),
        },
    ])

    summary.to_csv(SUMMARY_OUT, index=False)

    by_rows = []

    for novel_type, d in test.groupby("novel_type"):
        by_rows.append({
            "novel_type": novel_type,
            "n": len(d),
            "Current_Adaptive_admissible": d[
                "Current_Adaptive_admissible"
            ].mean(),
            "History_Adaptive_admissible": d[
                "History_Adaptive_admissible"
            ].mean(),
        })

    by_type = pd.DataFrame(by_rows)
    by_type.to_csv(BY_TYPE_OUT, index=False)

    print()
    print("=" * 132)
    print("OPEN-WORLD V13: HISTORY-AWARE ADAPTIVE XGB")
    print("=" * 132)
    print(f"Validated LLM demonstrations: {len(teaching)}")
    print(
        f"Augmented LLM training rows: {len(augmented)} "
        f"({args.augment_per_demo} per validated demo)"
    )
    print(f"Core transition rows retained: {len(base)}")
    print(f"Teaching weight: {args.teaching_weight:.1f}")

    print()
    print("HELD-OUT LEARNED OPEN-WORLD — NO LLM CALLS")
    print("-" * 132)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<24} | "
            f"admissible={r['open_world_admissible']*100:6.2f}% | "
            f"n={int(r['n'])}"
        )

    print()
    print("BY TYPE")
    print("-" * 132)
    print(by_type.to_string(index=False))

    repeated = by_type[
        by_type["novel_type"] == "REPEATED_NO_PROGRESS"
    ]

    if len(repeated):
        r = repeated.iloc[0]
        gain = (
            r["History_Adaptive_admissible"]
            - r["Current_Adaptive_admissible"]
        ) * 100
        print()
        print(
            "REPEATED_NO_PROGRESS gain from temporal features: "
            f"{gain:+.2f} percentage points"
        )

    overall_gain = (
        summary.loc[
            summary["policy"] == "History_Adaptive_XGB",
            "open_world_admissible",
        ].iloc[0]
        - summary.loc[
            summary["policy"] == "Current_Adaptive_XGB",
            "open_world_admissible",
        ].iloc[0]
    ) * 100

    print(
        f"Overall open-world gain: {overall_gain:+.2f} percentage points"
    )

    print()
    print("Saved:")
    print(f"  {MODEL_OUT}")
    print(f"  {TRAIN_OUT}")
    print(f"  {TEST_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")


if __name__ == "__main__":
    main()
