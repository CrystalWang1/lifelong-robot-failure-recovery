r"""
experiments/diagnose_integrated_distribution_shift_v4.py

Diagnose why the learned policies fail in integrated closed-loop V3 while ORACLE succeeds.

This script compares:
  1) sensor feature ranges in the original sensor-grounded atomic/compound data
  2) sensor feature ranges actually seen in integrated V3
  3) first-step action distributions for Distilled_XGB and Hybrid_XGB
  4) repeated-action loops
  5) disagreement with ORACLE on matched episodes

It does NOT run PyBullet and does NOT call the LLM.

Required files
--------------
data/sensor_grounded_atomic_training.csv
data/sensor_grounded_compound_test.csv
data/integrated_closed_loop_v3_steps.csv
data/integrated_closed_loop_v3_episodes.csv

Run
---
py experiments\diagnose_integrated_distribution_shift_v4.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

ATOMIC_PATH = DATA_DIR / "sensor_grounded_atomic_training.csv"
COMPOUND_PATH = DATA_DIR / "sensor_grounded_compound_test.csv"
STEPS_PATH = DATA_DIR / "integrated_closed_loop_v3_steps.csv"
EPISODES_PATH = DATA_DIR / "integrated_closed_loop_v3_episodes.csv"

FEATURE_OUT = RESULTS_DIR / "integrated_v3_feature_distribution_shift.csv"
ACTION_OUT = RESULTS_DIR / "integrated_v3_action_diagnostic.csv"
LOOP_OUT = RESULTS_DIR / "integrated_v3_repeated_action_loops.csv"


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


def qstats(s: pd.Series):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return {
            "min": np.nan, "p05": np.nan, "p50": np.nan,
            "p95": np.nan, "max": np.nan, "mean": np.nan
        }

    return {
        "min": float(s.min()),
        "p05": float(s.quantile(0.05)),
        "p50": float(s.quantile(0.50)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "mean": float(s.mean()),
    }


def oracle_from_sensor_row(row):
    """
    Same sensor-state oracle precedence used in integrated V3.
    """
    if (
        int(row["object_detected"]) == 0
        or float(row["perception_confidence"]) < 0.65
        or int(row["movement_known"]) == 0
    ):
        return "SEARCH_AND_REOBSERVE"

    if int(row["lidar_est_traversable"]) == 0:
        return "REPLAN_BASE_PATH"

    if float(row["physical_base_error_m"]) >= 0.06:
        return "CORRECT_BASE_POSE"

    if (
        int(row["shift_measurement_available"]) == 1
        and float(row["estimated_shift_m_filled"]) >= 0.06
    ):
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if int(row["ik_failed"]) == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def main():
    for path in [ATOMIC_PATH, COMPOUND_PATH, STEPS_PATH, EPISODES_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file:\n  {path}")

    atomic = pd.read_csv(ATOMIC_PATH)
    compound = pd.read_csv(COMPOUND_PATH)
    steps = pd.read_csv(STEPS_PATH)
    episodes = pd.read_csv(EPISODES_PATH)

    train = pd.concat(
        [
            atomic.assign(source="atomic_train"),
            compound.assign(source="compound_original"),
        ],
        ignore_index=True,
        sort=False,
    )

    integrated = steps[
        steps["policy"].isin(["Distilled_XGB", "Hybrid_XGB"])
    ].copy()

    # ------------------------------------------------------------------
    # Feature distribution shift
    # ------------------------------------------------------------------
    rows = []

    for feature in FEATURES:
        train_stats = qstats(train[feature])
        int_stats = qstats(integrated[feature])

        train_min = train_stats["min"]
        train_max = train_stats["max"]

        vals = pd.to_numeric(integrated[feature], errors="coerce")
        outside = (
            (vals < train_min) | (vals > train_max)
        ).mean()

        row = {
            "feature": feature,
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"integrated_{k}": v for k, v in int_stats.items()},
            "integrated_fraction_outside_train_minmax": float(outside),
        }

        rows.append(row)

    feature_df = pd.DataFrame(rows)
    feature_df.to_csv(FEATURE_OUT, index=False)

    # ------------------------------------------------------------------
    # First-step action diagnostic
    # ------------------------------------------------------------------
    first = (
        integrated
        .sort_values(["policy", "episode", "step"])
        .groupby(["policy", "episode"], as_index=False)
        .first()
    )

    first["sensor_oracle_action"] = first.apply(
        oracle_from_sensor_row,
        axis=1,
    )

    first["matches_sensor_oracle"] = (
        first["executed_action"] == first["sensor_oracle_action"]
    ).astype(int)

    action_rows = []

    for policy, d in first.groupby("policy"):
        counts = d["executed_action"].value_counts()

        for action, n in counts.items():
            action_rows.append({
                "policy": policy,
                "action": action,
                "count": int(n),
                "fraction": float(n / len(d)),
                "first_step_oracle_match_rate_for_action": float(
                    d.loc[
                        d["executed_action"] == action,
                        "matches_sensor_oracle"
                    ].mean()
                ),
            })

    action_df = pd.DataFrame(action_rows)
    action_df.to_csv(ACTION_OUT, index=False)

    # ------------------------------------------------------------------
    # Repeated-action loops
    # ------------------------------------------------------------------
    loop_rows = []

    for (policy, episode), d in integrated.groupby(["policy", "episode"]):
        d = d.sort_values("step")

        actions = d["executed_action"].astype(str).tolist()
        unique_actions = len(set(actions))

        if len(actions) >= 2:
            most_common_action = pd.Series(actions).value_counts().idxmax()
            most_common_fraction = (
                pd.Series(actions).value_counts().max() / len(actions)
            )
        else:
            most_common_action = actions[0] if actions else ""
            most_common_fraction = 1.0 if actions else np.nan

        repeated_loop = int(
            len(actions) >= 4
            and most_common_fraction >= 0.75
        )

        loop_rows.append({
            "policy": policy,
            "episode": episode,
            "n_steps": len(actions),
            "n_unique_actions": unique_actions,
            "most_common_action": most_common_action,
            "most_common_fraction": most_common_fraction,
            "repeated_action_loop": repeated_loop,
            "action_sequence": " -> ".join(actions),
        })

    loop_df = pd.DataFrame(loop_rows)
    loop_df.to_csv(LOOP_OUT, index=False)

    # ------------------------------------------------------------------
    # Print concise diagnosis
    # ------------------------------------------------------------------
    print()
    print("=" * 122)
    print("INTEGRATED V3 DISTRIBUTION-SHIFT / ACTION DIAGNOSTIC")
    print("=" * 122)

    print("\nFEATURES WITH LARGEST OUT-OF-RANGE RATE:")
    show = feature_df.sort_values(
        "integrated_fraction_outside_train_minmax",
        ascending=False,
    ).head(13)

    print(
        show[
            [
                "feature",
                "train_p05",
                "train_p50",
                "train_p95",
                "integrated_p05",
                "integrated_p50",
                "integrated_p95",
                "integrated_fraction_outside_train_minmax",
            ]
        ].to_string(index=False)
    )

    print("\nFIRST-STEP EXECUTED ACTION DISTRIBUTION:")
    print(action_df.to_string(index=False))

    print("\nFIRST-STEP ORACLE MATCH:")
    print(
        first.groupby("policy")["matches_sensor_oracle"]
        .agg(["mean", "sum", "count"])
        .to_string()
    )

    print("\nREPEATED-ACTION LOOPS:")
    print(
        loop_df.groupby("policy")["repeated_action_loop"]
        .agg(["mean", "sum", "count"])
        .to_string()
    )

    print("\nMOST COMMON LOOP ACTIONS:")
    loops = loop_df[loop_df["repeated_action_loop"] == 1]

    if len(loops):
        print(
            loops.groupby(
                ["policy", "most_common_action"]
            ).size().sort_values(
                ascending=False
            ).head(20).to_string()
        )
    else:
        print("None")

    print()
    print("Saved:")
    print(f"  {FEATURE_OUT}")
    print(f"  {ACTION_OUT}")
    print(f"  {LOOP_OUT}")


if __name__ == "__main__":
    main()
