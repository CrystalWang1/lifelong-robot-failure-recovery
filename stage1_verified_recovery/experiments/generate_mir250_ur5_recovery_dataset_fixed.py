r"""
experiments/generate_mir250_ur5_recovery_dataset.py

Generate a randomized recovery-policy dataset for the MiR250 + UR5 project.

Run from project root:
    py experiments\generate_mir250_ur5_recovery_dataset.py

Optional:
    py experiments\generate_mir250_ur5_recovery_dataset.py --rows 5000 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mir250_ur5_policy_demo import RecoveryState, rule_policy  # noqa: E402


# ---------------------------------------------------------------------
# Keep dataset thresholds explicit here so this experiment does not
# depend on internal constant names in mir250_ur5_policy_demo.py.
# These match the thresholds used in the current policy demo.
# ---------------------------------------------------------------------

BASE_XY_ERROR_THRESHOLD_M = 0.05
BASE_YAW_ERROR_THRESHOLD_DEG = 5.0
OBJECT_DISPLACEMENT_THRESHOLD_M = 0.05


SCENARIOS = [
    "NORMAL",
    "BASE_POSE_ERROR",
    "ARM_UNREACHABLE",
    "OBJECT_MOVED",
    "BASE_POSE_ERROR+OBJECT_MOVED",
    "ARM_UNREACHABLE+OBJECT_MOVED",
    "BASE_POSE_ERROR+ARM_UNREACHABLE",
]


def rand_bool(p_true: float) -> bool:
    return random.random() < p_true


def sample_base_good():
    xy = random.uniform(
        0.0,
        BASE_XY_ERROR_THRESHOLD_M * 0.8,
    )
    yaw = random.uniform(
        0.0,
        BASE_YAW_ERROR_THRESHOLD_DEG * 0.8,
    )
    return xy, yaw


def sample_base_bad():
    xy = random.uniform(
        BASE_XY_ERROR_THRESHOLD_M * 1.15,
        0.30,
    )
    yaw = random.uniform(
        BASE_YAW_ERROR_THRESHOLD_DEG * 1.15,
        25.0,
    )
    return xy, yaw


def sample_object_stable():
    return random.uniform(
        0.0,
        OBJECT_DISPLACEMENT_THRESHOLD_M * 0.8,
    )


def sample_object_moved():
    return random.uniform(
        OBJECT_DISPLACEMENT_THRESHOLD_M * 1.15,
        0.35,
    )


def sample_retry():
    return random.choices(
        population=[0, 1, 2, 3],
        weights=[0.08, 0.27, 0.45, 0.20],
        k=1,
    )[0]


def object_positions(displacement_m: float):
    expected_x = random.uniform(0.75, 1.30)
    expected_y = random.uniform(-0.30, 0.30)
    expected_z = random.uniform(0.45, 0.75)

    theta = random.uniform(-math.pi, math.pi)

    observed_x = expected_x + displacement_m * math.cos(theta)
    observed_y = expected_y + displacement_m * math.sin(theta)
    observed_z = expected_z + random.uniform(-0.02, 0.02)

    return (
        expected_x,
        expected_y,
        expected_z,
        observed_x,
        observed_y,
        observed_z,
    )


def intended_base_pose():
    return (
        random.uniform(-0.5, 1.0),
        random.uniform(-0.6, 0.6),
        random.uniform(-math.pi, math.pi),
    )


def generate_state(scenario: str) -> RecoveryState:
    base_error = "BASE_POSE_ERROR" in scenario
    arm_unreachable = "ARM_UNREACHABLE" in scenario
    moved = "OBJECT_MOVED" in scenario

    if scenario == "NORMAL":
        base_error = False
        arm_unreachable = False
        moved = False

    if base_error:
        base_xy_error_m, base_yaw_error_deg = sample_base_bad()
        base_at_pose = False
    else:
        base_xy_error_m, base_yaw_error_deg = sample_base_good()
        base_at_pose = True

    if moved:
        object_displacement_m = sample_object_moved()
        object_displaced = True
    else:
        object_displacement_m = sample_object_stable()
        object_displaced = False

    arm_reachable = not arm_unreachable
    ik_feasible = arm_reachable

    # Included for future models; the current baseline rule policy
    # does not yet act on these two variables.
    path_blocked = rand_bool(0.04)
    motion_blocked = rand_bool(0.04)

    object_detected = True
    retry_remaining = sample_retry()

    (
        expected_x,
        expected_y,
        expected_z,
        observed_x,
        observed_y,
        observed_z,
    ) = object_positions(object_displacement_m)

    intended_x, intended_y, intended_yaw = intended_base_pose()

    return RecoveryState(
        failure_id=scenario,
        base_at_pose=base_at_pose,
        base_xy_error_m=base_xy_error_m,
        base_yaw_error_deg=base_yaw_error_deg,
        path_blocked=path_blocked,
        object_detected=object_detected,
        object_displaced=object_displaced,
        object_displacement_m=object_displacement_m,
        arm_reachable=arm_reachable,
        ik_feasible=ik_feasible,
        motion_blocked=motion_blocked,
        retry_remaining=retry_remaining,
        intended_base_x=intended_x,
        intended_base_y=intended_y,
        intended_base_yaw=intended_yaw,
        expected_object_x=expected_x,
        expected_object_y=expected_y,
        expected_object_z=expected_z,
        observed_object_x=observed_x,
        observed_object_y=observed_y,
        observed_object_z=observed_z,
    )


def state_to_row(row_id: int, scenario: str, state: RecoveryState):
    decision = rule_policy(state)

    return {
        "row_id": row_id,
        "scenario": scenario,

        "base_at_pose": int(state.base_at_pose),
        "base_xy_error_m": round(state.base_xy_error_m, 6),
        "base_yaw_error_deg": round(state.base_yaw_error_deg, 6),
        "path_blocked": int(state.path_blocked),

        "object_detected": int(state.object_detected),
        "object_displaced": int(state.object_displaced),
        "object_displacement_m": round(
            state.object_displacement_m,
            6,
        ),

        "arm_reachable": int(state.arm_reachable),
        "ik_feasible": int(state.ik_feasible),
        "motion_blocked": int(state.motion_blocked),

        "retry_remaining": state.retry_remaining,

        "expected_object_x": round(state.expected_object_x, 6),
        "expected_object_y": round(state.expected_object_y, 6),
        "expected_object_z": round(state.expected_object_z, 6),

        "observed_object_x": round(state.observed_object_x, 6),
        "observed_object_y": round(state.observed_object_y, 6),
        "observed_object_z": round(state.observed_object_z, 6),

        "intended_base_x": round(state.intended_base_x, 6),
        "intended_base_y": round(state.intended_base_y, 6),
        "intended_base_yaw": round(state.intended_base_yaw, 6),

        "base_error_flag": int(not state.base_at_pose),
        "object_moved_flag": int(state.object_displaced),
        "arm_unreachable_flag": int(not state.arm_reachable),

        "recovery_action": decision.action.value,
        "label_source": "RULE_POLICY",
        "policy_reason": decision.reason,
    }


def balanced_scenario_sequence(n_rows: int):
    base = n_rows // len(SCENARIOS)
    remainder = n_rows % len(SCENARIOS)

    seq = []

    for i, scenario in enumerate(SCENARIOS):
        count = base + (1 if i < remainder else 0)
        seq.extend([scenario] * count)

    random.shuffle(seq)
    return seq


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError("No rows to write.")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows):
    action_names = [
        "CORRECT_BASE_POSE",
        "MOVE_BASE_TO_MANIPULATION_POSE",
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "CONTINUE",
        "ABORT_SAFE",
    ]

    summary = []

    for scenario in SCENARIOS:
        subset = [
            row
            for row in rows
            if row["scenario"] == scenario
        ]

        counts = Counter(
            row["recovery_action"]
            for row in subset
        )

        row = {
            "group_type": "SCENARIO",
            "group_name": scenario,
            "n_rows": len(subset),
        }

        for action in action_names:
            row[action] = counts.get(action, 0)

        summary.append(row)

    all_counts = Counter(
        row["recovery_action"]
        for row in rows
    )

    overall = {
        "group_type": "OVERALL",
        "group_name": "ALL",
        "n_rows": len(rows),
    }

    for action in action_names:
        overall[action] = all_counts.get(action, 0)

    summary.append(overall)

    return summary


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rows",
        type=int,
        default=2100,
        help="Number of rows. Default: 2100.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Random seed. Default: 2027.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.rows < len(SCENARIOS):
        raise ValueError(
            f"--rows must be at least {len(SCENARIOS)}."
        )

    random.seed(args.seed)

    scenario_sequence = balanced_scenario_sequence(args.rows)

    rows = []

    for row_id, scenario in enumerate(
        scenario_sequence,
        start=1,
    ):
        state = generate_state(scenario)

        rows.append(
            state_to_row(
                row_id,
                scenario,
                state,
            )
        )

    dataset_path = (
        DATA_DIR
        / "mir250_ur5_recovery_dataset.csv"
    )

    summary_path = (
        DATA_DIR
        / "mir250_ur5_recovery_dataset_summary.csv"
    )

    write_csv(dataset_path, rows)

    summary_rows = build_summary(rows)
    write_csv(summary_path, summary_rows)

    scenario_counts = Counter(
        row["scenario"]
        for row in rows
    )

    action_counts = Counter(
        row["recovery_action"]
        for row in rows
    )

    print()
    print("=" * 90)
    print("MiR250 + UR5 RECOVERY DATASET GENERATED")
    print("=" * 90)
    print(f"Rows: {len(rows)}")
    print(f"Seed: {args.seed}")

    print()
    print("Scenario distribution:")
    for scenario in SCENARIOS:
        print(
            f"  {scenario:<38}"
            f"{scenario_counts.get(scenario, 0):>6}"
        )

    print()
    print("Recovery-action distribution:")
    for action, count in sorted(action_counts.items()):
        pct = 100.0 * count / len(rows)
        print(
            f"  {action:<38}"
            f"{count:>6}  ({pct:5.1f}%)"
        )

    print()
    print("Saved:")
    print(f"  {dataset_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
