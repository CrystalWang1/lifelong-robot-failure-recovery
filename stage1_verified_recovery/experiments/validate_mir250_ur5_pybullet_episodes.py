r"""
experiments/validate_mir250_ur5_pybullet_episodes.py

Headless PyBullet validation of the current MiR250 + UR5 recovery policy.

Why this script exists
----------------------
The large CSV generator creates symbolic states very quickly. This script
actually executes recovery actions in PyBullet and verifies whether they work.

It uses PyBullet DIRECT mode (no GUI), so hundreds of episodes can run much
faster than an animated demo.

Validated scenarios
-------------------
- BASE_POSE_ERROR
- ARM_UNREACHABLE
- OBJECT_MOVED

Outputs
-------
data/mir250_ur5_pybullet_validation.csv
data/mir250_ur5_pybullet_validation_summary.csv

Recommended first run:
    py experiments\validate_mir250_ur5_pybullet_episodes.py --episodes 60 --seed 42

Larger run after the pilot succeeds:
    py experiments\validate_mir250_ur5_pybullet_episodes.py --episodes 300 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pybullet as p
import pybullet_data


# ---------------------------------------------------------------------
# Paths / imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
UR5_PROXY = MODELS_DIR / "generated" / "ur5_proxy.urdf"

DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mir250_ur5_policy_demo import RecoveryState, rule_policy  # noqa: E402


# ---------------------------------------------------------------------
# Simulation constants
# ---------------------------------------------------------------------

SIM_DT = 1.0 / 240.0

MIR_LENGTH = 0.80
MIR_WIDTH = 0.58
MIR_HEIGHT = 0.30
UR5_MOUNT_Z = MIR_HEIGHT + 0.02

UR5_HOME = [0.0, -1.10, 1.55, -0.45, 1.20, 0.0]

MAX_ARM_REACH_M = 0.85
BASE_XY_ERROR_THRESHOLD_M = 0.05
BASE_YAW_ERROR_THRESHOLD_DEG = 5.0
OBJECT_DISPLACEMENT_THRESHOLD_M = 0.05
EE_SUCCESS_THRESHOLD_M = 0.05

SCENARIOS = [
    "BASE_POSE_ERROR",
    "ARM_UNREACHABLE",
    "OBJECT_MOVED",
]


# ---------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------

def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(quat):
    return p.getEulerFromQuaternion(quat)[2]


def movable_joints(robot_id):
    joints = []
    for j in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, j)
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            joints.append(j)
    return joints[:6]


def create_mir250_proxy(x, y, yaw):
    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[
            MIR_LENGTH / 2,
            MIR_WIDTH / 2,
            MIR_HEIGHT / 2,
        ],
    )

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[
            MIR_LENGTH / 2,
            MIR_WIDTH / 2,
            MIR_HEIGHT / 2,
        ],
        rgbaColor=[0.18, 0.22, 0.28, 1.0],
    )

    return p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=[x, y, MIR_HEIGHT / 2],
        baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]),
    )


def load_ur5(x, y, yaw):
    return p.loadURDF(
        str(UR5_PROXY),
        basePosition=[x, y, UR5_MOUNT_Z],
        baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )


def set_mobile_pose(mir_id, ur5_id, x, y, yaw):
    quat = p.getQuaternionFromEuler([0, 0, yaw])

    p.resetBasePositionAndOrientation(
        mir_id,
        [x, y, MIR_HEIGHT / 2],
        quat,
    )

    p.resetBasePositionAndOrientation(
        ur5_id,
        [x, y, UR5_MOUNT_Z],
        quat,
    )


def current_base_pose(mir_id):
    pos, quat = p.getBasePositionAndOrientation(mir_id)
    return [pos[0], pos[1], yaw_from_quaternion(quat)]


def base_pose_errors(actual, expected):
    xy_error = math.dist(actual[:2], expected[:2])
    yaw_error_deg = math.degrees(
        abs(normalize_angle(actual[2] - expected[2]))
    )
    return xy_error, yaw_error_deg


def interpolate_mobile_pose(
    mir_id,
    ur5_id,
    start_pose,
    goal_pose,
    steps=120,
):
    for step in range(steps):
        alpha = (step + 1) / steps

        x = start_pose[0] + alpha * (goal_pose[0] - start_pose[0])
        y = start_pose[1] + alpha * (goal_pose[1] - start_pose[1])
        yaw = start_pose[2] + alpha * (goal_pose[2] - start_pose[2])

        set_mobile_pose(mir_id, ur5_id, x, y, yaw)
        p.stepSimulation()


def reset_arm_home(ur5_id):
    joints = movable_joints(ur5_id)

    for j, q in zip(joints, UR5_HOME):
        p.resetJointState(ur5_id, j, q)

    for _ in range(10):
        p.stepSimulation()


def execute_arm_target(ur5_id, target_world):
    joints = movable_joints(ur5_id)
    ee_link = p.getNumJoints(ur5_id) - 1

    solution = p.calculateInverseKinematics(
        ur5_id,
        ee_link,
        target_world,
        maxNumIterations=300,
        residualThreshold=1e-5,
    )

    q_targets = list(solution[:6])

    # Headless validation: reset joint states directly to the IK result,
    # then let PyBullet update forward kinematics.
    for j, q in zip(joints, q_targets):
        p.resetJointState(ur5_id, j, q)

    for _ in range(10):
        p.stepSimulation()

    ee_pos = p.getLinkState(
        ur5_id,
        ee_link,
        computeForwardKinematics=True,
    )[4]

    error = math.dist(
        list(ee_pos),
        target_world,
    )

    return error, list(ee_pos)


def target_distance_from_arm_base(ur5_id, target):
    pos, _ = p.getBasePositionAndOrientation(ur5_id)
    return math.dist(
        [pos[0], pos[1], pos[2]],
        target,
    )


def compute_recovery_base_pose(current_base, target, desired_distance=0.55):
    bx, by, _ = current_base
    tx, ty, _ = target

    dx = tx - bx
    dy = ty - by
    planar = math.hypot(dx, dy)

    if planar < 1e-8:
        return [bx, by, 0.0]

    ux = dx / planar
    uy = dy / planar

    new_x = tx - ux * desired_distance
    new_y = ty - uy * desired_distance
    new_yaw = math.atan2(
        ty - new_y,
        tx - new_x,
    )

    return [new_x, new_y, new_yaw]


def rotate_local_to_world(base_pose, local_xyz):
    bx, by, yaw = base_pose
    lx, ly, lz = local_xyz

    c = math.cos(yaw)
    s = math.sin(yaw)

    wx = bx + c * lx - s * ly
    wy = by + s * lx + c * ly
    wz = lz

    return [wx, wy, wz]


# ---------------------------------------------------------------------
# World creation
# ---------------------------------------------------------------------

def reset_world(base_pose):
    p.resetSimulation()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(SIM_DT)
    p.loadURDF("plane.urdf")

    mir_id = create_mir250_proxy(*base_pose)
    ur5_id = load_ur5(*base_pose)

    reset_arm_home(ur5_id)

    return mir_id, ur5_id


# ---------------------------------------------------------------------
# Scenario generators + execution
# ---------------------------------------------------------------------

def run_base_pose_error(episode_id):
    intended = [
        random.uniform(0.25, 0.75),
        random.uniform(-0.35, 0.35),
        random.uniform(-0.70, 0.70),
    ]

    mir_id, ur5_id = reset_world(intended)

    injected = [
        intended[0] + random.choice([-1, 1]) * random.uniform(0.07, 0.20),
        intended[1] + random.choice([-1, 1]) * random.uniform(0.07, 0.20),
        intended[2] + random.choice([-1, 1]) * math.radians(
            random.uniform(7.0, 20.0)
        ),
    ]

    set_mobile_pose(mir_id, ur5_id, *injected)

    before_xy, before_yaw = base_pose_errors(
        current_base_pose(mir_id),
        intended,
    )

    state = RecoveryState(
        failure_id="BASE_POSE_ERROR",
        base_at_pose=False,
        base_xy_error_m=before_xy,
        base_yaw_error_deg=before_yaw,
        path_blocked=False,
        object_detected=True,
        object_displaced=False,
        object_displacement_m=0.0,
        arm_reachable=True,
        ik_feasible=True,
        motion_blocked=False,
        retry_remaining=2,
        intended_base_x=intended[0],
        intended_base_y=intended[1],
        intended_base_yaw=intended[2],
    )

    t0 = time.perf_counter()
    decision = rule_policy(state)
    decision_ms = (time.perf_counter() - t0) * 1000.0

    execution_start = time.perf_counter()

    if decision.action.value == "CORRECT_BASE_POSE":
        interpolate_mobile_pose(
            mir_id,
            ur5_id,
            current_base_pose(mir_id),
            intended,
        )

    actual = current_base_pose(mir_id)
    after_xy, after_yaw = base_pose_errors(actual, intended)

    success = (
        decision.action.value == "CORRECT_BASE_POSE"
        and after_xy <= BASE_XY_ERROR_THRESHOLD_M
        and after_yaw <= BASE_YAW_ERROR_THRESHOLD_DEG
    )

    execution_ms = (time.perf_counter() - execution_start) * 1000.0

    return {
        "episode_id": episode_id,
        "scenario": "BASE_POSE_ERROR",
        "policy_action": decision.action.value,
        "success": int(success),
        "decision_latency_ms": decision_ms,
        "execution_latency_ms": execution_ms,
        "base_xy_error_before_m": before_xy,
        "base_yaw_error_before_deg": before_yaw,
        "base_xy_error_after_m": after_xy,
        "base_yaw_error_after_deg": after_yaw,
        "object_displacement_m": 0.0,
        "target_distance_before_m": "",
        "target_distance_after_m": "",
        "ee_error_m": "",
    }


def run_arm_unreachable(episode_id):
    base_pose = [
        random.uniform(-0.15, 0.35),
        random.uniform(-0.25, 0.25),
        random.uniform(-0.50, 0.50),
    ]

    mir_id, ur5_id = reset_world(base_pose)

    # Deliberately outside current reach.
    distance_xy = random.uniform(1.05, 1.35)
    theta = random.uniform(-0.65, 0.65)

    target = [
        base_pose[0] + distance_xy * math.cos(theta),
        base_pose[1] + distance_xy * math.sin(theta),
        random.uniform(0.52, 0.70),
    ]

    before_distance = target_distance_from_arm_base(
        ur5_id,
        target,
    )

    state = RecoveryState(
        failure_id="ARM_UNREACHABLE",
        base_at_pose=True,
        base_xy_error_m=0.0,
        base_yaw_error_deg=0.0,
        path_blocked=False,
        object_detected=True,
        object_displaced=False,
        object_displacement_m=0.0,
        arm_reachable=False,
        ik_feasible=False,
        motion_blocked=False,
        retry_remaining=2,
        observed_object_x=target[0],
        observed_object_y=target[1],
        observed_object_z=target[2],
    )

    t0 = time.perf_counter()
    decision = rule_policy(state)
    decision_ms = (time.perf_counter() - t0) * 1000.0

    execution_start = time.perf_counter()

    after_distance = before_distance
    ee_error = float("nan")

    if decision.action.value == "MOVE_BASE_TO_MANIPULATION_POSE":
        recovery_pose = compute_recovery_base_pose(
            current_base_pose(mir_id),
            target,
            desired_distance=0.55,
        )

        interpolate_mobile_pose(
            mir_id,
            ur5_id,
            current_base_pose(mir_id),
            recovery_pose,
        )

        after_distance = target_distance_from_arm_base(
            ur5_id,
            target,
        )

        if after_distance <= MAX_ARM_REACH_M:
            ee_error, _ = execute_arm_target(
                ur5_id,
                target,
            )

    success = (
        decision.action.value == "MOVE_BASE_TO_MANIPULATION_POSE"
        and after_distance <= MAX_ARM_REACH_M
        and not math.isnan(ee_error)
        and ee_error <= EE_SUCCESS_THRESHOLD_M
    )

    execution_ms = (time.perf_counter() - execution_start) * 1000.0

    return {
        "episode_id": episode_id,
        "scenario": "ARM_UNREACHABLE",
        "policy_action": decision.action.value,
        "success": int(success),
        "decision_latency_ms": decision_ms,
        "execution_latency_ms": execution_ms,
        "base_xy_error_before_m": 0.0,
        "base_yaw_error_before_deg": 0.0,
        "base_xy_error_after_m": 0.0,
        "base_yaw_error_after_deg": 0.0,
        "object_displacement_m": 0.0,
        "target_distance_before_m": before_distance,
        "target_distance_after_m": after_distance,
        "ee_error_m": "" if math.isnan(ee_error) else ee_error,
    }


def run_object_moved(episode_id):
    base_pose = [
        random.uniform(0.25, 0.65),
        random.uniform(-0.30, 0.20),
        random.uniform(-0.45, 0.45),
    ]

    mir_id, ur5_id = reset_world(base_pose)

    # Start with a reachable object location in the robot's local frame.
    expected = rotate_local_to_world(
        base_pose,
        [
            random.uniform(0.42, 0.56),
            random.uniform(-0.12, 0.12),
            random.uniform(0.52, 0.68),
        ],
    )

    # First execute the original plan.
    initial_ee_error, _ = execute_arm_target(
        ur5_id,
        expected,
    )

    # Then move the object while keeping it likely reachable.
    displacement = random.uniform(
        OBJECT_DISPLACEMENT_THRESHOLD_M * 1.25,
        0.20,
    )
    theta = random.uniform(-math.pi, math.pi)

    observed = [
        expected[0] + displacement * math.cos(theta),
        expected[1] + displacement * math.sin(theta),
        expected[2] + random.uniform(-0.015, 0.015),
    ]

    actual_displacement = math.dist(
        expected,
        observed,
    )

    reachable = (
        target_distance_from_arm_base(ur5_id, observed)
        <= MAX_ARM_REACH_M
    )

    state = RecoveryState(
        failure_id="OBJECT_MOVED",
        base_at_pose=True,
        base_xy_error_m=0.0,
        base_yaw_error_deg=0.0,
        path_blocked=False,
        object_detected=True,
        object_displaced=True,
        object_displacement_m=actual_displacement,
        arm_reachable=reachable,
        ik_feasible=reachable,
        motion_blocked=False,
        retry_remaining=2,
        expected_object_x=expected[0],
        expected_object_y=expected[1],
        expected_object_z=expected[2],
        observed_object_x=observed[0],
        observed_object_y=observed[1],
        observed_object_z=observed[2],
    )

    t0 = time.perf_counter()
    decision = rule_policy(state)
    decision_ms = (time.perf_counter() - t0) * 1000.0

    execution_start = time.perf_counter()

    ee_error = float("nan")

    if decision.action.value == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        ee_error, _ = execute_arm_target(
            ur5_id,
            observed,
        )

    success = (
        initial_ee_error <= EE_SUCCESS_THRESHOLD_M
        and reachable
        and decision.action.value == "REPLAN_ARM_TO_OBSERVED_OBJECT"
        and not math.isnan(ee_error)
        and ee_error <= EE_SUCCESS_THRESHOLD_M
    )

    execution_ms = (time.perf_counter() - execution_start) * 1000.0

    return {
        "episode_id": episode_id,
        "scenario": "OBJECT_MOVED",
        "policy_action": decision.action.value,
        "success": int(success),
        "decision_latency_ms": decision_ms,
        "execution_latency_ms": execution_ms,
        "base_xy_error_before_m": 0.0,
        "base_yaw_error_before_deg": 0.0,
        "base_xy_error_after_m": 0.0,
        "base_yaw_error_after_deg": 0.0,
        "object_displacement_m": actual_displacement,
        "target_distance_before_m": "",
        "target_distance_after_m": "",
        "ee_error_m": "" if math.isnan(ee_error) else ee_error,
    }


# ---------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["scenario"]].append(row)

    summary_rows = []

    for scenario in SCENARIOS:
        subset = grouped[scenario]
        successes = sum(r["success"] for r in subset)

        mean_decision = (
            sum(r["decision_latency_ms"] for r in subset)
            / len(subset)
        )

        mean_execution = (
            sum(r["execution_latency_ms"] for r in subset)
            / len(subset)
        )

        summary_rows.append({
            "scenario": scenario,
            "episodes": len(subset),
            "successes": successes,
            "success_rate": successes / len(subset),
            "mean_decision_latency_ms": mean_decision,
            "mean_execution_latency_ms": mean_execution,
        })

    overall_successes = sum(r["success"] for r in rows)

    summary_rows.append({
        "scenario": "OVERALL",
        "episodes": len(rows),
        "successes": overall_successes,
        "success_rate": overall_successes / len(rows),
        "mean_decision_latency_ms": (
            sum(r["decision_latency_ms"] for r in rows)
            / len(rows)
        ),
        "mean_execution_latency_ms": (
            sum(r["execution_latency_ms"] for r in rows)
            / len(rows)
        ),
    })

    write_csv(path, summary_rows)
    return summary_rows


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=60,
        help="Total episodes. Default: 60.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not UR5_PROXY.exists():
        raise FileNotFoundError(
            f"UR5 proxy not found: {UR5_PROXY}\n"
            "Run: py src\\test_ur5.py"
        )

    if args.episodes < len(SCENARIOS):
        raise ValueError(
            f"--episodes must be at least {len(SCENARIOS)}."
        )

    random.seed(args.seed)

    client = p.connect(p.DIRECT)

    if client < 0:
        raise RuntimeError("Could not start PyBullet DIRECT mode.")

    runners = {
        "BASE_POSE_ERROR": run_base_pose_error,
        "ARM_UNREACHABLE": run_arm_unreachable,
        "OBJECT_MOVED": run_object_moved,
    }

    # Balanced scenario sequence.
    scenario_sequence = [
        SCENARIOS[i % len(SCENARIOS)]
        for i in range(args.episodes)
    ]
    random.shuffle(scenario_sequence)

    rows = []

    wall_start = time.perf_counter()

    for episode_id, scenario in enumerate(
        scenario_sequence,
        start=1,
    ):
        result = runners[scenario](episode_id)
        rows.append(result)

        if episode_id % 10 == 0 or episode_id == args.episodes:
            successes = sum(r["success"] for r in rows)
            print(
                f"Completed {episode_id:>4}/{args.episodes} episodes | "
                f"successes={successes}"
            )

    wall_seconds = time.perf_counter() - wall_start

    p.disconnect()

    validation_path = (
        DATA_DIR
        / "mir250_ur5_pybullet_validation.csv"
    )

    summary_path = (
        DATA_DIR
        / "mir250_ur5_pybullet_validation_summary.csv"
    )

    write_csv(validation_path, rows)
    summary_rows = write_summary(summary_path, rows)

    print()
    print("=" * 92)
    print("PYBULLET RECOVERY VALIDATION")
    print("=" * 92)

    for row in summary_rows:
        print(
            f"{row['scenario']:<24} "
            f"episodes={row['episodes']:>4}  "
            f"success={row['success_rate'] * 100:6.1f}%  "
            f"decision={row['mean_decision_latency_ms']:8.4f} ms  "
            f"execution={row['mean_execution_latency_ms']:8.3f} ms"
        )

    print()
    print(f"Wall time: {wall_seconds:.2f} seconds")
    print()
    print("Saved:")
    print(f"  {validation_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
