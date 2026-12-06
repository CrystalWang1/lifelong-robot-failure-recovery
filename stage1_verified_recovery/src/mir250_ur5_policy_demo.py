"""
src/mir250_ur5_policy_demo.py

Policy-separated MiR250 + UR5 recovery demo.

Architecture:
    PyBullet simulator -> RecoveryState -> policy -> RecoveryAction
    -> action executor -> verification

This file reuses the simulator/motion helpers from:
    src/mir250_ur5_failure_demo.py

Run from project root:
    py src\\mir250_ur5_policy_demo.py

Optional:
    py src\\mir250_ur5_policy_demo.py --scenario BASE_POSE_ERROR
    py src\\mir250_ur5_policy_demo.py --scenario ARM_UNREACHABLE
    py src\\mir250_ur5_policy_demo.py --scenario OBJECT_MOVED
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from enum import Enum

import pybullet as p
import pybullet_data

import mir250_ur5_failure_demo as sim


SCENARIOS = [
    "BASE_POSE_ERROR",
    "ARM_UNREACHABLE",
    "OBJECT_MOVED",
]

DEFAULT_RETRY_BUDGET = 2


class RecoveryAction(str, Enum):
    CONTINUE = "CONTINUE"
    CORRECT_BASE_POSE = "CORRECT_BASE_POSE"
    MOVE_BASE_TO_MANIPULATION_POSE = "MOVE_BASE_TO_MANIPULATION_POSE"
    REPLAN_ARM_TO_OBSERVED_OBJECT = "REPLAN_ARM_TO_OBSERVED_OBJECT"
    ABORT_SAFE = "ABORT_SAFE"


@dataclass
class RecoveryState:
    failure_id: str

    # Mobile base
    base_at_pose: bool
    base_xy_error_m: float
    base_yaw_error_deg: float
    path_blocked: bool

    # Object/perception
    object_detected: bool
    object_displaced: bool
    object_displacement_m: float

    # Manipulator
    arm_reachable: bool
    ik_feasible: bool
    motion_blocked: bool

    # Recovery process
    retry_remaining: int

    # Optional geometry used by the action executor
    intended_base_x: float | None = None
    intended_base_y: float | None = None
    intended_base_yaw: float | None = None

    expected_object_x: float | None = None
    expected_object_y: float | None = None
    expected_object_z: float | None = None

    observed_object_x: float | None = None
    observed_object_y: float | None = None
    observed_object_z: float | None = None


@dataclass
class PolicyDecision:
    action: RecoveryAction
    reason: str


def rule_policy(state: RecoveryState) -> PolicyDecision:
    """Simple interpretable baseline policy."""

    if state.retry_remaining <= 0:
        return PolicyDecision(
            RecoveryAction.ABORT_SAFE,
            "Recovery budget exhausted.",
        )

    if not state.object_detected:
        return PolicyDecision(
            RecoveryAction.ABORT_SAFE,
            "Object is not detected; search behavior is not implemented yet.",
        )

    if not state.base_at_pose:
        return PolicyDecision(
            RecoveryAction.CORRECT_BASE_POSE,
            f"Base error is {state.base_xy_error_m:.3f} m and "
            f"{state.base_yaw_error_deg:.2f} deg.",
        )

    if not state.arm_reachable:
        return PolicyDecision(
            RecoveryAction.MOVE_BASE_TO_MANIPULATION_POSE,
            "Observed target is outside the UR5 reach envelope.",
        )

    if state.object_displaced:
        return PolicyDecision(
            RecoveryAction.REPLAN_ARM_TO_OBSERVED_OBJECT,
            f"Object moved {state.object_displacement_m:.3f} m.",
        )

    return PolicyDecision(
        RecoveryAction.CONTINUE,
        "No supported recovery condition is active.",
    )


def build_base_pose_error_state(mir_id, intended_pose):
    actual = sim.current_base_pose(mir_id)
    xy_error, yaw_error = sim.base_pose_errors(actual, intended_pose)

    at_pose = (
        xy_error <= sim.BASE_XY_ERROR_THRESHOLD_M
        and math.degrees(yaw_error) <= sim.BASE_YAW_ERROR_THRESHOLD_DEG
    )

    return RecoveryState(
        failure_id="BASE_POSE_ERROR",
        base_at_pose=at_pose,
        base_xy_error_m=xy_error,
        base_yaw_error_deg=math.degrees(yaw_error),
        path_blocked=False,
        object_detected=True,
        object_displaced=False,
        object_displacement_m=0.0,
        arm_reachable=True,
        ik_feasible=True,
        motion_blocked=False,
        retry_remaining=DEFAULT_RETRY_BUDGET,
        intended_base_x=intended_pose[0],
        intended_base_y=intended_pose[1],
        intended_base_yaw=intended_pose[2],
    )


def build_arm_unreachable_state(ur5_id, target):
    distance = sim.target_distance_from_arm_base(ur5_id, target)
    reachable = distance <= sim.MAX_ARM_REACH_M

    return RecoveryState(
        failure_id="ARM_UNREACHABLE",
        base_at_pose=True,
        base_xy_error_m=0.0,
        base_yaw_error_deg=0.0,
        path_blocked=False,
        object_detected=True,
        object_displaced=False,
        object_displacement_m=0.0,
        arm_reachable=reachable,
        ik_feasible=reachable,
        motion_blocked=False,
        retry_remaining=DEFAULT_RETRY_BUDGET,
        observed_object_x=target[0],
        observed_object_y=target[1],
        observed_object_z=target[2],
    )


def build_object_moved_state(ur5_id, expected, observed):
    displacement = math.dist(expected, observed)
    displaced = displacement > sim.OBJECT_DISPLACEMENT_THRESHOLD_M
    reachable = (
        sim.target_distance_from_arm_base(ur5_id, observed)
        <= sim.MAX_ARM_REACH_M
    )

    return RecoveryState(
        failure_id="OBJECT_MOVED",
        base_at_pose=True,
        base_xy_error_m=0.0,
        base_yaw_error_deg=0.0,
        path_blocked=False,
        object_detected=True,
        object_displaced=displaced,
        object_displacement_m=displacement,
        arm_reachable=reachable,
        ik_feasible=reachable,
        motion_blocked=False,
        retry_remaining=DEFAULT_RETRY_BUDGET,
        expected_object_x=expected[0],
        expected_object_y=expected[1],
        expected_object_z=expected[2],
        observed_object_x=observed[0],
        observed_object_y=observed[1],
        observed_object_z=observed[2],
    )


def execute_action(action, state, mir_id, ur5_id):
    """Execute exactly one high-level recovery action."""

    if action == RecoveryAction.CONTINUE:
        return True, {"message": "No recovery motion required."}

    if action == RecoveryAction.ABORT_SAFE:
        return False, {"message": "Safe abort selected."}

    if action == RecoveryAction.CORRECT_BASE_POSE:
        goal = [
            state.intended_base_x,
            state.intended_base_y,
            state.intended_base_yaw,
        ]
        start = sim.current_base_pose(mir_id)

        sim.move_mobile_manipulator(
            mir_id,
            ur5_id,
            start,
            goal,
            duration_s=2.0,
        )

        actual = sim.current_base_pose(mir_id)
        xy_error, yaw_error = sim.base_pose_errors(actual, goal)

        success = (
            xy_error <= sim.BASE_XY_ERROR_THRESHOLD_M
            and math.degrees(yaw_error) <= sim.BASE_YAW_ERROR_THRESHOLD_DEG
        )

        return success, {
            "base_xy_error_m": xy_error,
            "base_yaw_error_deg": math.degrees(yaw_error),
        }

    if action == RecoveryAction.MOVE_BASE_TO_MANIPULATION_POSE:
        target = [
            state.observed_object_x,
            state.observed_object_y,
            state.observed_object_z,
        ]
        start = sim.current_base_pose(mir_id)
        recovery_pose = sim.compute_recovery_base_pose(
            start,
            target,
            desired_horizontal_distance=0.55,
        )

        sim.move_mobile_manipulator(
            mir_id,
            ur5_id,
            start,
            recovery_pose,
            duration_s=2.5,
        )

        distance_after = sim.target_distance_from_arm_base(ur5_id, target)

        if distance_after > sim.MAX_ARM_REACH_M:
            return False, {
                "target_distance_after_m": distance_after,
                "message": "Target remains outside reach.",
            }

        ee_error, ee_pos, _ = sim.solve_and_execute_ik(
            ur5_id,
            target,
            duration_s=2.2,
        )

        return ee_error <= sim.EE_SUCCESS_THRESHOLD_M, {
            "target_distance_after_m": distance_after,
            "ee_error_m": ee_error,
            "ee_position": ee_pos,
        }

    if action == RecoveryAction.REPLAN_ARM_TO_OBSERVED_OBJECT:
        target = [
            state.observed_object_x,
            state.observed_object_y,
            state.observed_object_z,
        ]

        ee_error, ee_pos, _ = sim.solve_and_execute_ik(
            ur5_id,
            target,
            duration_s=2.2,
        )

        return ee_error <= sim.EE_SUCCESS_THRESHOLD_M, {
            "ee_error_m": ee_error,
            "ee_position": ee_pos,
        }

    raise ValueError(f"Unsupported recovery action: {action}")


def run_pipeline(state, mir_id, ur5_id):
    print("\nSTATE")
    print(json.dumps(asdict(state), indent=2))

    decision_start = time.perf_counter()
    decision = rule_policy(state)
    decision_latency = time.perf_counter() - decision_start

    print("\nPOLICY DECISION")
    print(json.dumps({
        "action": decision.action.value,
        "reason": decision.reason,
        "decision_latency_ms": round(decision_latency * 1000, 4),
    }, indent=2))

    execution_start = time.perf_counter()
    success, details = execute_action(
        decision.action,
        state,
        mir_id,
        ur5_id,
    )
    execution_latency = time.perf_counter() - execution_start

    result = {
        "success": success,
        "action": decision.action.value,
        "decision_latency_ms": round(decision_latency * 1000, 4),
        "execution_seconds": round(execution_latency, 4),
        "details": details,
    }

    print("\nEXECUTION + VERIFICATION")
    print(json.dumps(result, indent=2))
    return result


def run_base_pose_error(mir_id, ur5_id):
    print("\n" + "=" * 96)
    print("SCENARIO: BASE_POSE_ERROR")
    print("=" * 96)

    start = [0.0, 0.0, 0.0]
    intended = [0.55, -0.20, math.radians(25.0)]

    sim.set_mobile_pose(mir_id, ur5_id, *start)
    sim.reset_arm_home(ur5_id)
    sim.move_mobile_manipulator(mir_id, ur5_id, start, intended, 1.8)

    injected = [
        intended[0] + 0.10,
        intended[1] - 0.08,
        intended[2] + math.radians(12.0),
    ]
    print("Injecting base pose error...")
    sim.set_mobile_pose(mir_id, ur5_id, *injected)

    state = build_base_pose_error_state(mir_id, intended)
    return run_pipeline(state, mir_id, ur5_id)


def run_arm_unreachable(mir_id, ur5_id):
    print("\n" + "=" * 96)
    print("SCENARIO: ARM_UNREACHABLE")
    print("=" * 96)

    base_pose = [0.25, -0.10, 0.0]
    target = [1.50, 0.35, 0.62]

    sim.set_mobile_pose(mir_id, ur5_id, *base_pose)
    sim.reset_arm_home(ur5_id)
    sim.create_marker(target, [1.0, 0.15, 0.15, 1.0])

    state = build_arm_unreachable_state(ur5_id, target)
    return run_pipeline(state, mir_id, ur5_id)


def run_object_moved(mir_id, ur5_id):
    print("\n" + "=" * 96)
    print("SCENARIO: OBJECT_MOVED")
    print("=" * 96)

    base_pose = [0.50, -0.15, math.radians(15.0)]
    expected = [0.95, 0.05, 0.62]
    observed = [0.95, 0.23, 0.62]

    sim.set_mobile_pose(mir_id, ur5_id, *base_pose)
    sim.reset_arm_home(ur5_id)

    marker = sim.create_marker(expected, [0.2, 0.4, 1.0, 1.0])

    print("Executing original plan to expected object position...")
    initial_error, _, _ = sim.solve_and_execute_ik(
        ur5_id,
        expected,
        duration_s=1.8,
    )
    print(f"Initial end-effector error: {initial_error:.6f} m")

    print("Injecting object movement...")
    p.resetBasePositionAndOrientation(
        marker,
        observed,
        [0, 0, 0, 1],
    )

    state = build_object_moved_state(ur5_id, expected, observed)
    return run_pipeline(state, mir_id, ur5_id)


def build_world():
    urdf_path = sim.ensure_ur5_proxy()

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(sim.SIM_DT)

    p.resetDebugVisualizerCamera(
        cameraDistance=2.4,
        cameraYaw=42,
        cameraPitch=-27,
        cameraTargetPosition=[0.65, 0.0, 0.45],
    )

    p.loadURDF("plane.urdf")
    mir_id = sim.create_mir250_proxy(0.0, 0.0, 0.0)
    ur5_id = sim.load_ur5(urdf_path, 0.0, 0.0, 0.0)
    return mir_id, ur5_id


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        default="ALL",
        choices=["ALL", *SCENARIOS],
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if p.connect(p.GUI) < 0:
        raise RuntimeError("Could not start PyBullet GUI.")

    mir_id, ur5_id = build_world()
    selected = SCENARIOS if args.scenario == "ALL" else [args.scenario]
    results = {}

    for scenario in selected:
        if scenario == "BASE_POSE_ERROR":
            result = run_base_pose_error(mir_id, ur5_id)
        elif scenario == "ARM_UNREACHABLE":
            result = run_arm_unreachable(mir_id, ur5_id)
        else:
            result = run_object_moved(mir_id, ur5_id)

        results[scenario] = result

    print("\n" + "=" * 96)
    print("POLICY DEMO SUMMARY")
    print("=" * 96)

    for scenario, result in results.items():
        print(
            f"{scenario:<24} "
            f"action={result['action']:<36} "
            f"result={'SUCCESS' if result['success'] else 'FAIL'}"
        )

    overall = all(result["success"] for result in results.values())

    print("-" * 96)
    print("Overall:", "SUCCESS" if overall else "CHECK ONE OR MORE SCENARIOS")
    print("\nArchitecture:")
    print(
        "SIMULATOR -> RecoveryState -> rule_policy() -> "
        "RecoveryAction -> executor -> verification"
    )
    print("\nClose the PyBullet window to exit.")

    while p.isConnected():
        p.stepSimulation()
        time.sleep(sim.SIM_DT)


if __name__ == "__main__":
    main()
