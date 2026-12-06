"""
src/mir250_ur5_failure_demo.py

First MiR250 + UR5 PyBullet failure-injection demo.

Failure scenarios
-----------------
1. BASE_POSE_ERROR
   The MiR250 proxy arrives with a deliberate x/y/yaw error.
   Detection: base pose error exceeds threshold.
   Recovery: correct the base pose, then verify.

2. ARM_UNREACHABLE
   The target is deliberately placed outside the current UR5 workspace.
   Detection: target distance from the arm base exceeds the configured reach.
   Recovery: move the MiR250 proxy to a new manipulation pose, then solve IK.

3. OBJECT_MOVED
   The arm plans to the expected target position, then the target moves.
   Detection: observed-vs-expected object displacement exceeds threshold.
   Recovery: replan the UR5 to the new observed object position.

The script also prints a structured recovery state for each scenario.

Run from the project root:
    py src\\mir250_ur5_failure_demo.py

Optional:
    py src\\mir250_ur5_failure_demo.py --scenario BASE_POSE_ERROR
    py src\\mir250_ur5_failure_demo.py --scenario ARM_UNREACHABLE
    py src\\mir250_ur5_failure_demo.py --scenario OBJECT_MOVED
    py src\\mir250_ur5_failure_demo.py --scenario ALL
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pybullet as p
import pybullet_data


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
GENERATED_DIR = MODELS_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

UR5_PROXY = GENERATED_DIR / "ur5_proxy.urdf"

SIM_DT = 1.0 / 240.0
SLEEP_DT = SIM_DT

MIR_LENGTH = 0.80
MIR_WIDTH = 0.58
MIR_HEIGHT = 0.30
UR5_MOUNT_Z = MIR_HEIGHT + 0.02

UR5_HOME = [
    0.0,
    -1.10,
    1.55,
    -0.45,
    1.20,
    0.0,
]

# Conservative proxy reach used for failure detection.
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


# ============================================================
# 2. UR5 PROXY MODEL
# ============================================================

UR5_PROXY_URDF = r"""<?xml version="1.0"?>
<robot name="ur5_proxy">

  <material name="gray">
    <color rgba="0.65 0.65 0.68 1"/>
  </material>
  <material name="blue">
    <color rgba="0.18 0.35 0.65 1"/>
  </material>

  <link name="base_link">
    <visual>
      <origin xyz="0 0 0.045"/>
      <geometry><cylinder radius="0.085" length="0.09"/></geometry>
      <material name="gray"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.045"/>
      <geometry><cylinder radius="0.085" length="0.09"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0 0 0.045"/>
      <mass value="4.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0"
               iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>

  <link name="shoulder_link">
    <visual>
      <origin xyz="0 0 0.07"/>
      <geometry><cylinder radius="0.06" length="0.14"/></geometry>
      <material name="blue"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.07"/>
      <geometry><cylinder radius="0.06" length="0.14"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0 0 0.07"/>
      <mass value="3.0"/>
      <inertia ixx="0.008" ixy="0" ixz="0"
               iyy="0.008" iyz="0" izz="0.008"/>
    </inertial>
  </link>

  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/>
    <child link="shoulder_link"/>
    <origin xyz="0 0 0.09"/>
    <axis xyz="0 0 1"/>
    <limit lower="-6.283" upper="6.283" effort="150" velocity="3.0"/>
  </joint>

  <link name="upper_arm_link">
    <visual>
      <origin xyz="0.2125 0 0"/>
      <geometry><box size="0.425 0.065 0.065"/></geometry>
      <material name="gray"/>
    </visual>
    <collision>
      <origin xyz="0.2125 0 0"/>
      <geometry><box size="0.425 0.065 0.065"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.2125 0 0"/>
      <mass value="8.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0"
               iyy="0.12" iyz="0" izz="0.12"/>
    </inertial>
  </link>

  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/>
    <child link="upper_arm_link"/>
    <origin xyz="0 0 0.14"/>
    <axis xyz="0 1 0"/>
    <limit lower="-6.283" upper="6.283" effort="150" velocity="3.0"/>
  </joint>

  <link name="forearm_link">
    <visual>
      <origin xyz="0.196 0 0"/>
      <geometry><box size="0.392 0.055 0.055"/></geometry>
      <material name="gray"/>
    </visual>
    <collision>
      <origin xyz="0.196 0 0"/>
      <geometry><box size="0.392 0.055 0.055"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.196 0 0"/>
      <mass value="3.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0"
               iyy="0.06" iyz="0" izz="0.06"/>
    </inertial>
  </link>

  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/>
    <child link="forearm_link"/>
    <origin xyz="0.425 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-6.283" upper="6.283" effort="150" velocity="3.0"/>
  </joint>

  <link name="wrist_1_link">
    <visual>
      <origin xyz="0.055 0 0"/>
      <geometry><cylinder radius="0.045" length="0.11"/></geometry>
      <material name="blue"/>
    </visual>
    <collision>
      <origin xyz="0.055 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.045" length="0.11"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.055 0 0"/>
      <mass value="1.5"/>
      <inertia ixx="0.004" ixy="0" ixz="0"
               iyy="0.004" iyz="0" izz="0.004"/>
    </inertial>
  </link>

  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/>
    <child link="wrist_1_link"/>
    <origin xyz="0.392 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-6.283" upper="6.283" effort="50" velocity="4.0"/>
  </joint>

  <link name="wrist_2_link">
    <visual>
      <origin xyz="0.048 0 0"/>
      <geometry><cylinder radius="0.04" length="0.096"/></geometry>
      <material name="gray"/>
    </visual>
    <collision>
      <origin xyz="0.048 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.04" length="0.096"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.048 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.003" ixy="0" ixz="0"
               iyy="0.003" iyz="0" izz="0.003"/>
    </inertial>
  </link>

  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/>
    <child link="wrist_2_link"/>
    <origin xyz="0.11 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-6.283" upper="6.283" effort="50" velocity="4.0"/>
  </joint>

  <link name="wrist_3_link">
    <visual>
      <origin xyz="0.041 0 0"/>
      <geometry><cylinder radius="0.035" length="0.082"/></geometry>
      <material name="blue"/>
    </visual>
    <collision>
      <origin xyz="0.041 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.035" length="0.082"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.041 0 0"/>
      <mass value="0.9"/>
      <inertia ixx="0.002" ixy="0" ixz="0"
               iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
  </link>

  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/>
    <child link="wrist_3_link"/>
    <origin xyz="0.096 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-6.283" upper="6.283" effort="50" velocity="4.0"/>
  </joint>

  <link name="tool0">
    <visual>
      <origin xyz="0.04 0 0"/>
      <geometry><cylinder radius="0.025" length="0.08"/></geometry>
      <material name="gray"/>
    </visual>
    <collision>
      <origin xyz="0.04 0 0" rpy="0 1.5708 0"/>
      <geometry><cylinder radius="0.025" length="0.08"/></geometry>
    </collision>
    <inertial>
      <origin xyz="0.04 0 0"/>
      <mass value="0.4"/>
      <inertia ixx="0.001" ixy="0" ixz="0"
               iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>

  <joint name="tool0_fixed" type="fixed">
    <parent link="wrist_3_link"/>
    <child link="tool0"/>
    <origin xyz="0.082 0 0"/>
  </joint>

</robot>
"""


# ============================================================
# 3. GENERIC HELPERS
# ============================================================

def ensure_ur5_proxy() -> Path:
    if not UR5_PROXY.exists():
        UR5_PROXY.write_text(UR5_PROXY_URDF, encoding="utf-8")
        print("Created UR5 proxy:", UR5_PROXY)
    return UR5_PROXY


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(quat):
    return p.getEulerFromQuaternion(quat)[2]


def movable_joints(robot_id):
    ids = []
    for j in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, j)
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            ids.append(j)
    return ids[:6]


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


def load_ur5(urdf_path, x, y, yaw):
    return p.loadURDF(
        str(urdf_path),
        basePosition=[x, y, UR5_MOUNT_Z],
        baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )


def create_marker(position, color, radius=0.035):
    visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=radius,
        rgbaColor=color,
    )
    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        basePosition=position,
    )


def move_arm(robot_id, joint_ids, targets, duration_s=2.0):
    steps = max(1, int(duration_s / SIM_DT))

    start_q = [
        p.getJointState(robot_id, jid)[0]
        for jid in joint_ids
    ]

    for step in range(steps):
        alpha = (step + 1) / steps

        for i, jid in enumerate(joint_ids):
            q = start_q[i] + alpha * (targets[i] - start_q[i])

            p.setJointMotorControl2(
                robot_id,
                jid,
                p.POSITION_CONTROL,
                targetPosition=q,
                force=120,
                positionGain=0.08,
                velocityGain=1.0,
            )

        p.stepSimulation()
        time.sleep(SLEEP_DT)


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


def move_mobile_manipulator(
    mir_id,
    ur5_id,
    start_pose,
    goal_pose,
    duration_s=2.0,
):
    steps = max(1, int(duration_s / SIM_DT))

    for step in range(steps):
        alpha = (step + 1) / steps

        x = start_pose[0] + alpha * (goal_pose[0] - start_pose[0])
        y = start_pose[1] + alpha * (goal_pose[1] - start_pose[1])
        yaw = start_pose[2] + alpha * (goal_pose[2] - start_pose[2])

        set_mobile_pose(mir_id, ur5_id, x, y, yaw)

        p.stepSimulation()
        time.sleep(SLEEP_DT)


def current_base_pose(mir_id):
    pos, quat = p.getBasePositionAndOrientation(mir_id)
    return [pos[0], pos[1], yaw_from_quaternion(quat)]


def base_pose_errors(actual, expected):
    xy_error = math.dist(actual[:2], expected[:2])
    yaw_error = abs(
        normalize_angle(actual[2] - expected[2])
    )
    return xy_error, yaw_error


def target_distance_from_arm_base(ur5_id, target_world):
    pos, _ = p.getBasePositionAndOrientation(ur5_id)
    return math.dist(
        [pos[0], pos[1], pos[2]],
        target_world,
    )


def solve_and_execute_ik(ur5_id, target_world, duration_s=2.5):
    joint_ids = movable_joints(ur5_id)
    ee_link = p.getNumJoints(ur5_id) - 1

    solution = p.calculateInverseKinematics(
        ur5_id,
        ee_link,
        target_world,
        maxNumIterations=300,
        residualThreshold=1e-5,
    )

    targets = list(solution[:6])

    move_arm(
        ur5_id,
        joint_ids,
        targets,
        duration_s=duration_s,
    )

    for _ in range(120):
        p.stepSimulation()
        time.sleep(SLEEP_DT)

    ee_pos = p.getLinkState(
        ur5_id,
        ee_link,
        computeForwardKinematics=True,
    )[4]

    error = math.dist(
        list(ee_pos),
        target_world,
    )

    return error, list(ee_pos), targets


def reset_arm_home(ur5_id):
    move_arm(
        ur5_id,
        movable_joints(ur5_id),
        UR5_HOME,
        duration_s=1.5,
    )


def print_state(state):
    print("Structured recovery state:")
    print(json.dumps(state, indent=2))


def pause_between_scenarios(seconds=1.5):
    for _ in range(int(seconds / SIM_DT)):
        p.stepSimulation()
        time.sleep(SLEEP_DT)


# ============================================================
# 4. SCENARIO 1: BASE POSE ERROR
# ============================================================

def run_base_pose_error(mir_id, ur5_id):
    print()
    print("=" * 92)
    print("SCENARIO 1: BASE_POSE_ERROR")
    print("=" * 92)

    intended_goal = [0.55, -0.20, math.radians(25.0)]
    start_pose = [0.0, 0.0, 0.0]

    set_mobile_pose(
        mir_id,
        ur5_id,
        *start_pose,
    )
    reset_arm_home(ur5_id)

    print("Moving toward intended base pose...")
    move_mobile_manipulator(
        mir_id,
        ur5_id,
        start_pose,
        intended_goal,
        duration_s=2.0,
    )

    # Inject deliberate arrival error.
    injected_pose = [
        intended_goal[0] + 0.10,
        intended_goal[1] - 0.08,
        intended_goal[2] + math.radians(12.0),
    ]

    print("Injecting base arrival error...")
    set_mobile_pose(
        mir_id,
        ur5_id,
        *injected_pose,
    )

    actual = current_base_pose(mir_id)
    xy_error, yaw_error = base_pose_errors(actual, intended_goal)

    failure_detected = (
        xy_error > BASE_XY_ERROR_THRESHOLD_M
        or math.degrees(yaw_error) > BASE_YAW_ERROR_THRESHOLD_DEG
    )

    state = {
        "failure": "BASE_POSE_ERROR",
        "base_at_pose": not failure_detected,
        "base_xy_error_m": round(xy_error, 4),
        "base_yaw_error_deg": round(math.degrees(yaw_error), 3),
        "path_blocked": False,
        "object_detected": True,
        "arm_reachable": None,
        "ik_feasible": None,
        "recovery_action": (
            "CORRECT_BASE_POSE"
            if failure_detected
            else "CONTINUE"
        ),
    }

    print_state(state)

    if not failure_detected:
        print("No failure detected.")
        return False

    print("Recovery: correcting MiR250 base pose...")

    move_mobile_manipulator(
        mir_id,
        ur5_id,
        actual,
        intended_goal,
        duration_s=2.0,
    )

    recovered = current_base_pose(mir_id)
    xy_after, yaw_after = base_pose_errors(
        recovered,
        intended_goal,
    )

    success = (
        xy_after <= BASE_XY_ERROR_THRESHOLD_M
        and math.degrees(yaw_after)
        <= BASE_YAW_ERROR_THRESHOLD_DEG
    )

    print(
        f"After recovery: xy_error={xy_after:.6f} m, "
        f"yaw_error={math.degrees(yaw_after):.6f} deg"
    )
    print("Recovery result:", "SUCCESS" if success else "FAIL")

    return success


# ============================================================
# 5. SCENARIO 2: ARM UNREACHABLE
# ============================================================

def compute_recovery_base_pose(
    current_base,
    target_world,
    desired_horizontal_distance=0.55,
):
    """
    Move the mobile base to a point a desired distance away from the target
    and face the target.
    """
    bx, by, _ = current_base
    tx, ty, _ = target_world

    dx = tx - bx
    dy = ty - by
    planar = math.hypot(dx, dy)

    if planar < 1e-6:
        return [bx, by, 0.0]

    ux = dx / planar
    uy = dy / planar

    new_x = tx - ux * desired_horizontal_distance
    new_y = ty - uy * desired_horizontal_distance
    new_yaw = math.atan2(ty - new_y, tx - new_x)

    return [new_x, new_y, new_yaw]


def run_arm_unreachable(mir_id, ur5_id):
    print()
    print("=" * 92)
    print("SCENARIO 2: ARM_UNREACHABLE")
    print("=" * 92)

    base_pose = [0.25, -0.10, 0.0]
    set_mobile_pose(
        mir_id,
        ur5_id,
        *base_pose,
    )
    reset_arm_home(ur5_id)

    far_target = [1.50, 0.35, 0.62]
    create_marker(
        far_target,
        [1.0, 0.15, 0.15, 1.0],
    )

    distance = target_distance_from_arm_base(
        ur5_id,
        far_target,
    )

    arm_reachable = distance <= MAX_ARM_REACH_M

    state = {
        "failure": "ARM_UNREACHABLE",
        "base_at_pose": True,
        "object_detected": True,
        "target_distance_m": round(distance, 4),
        "arm_reach_limit_m": MAX_ARM_REACH_M,
        "arm_reachable": arm_reachable,
        "ik_feasible": False if not arm_reachable else None,
        "recovery_action": (
            "MOVE_BASE_TO_MANIPULATION_POSE"
            if not arm_reachable
            else "REPLAN_ARM"
        ),
    }

    print_state(state)

    if arm_reachable:
        print("Target unexpectedly classified reachable.")
        return False

    recovery_pose = compute_recovery_base_pose(
        base_pose,
        far_target,
        desired_horizontal_distance=0.55,
    )

    print(
        "Recovery: moving MiR250 to new manipulation pose:",
        [
            round(recovery_pose[0], 3),
            round(recovery_pose[1], 3),
            round(math.degrees(recovery_pose[2]), 1),
        ],
    )

    move_mobile_manipulator(
        mir_id,
        ur5_id,
        base_pose,
        recovery_pose,
        duration_s=2.5,
    )

    distance_after = target_distance_from_arm_base(
        ur5_id,
        far_target,
    )

    print(
        f"Target distance after base recovery: "
        f"{distance_after:.4f} m"
    )

    if distance_after > MAX_ARM_REACH_M:
        print("Recovery result: FAIL - target still outside reach.")
        return False

    print("Solving IK after base repositioning...")
    ee_error, ee_pos, _ = solve_and_execute_ik(
        ur5_id,
        far_target,
        duration_s=2.5,
    )

    success = ee_error <= EE_SUCCESS_THRESHOLD_M

    print(
        "End-effector position:",
        [round(v, 4) for v in ee_pos],
    )
    print(f"End-effector error: {ee_error:.6f} m")
    print("Recovery result:", "SUCCESS" if success else "FAIL")

    return success


# ============================================================
# 6. SCENARIO 3: OBJECT MOVED
# ============================================================

def run_object_moved(mir_id, ur5_id):
    print()
    print("=" * 92)
    print("SCENARIO 3: OBJECT_MOVED")
    print("=" * 92)

    base_pose = [0.50, -0.15, math.radians(15.0)]
    set_mobile_pose(
        mir_id,
        ur5_id,
        *base_pose,
    )
    reset_arm_home(ur5_id)

    expected_target = [0.95, 0.05, 0.62]
    observed_target = [0.95, 0.23, 0.62]

    expected_marker = create_marker(
        expected_target,
        [0.2, 0.4, 1.0, 1.0],
    )

    print("Planning to expected object position...")
    ee_error_before, _, _ = solve_and_execute_ik(
        ur5_id,
        expected_target,
        duration_s=2.0,
    )

    print(
        f"Initial target reached with error: "
        f"{ee_error_before:.6f} m"
    )

    print("Injecting object movement...")

    p.resetBasePositionAndOrientation(
        expected_marker,
        observed_target,
        [0, 0, 0, 1],
    )

    displacement = math.dist(
        expected_target,
        observed_target,
    )

    failure_detected = (
        displacement
        > OBJECT_DISPLACEMENT_THRESHOLD_M
    )

    state = {
        "failure": "OBJECT_MOVED",
        "base_at_pose": True,
        "object_detected": True,
        "object_displacement_m": round(displacement, 4),
        "object_displaced": failure_detected,
        "arm_reachable": (
            target_distance_from_arm_base(
                ur5_id,
                observed_target,
            )
            <= MAX_ARM_REACH_M
        ),
        "ik_feasible": None,
        "recovery_action": (
            "REPLAN_ARM_TO_OBSERVED_OBJECT"
            if failure_detected
            else "CONTINUE"
        ),
    }

    print_state(state)

    if not failure_detected:
        print("No object movement failure detected.")
        return False

    print("Recovery: replanning arm to observed object position...")

    ee_error_after, ee_pos, _ = solve_and_execute_ik(
        ur5_id,
        observed_target,
        duration_s=2.5,
    )

    success = (
        ee_error_after
        <= EE_SUCCESS_THRESHOLD_M
    )

    print(
        "Observed target:",
        [round(v, 4) for v in observed_target],
    )
    print(
        "End-effector position:",
        [round(v, 4) for v in ee_pos],
    )
    print(
        f"End-effector error after recovery: "
        f"{ee_error_after:.6f} m"
    )
    print("Recovery result:", "SUCCESS" if success else "FAIL")

    return success


# ============================================================
# 7. WORLD / MAIN
# ============================================================

def build_world():
    urdf_path = ensure_ur5_proxy()

    p.setAdditionalSearchPath(
        pybullet_data.getDataPath()
    )
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(SIM_DT)

    p.resetDebugVisualizerCamera(
        cameraDistance=2.4,
        cameraYaw=42,
        cameraPitch=-27,
        cameraTargetPosition=[0.65, 0.0, 0.45],
    )

    p.loadURDF("plane.urdf")

    mir_id = create_mir250_proxy(
        0.0,
        0.0,
        0.0,
    )

    ur5_id = load_ur5(
        urdf_path,
        0.0,
        0.0,
        0.0,
    )

    return mir_id, ur5_id


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        default="ALL",
        choices=[
            "ALL",
            *SCENARIOS,
        ],
        help="Run one failure scenario or all three.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    client = p.connect(p.GUI)

    if client < 0:
        raise RuntimeError(
            "Could not start PyBullet GUI."
        )

    mir_id, ur5_id = build_world()

    selected = (
        SCENARIOS
        if args.scenario == "ALL"
        else [args.scenario]
    )

    results = {}

    for scenario in selected:
        if scenario == "BASE_POSE_ERROR":
            results[scenario] = run_base_pose_error(
                mir_id,
                ur5_id,
            )

        elif scenario == "ARM_UNREACHABLE":
            results[scenario] = run_arm_unreachable(
                mir_id,
                ur5_id,
            )

        elif scenario == "OBJECT_MOVED":
            results[scenario] = run_object_moved(
                mir_id,
                ur5_id,
            )

        pause_between_scenarios()

    print()
    print("=" * 92)
    print("FAILURE-INJECTION DEMO SUMMARY")
    print("=" * 92)

    for scenario, success in results.items():
        print(
            f"{scenario:<24} "
            f"{'SUCCESS' if success else 'FAIL'}"
        )

    all_ok = all(results.values())

    print("-" * 92)
    print(
        "Overall:",
        "SUCCESS"
        if all_ok
        else "CHECK ONE OR MORE SCENARIOS",
    )

    print()
    print("Close the PyBullet window to exit.")

    while p.isConnected():
        p.stepSimulation()
        time.sleep(SLEEP_DT)


if __name__ == "__main__":
    main()
