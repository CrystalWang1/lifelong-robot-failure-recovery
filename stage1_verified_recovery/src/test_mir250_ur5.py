"""
src/test_mir250_ur5.py

Minimal PyBullet mobile-manipulator demo:
MiR250-style mobile base proxy + UR5 proxy arm.

What it does
------------
1. Opens the PyBullet GUI.
2. Creates a MiR250-like rectangular mobile base.
3. Loads the UR5 proxy from the previous test and mounts it on top.
4. Moves the base to a target x/y/yaw pose.
5. Reports base position/yaw error.
6. Solves UR5 IK from the arrived base pose to a world-frame target.
7. Executes the arm motion.
8. Reports final end-effector position error.

Important
---------
This is a research-equivalent proxy, not yet the exact university-lab
MiR250 + UR5 model. The next step can replace the proxy geometry with
the exact Gazebo/ROS assets while preserving this control structure.

Run from project root:
    py src\\test_mir250_ur5.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pybullet as p
import pybullet_data


# ============================================================
# 1. PROJECT PATHS / CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
GENERATED_DIR = MODELS_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

UR5_PROXY = GENERATED_DIR / "ur5_proxy.urdf"

SIM_DT = 1.0 / 240.0
SLEEP_DT = SIM_DT

# Approximate MiR250 proxy dimensions.
MIR_LENGTH = 0.80
MIR_WIDTH = 0.58
MIR_HEIGHT = 0.30

# UR5 base mounting height above ground.
UR5_MOUNT_Z = MIR_HEIGHT + 0.02

# Initial and target mobile-base poses.
BASE_START = [0.00, 0.00, 0.0]
BASE_GOAL = [0.55, -0.20, math.radians(25.0)]

# World-frame manipulation target after the MiR has moved.
TARGET_POS_WORLD = [1.00, 0.10, 0.62]

# UR5 home joint configuration.
UR5_HOME = [
    0.0,
    -1.10,
    1.55,
    -0.45,
    1.20,
    0.0,
]


# ============================================================
# 2. UR5 PROXY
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
# 3. MODEL CREATION HELPERS
# ============================================================

def ensure_ur5_proxy() -> Path:
    if not UR5_PROXY.exists():
        UR5_PROXY.write_text(
            UR5_PROXY_URDF,
            encoding="utf-8",
        )
        print(
            "Created UR5 proxy:",
            UR5_PROXY,
        )
    else:
        print(
            "Using existing UR5 proxy:",
            UR5_PROXY,
        )

    return UR5_PROXY


def create_mir250_proxy(
    x: float,
    y: float,
    yaw: float,
) -> int:
    """
    Creates a simple MiR250-style mobile base proxy.
    """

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
        rgbaColor=[
            0.18,
            0.22,
            0.28,
            1.0,
        ],
    )

    body = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=[
            x,
            y,
            MIR_HEIGHT / 2,
        ],
        baseOrientation=p.getQuaternionFromEuler(
            [0, 0, yaw]
        ),
    )

    return body


def load_ur5(
    urdf_path: Path,
    x: float,
    y: float,
    yaw: float,
) -> int:
    """
    Mount the UR5 at the center of the MiR proxy.
    """

    robot = p.loadURDF(
        str(urdf_path),
        basePosition=[
            x,
            y,
            UR5_MOUNT_Z,
        ],
        baseOrientation=p.getQuaternionFromEuler(
            [0, 0, yaw]
        ),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )

    return robot


# ============================================================
# 4. ROBOT HELPERS
# ============================================================

def movable_joints(robot_id: int):
    result = []

    for j in range(
        p.getNumJoints(robot_id)
    ):
        info = p.getJointInfo(
            robot_id,
            j,
        )

        if info[2] in (
            p.JOINT_REVOLUTE,
            p.JOINT_PRISMATIC,
        ):
            result.append(j)

    return result


def move_arm(
    robot_id: int,
    joint_ids,
    targets,
    duration_s=2.0,
):
    steps = max(
        1,
        int(duration_s / SIM_DT),
    )

    start_q = [
        p.getJointState(
            robot_id,
            joint_id,
        )[0]
        for joint_id in joint_ids
    ]

    for step in range(steps):
        alpha = (step + 1) / steps

        for i, joint_id in enumerate(
            joint_ids
        ):
            q = (
                start_q[i]
                + alpha
                * (
                    targets[i]
                    - start_q[i]
                )
            )

            p.setJointMotorControl2(
                robot_id,
                joint_id,
                p.POSITION_CONTROL,
                targetPosition=q,
                force=120,
                positionGain=0.08,
                velocityGain=1.0,
            )

        p.stepSimulation()
        time.sleep(SLEEP_DT)


def move_mobile_manipulator(
    mir_id: int,
    ur5_id: int,
    start_pose,
    goal_pose,
    duration_s=3.0,
):
    """
    Move MiR and UR5 base together as a rigid mobile-manipulator assembly.
    """

    steps = max(
        1,
        int(duration_s / SIM_DT),
    )

    for step in range(steps):
        alpha = (step + 1) / steps

        x = (
            start_pose[0]
            + alpha
            * (
                goal_pose[0]
                - start_pose[0]
            )
        )

        y = (
            start_pose[1]
            + alpha
            * (
                goal_pose[1]
                - start_pose[1]
            )
        )

        yaw = (
            start_pose[2]
            + alpha
            * (
                goal_pose[2]
                - start_pose[2]
            )
        )

        quat = p.getQuaternionFromEuler(
            [0, 0, yaw]
        )

        p.resetBasePositionAndOrientation(
            mir_id,
            [
                x,
                y,
                MIR_HEIGHT / 2,
            ],
            quat,
        )

        p.resetBasePositionAndOrientation(
            ur5_id,
            [
                x,
                y,
                UR5_MOUNT_Z,
            ],
            quat,
        )

        p.stepSimulation()
        time.sleep(SLEEP_DT)


def yaw_from_quaternion(quat):
    return p.getEulerFromQuaternion(
        quat
    )[2]


def normalize_angle(angle):
    return math.atan2(
        math.sin(angle),
        math.cos(angle),
    )


# ============================================================
# 5. MAIN
# ============================================================

def main():
    urdf_path = ensure_ur5_proxy()

    client = p.connect(p.GUI)

    if client < 0:
        raise RuntimeError(
            "Could not start PyBullet GUI."
        )

    p.setAdditionalSearchPath(
        pybullet_data.getDataPath()
    )

    p.setGravity(
        0,
        0,
        -9.81,
    )

    p.setTimeStep(SIM_DT)

    p.resetDebugVisualizerCamera(
        cameraDistance=2.2,
        cameraYaw=45,
        cameraPitch=-28,
        cameraTargetPosition=[
            0.55,
            0.0,
            0.45,
        ],
    )

    p.loadURDF(
        "plane.urdf"
    )

    mir_id = create_mir250_proxy(
        BASE_START[0],
        BASE_START[1],
        BASE_START[2],
    )

    ur5_id = load_ur5(
        urdf_path,
        BASE_START[0],
        BASE_START[1],
        BASE_START[2],
    )

    joint_ids = movable_joints(
        ur5_id
    )[:6]

    ee_link = (
        p.getNumJoints(ur5_id)
        - 1
    )

    print()
    print("=" * 84)
    print("MiR250 + UR5 PROXY TEST")
    print("=" * 84)
    print(
        "UR5 movable joints:",
        joint_ids,
    )
    print(
        "UR5 end-effector link:",
        ee_link,
    )

    # Home the arm.
    print()
    print(
        "Moving UR5 to home configuration..."
    )

    move_arm(
        ur5_id,
        joint_ids,
        UR5_HOME,
        duration_s=2.0,
    )

    # Target marker.
    target_visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.035,
        rgbaColor=[
            1.0,
            0.1,
            0.1,
            1.0,
        ],
    )

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=target_visual,
        basePosition=TARGET_POS_WORLD,
    )

    # Base-goal marker.
    goal_visual = p.createVisualShape(
        p.GEOM_CYLINDER,
        radius=0.08,
        length=0.015,
        rgbaColor=[
            0.1,
            0.8,
            0.2,
            0.8,
        ],
    )

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=goal_visual,
        basePosition=[
            BASE_GOAL[0],
            BASE_GOAL[1],
            0.01,
        ],
        baseOrientation=p.getQuaternionFromEuler(
            [0, 0, BASE_GOAL[2]]
        ),
    )

    print()
    print(
        "Moving MiR250 proxy to target pose..."
    )
    print(
        "Base goal:",
        [
            round(BASE_GOAL[0], 3),
            round(BASE_GOAL[1], 3),
            round(
                math.degrees(
                    BASE_GOAL[2]
                ),
                1,
            ),
        ],
        "[x, y, yaw_deg]",
    )

    move_mobile_manipulator(
        mir_id,
        ur5_id,
        BASE_START,
        BASE_GOAL,
        duration_s=3.0,
    )

    # Measure base-arrival error.
    mir_pos, mir_quat = (
        p.getBasePositionAndOrientation(
            mir_id
        )
    )

    actual_yaw = (
        yaw_from_quaternion(
            mir_quat
        )
    )

    base_xy_error = math.dist(
        [
            mir_pos[0],
            mir_pos[1],
        ],
        [
            BASE_GOAL[0],
            BASE_GOAL[1],
        ],
    )

    base_yaw_error = abs(
        normalize_angle(
            actual_yaw
            - BASE_GOAL[2]
        )
    )

    print()
    print("=" * 84)
    print("BASE ARRIVAL RESULT")
    print("=" * 84)
    print(
        "Actual base pose:",
        [
            round(
                mir_pos[0],
                4,
            ),
            round(
                mir_pos[1],
                4,
            ),
            round(
                math.degrees(
                    actual_yaw
                ),
                2,
            ),
        ],
    )
    print(
        f"XY position error: "
        f"{base_xy_error:.6f} m"
    )
    print(
        f"Yaw error: "
        f"{math.degrees(base_yaw_error):.6f} deg"
    )

    # Solve IK after arrival.
    print()
    print(
        "Solving UR5 IK from arrived MiR pose..."
    )
    print(
        "World target:",
        TARGET_POS_WORLD,
    )

    ik_solution = (
        p.calculateInverseKinematics(
            ur5_id,
            ee_link,
            TARGET_POS_WORLD,
            maxNumIterations=300,
            residualThreshold=1e-5,
        )
    )

    ik_targets = list(
        ik_solution[:6]
    )

    print(
        "IK targets (deg):",
        [
            round(
                math.degrees(q),
                1,
            )
            for q in ik_targets
        ],
    )

    move_arm(
        ur5_id,
        joint_ids,
        ik_targets,
        duration_s=3.0,
    )

    for _ in range(240):
        p.stepSimulation()
        time.sleep(SLEEP_DT)

    ee_state = p.getLinkState(
        ur5_id,
        ee_link,
        computeForwardKinematics=True,
    )

    ee_pos = ee_state[4]

    ee_error = math.dist(
        list(ee_pos),
        TARGET_POS_WORLD,
    )

    print()
    print("=" * 84)
    print("MOBILE MANIPULATOR TEST RESULT")
    print("=" * 84)

    print(
        "Target position:",
        [
            round(x, 4)
            for x in TARGET_POS_WORLD
        ],
    )

    print(
        "End-effector position:",
        [
            round(x, 4)
            for x in ee_pos
        ],
    )

    print(
        f"End-effector error: "
        f"{ee_error:.6f} m"
    )

    base_ok = (
        base_xy_error <= 0.01
        and base_yaw_error
        <= math.radians(1.0)
    )

    arm_ok = (
        ee_error <= 0.05
    )

    print()
    print(
        "Base pose test:",
        "SUCCESS"
        if base_ok
        else "CHECK",
    )

    print(
        "UR5 reach test:",
        "SUCCESS"
        if arm_ok
        else "CHECK",
    )

    if base_ok and arm_ok:
        print(
            "Overall result: SUCCESS"
        )
    else:
        print(
            "Overall result: CHECK CONFIGURATION"
        )

    print()
    print(
        "Close the PyBullet window to exit."
    )

    while p.isConnected():
        p.stepSimulation()
        time.sleep(SLEEP_DT)


if __name__ == "__main__":
    main()
