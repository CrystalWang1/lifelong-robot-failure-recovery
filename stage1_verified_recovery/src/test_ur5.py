"""
src/test_ur5.py

Minimal PyBullet UR5-style arm test for the new
pybullet_failure_recover_mir250_ur5 project.

What it does
------------
1. Opens PyBullet GUI.
2. Creates a simple 6-DOF UR5-like proxy arm if no local UR5 URDF is found.
3. Loads the arm on a plane.
4. Prints joint names and indices.
5. Moves the arm to a home configuration.
6. Solves inverse kinematics for one Cartesian target.
7. Executes the motion and prints final end-effector position error.

Important
---------
This first script is a functional UR5 proxy test, not yet the exact
university-lab UR5 model. Later we can replace the generated proxy URDF
with the exact UR5/UR5e model from the Gazebo/ROS workspace while
keeping the same control and recovery code.

Run from the project root:
    py src\test_ur5.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pybullet as p
import pybullet_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
GENERATED_DIR = MODELS_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

PROXY_URDF = GENERATED_DIR / "ur5_proxy.urdf"

GUI_SLEEP_S = 1.0 / 240.0
HOME = [0.0, -1.10, 1.55, -0.45, 1.20, 0.0]

# Reachable target for the simplified arm.
TARGET_POS = [0.48, 0.16, 0.48]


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
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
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
      <inertia ixx="0.008" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.008"/>
    </inertial>
  </link>

  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link"/>
    <child link="shoulder_link"/>
    <origin xyz="0 0 0.09" rpy="0 0 0"/>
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
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.12" iyz="0" izz="0.12"/>
    </inertial>
  </link>

  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/>
    <child link="upper_arm_link"/>
    <origin xyz="0 0 0.14" rpy="0 0 0"/>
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
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.06"/>
    </inertial>
  </link>

  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/>
    <child link="forearm_link"/>
    <origin xyz="0.425 0 0" rpy="0 0 0"/>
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
      <inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.004"/>
    </inertial>
  </link>

  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/>
    <child link="wrist_1_link"/>
    <origin xyz="0.392 0 0" rpy="0 0 0"/>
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
      <inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.003"/>
    </inertial>
  </link>

  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/>
    <child link="wrist_2_link"/>
    <origin xyz="0.11 0 0" rpy="0 0 0"/>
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
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
  </link>

  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/>
    <child link="wrist_3_link"/>
    <origin xyz="0.096 0 0" rpy="0 0 0"/>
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
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>

  <joint name="tool0_fixed" type="fixed">
    <parent link="wrist_3_link"/>
    <child link="tool0"/>
    <origin xyz="0.082 0 0" rpy="0 0 0"/>
  </joint>

</robot>
"""


def find_or_create_ur5_urdf() -> Path:
    """
    Prefer a real local UR5 URDF if one exists in models/.
    Otherwise create the simplified UR5 proxy.
    """
    candidates = [
        MODELS_DIR / "ur5" / "ur5.urdf",
        MODELS_DIR / "ur_description" / "urdf" / "ur5.urdf",
        MODELS_DIR / "ur_description" / "urdf" / "ur5_robot.urdf",
        MODELS_DIR / "ur5.urdf",
    ]

    for path in candidates:
        if path.exists():
            print(f"Using local UR5 model: {path}")
            return path

    PROXY_URDF.write_text(UR5_PROXY_URDF, encoding="utf-8")
    print(f"No local UR5 URDF found.")
    print(f"Created UR5 proxy: {PROXY_URDF}")
    return PROXY_URDF


def joint_name(info) -> str:
    return info[1].decode("utf-8")


def movable_joints(robot_id: int):
    joints = []

    for j in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, j)

        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            joints.append(j)

    return joints


def move_joints(robot_id, joint_ids, targets, seconds=2.0):
    steps = max(1, int(seconds * 240))

    start_positions = [
        p.getJointState(robot_id, j)[0]
        for j in joint_ids
    ]

    for step in range(steps):
        alpha = (step + 1) / steps

        for idx, j in enumerate(joint_ids):
            q = (
                start_positions[idx]
                + alpha * (targets[idx] - start_positions[idx])
            )

            p.setJointMotorControl2(
                robot_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=q,
                force=120,
                positionGain=0.08,
                velocityGain=1.0,
            )

        p.stepSimulation()
        time.sleep(GUI_SLEEP_S)


def main():
    urdf_path = find_or_create_ur5_urdf()

    physics_id = p.connect(p.GUI)
    if physics_id < 0:
        raise RuntimeError("Could not start PyBullet GUI.")

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)

    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.35, 0.0, 0.35],
    )

    p.loadURDF("plane.urdf")

    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=[0, 0, 0],
        baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )

    print()
    print("=" * 80)
    print("UR5 JOINT INFORMATION")
    print("=" * 80)

    for j in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, j)
        print(
            f"index={j:<2} "
            f"name={joint_name(info):<24} "
            f"type={info[2]} "
            f"lower={info[8]: .3f} "
            f"upper={info[9]: .3f}"
        )

    joint_ids = movable_joints(robot_id)

    if len(joint_ids) < 6:
        raise RuntimeError(
            f"Expected at least 6 movable joints, found {len(joint_ids)}."
        )

    joint_ids = joint_ids[:6]
    end_effector_link = p.getNumJoints(robot_id) - 1

    print()
    print("Movable joints:", joint_ids)
    print("End-effector link:", end_effector_link)

    # Let the model settle.
    for _ in range(120):
        p.stepSimulation()
        time.sleep(GUI_SLEEP_S)

    print()
    print("Moving to home configuration...")
    move_joints(
        robot_id,
        joint_ids,
        HOME,
        seconds=2.0,
    )

    # Draw target marker.
    target_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.025,
        rgbaColor=[1, 0, 0, 1],
    )

    p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=target_visual,
        basePosition=TARGET_POS,
    )

    print("Solving IK for target:", TARGET_POS)

    ik_solution = p.calculateInverseKinematics(
        robot_id,
        end_effector_link,
        TARGET_POS,
        maxNumIterations=250,
        residualThreshold=1e-5,
    )

    ik_targets = list(ik_solution[:6])

    print(
        "IK joint targets (deg):",
        [round(math.degrees(q), 1) for q in ik_targets],
    )

    move_joints(
        robot_id,
        joint_ids,
        ik_targets,
        seconds=3.0,
    )

    # Let final pose settle.
    for _ in range(240):
        p.stepSimulation()
        time.sleep(GUI_SLEEP_S)

    ee_state = p.getLinkState(
        robot_id,
        end_effector_link,
        computeForwardKinematics=True,
    )

    ee_pos = ee_state[4]

    error = math.dist(
        list(ee_pos),
        TARGET_POS,
    )

    print()
    print("=" * 80)
    print("UR5 TEST RESULT")
    print("=" * 80)
    print(
        "Target position:",
        [round(x, 4) for x in TARGET_POS],
    )
    print(
        "End-effector position:",
        [round(x, 4) for x in ee_pos],
    )
    print(
        f"Position error: {error:.6f} m"
    )

    if error <= 0.05:
        print("Result: SUCCESS")
    else:
        print(
            "Result: TARGET NOT REACHED WITHIN 5 CM. "
            "We will adjust the model/IK target next."
        )

    print()
    print("Close the PyBullet window to exit.")

    while p.isConnected():
        p.stepSimulation()
        time.sleep(GUI_SLEEP_S)


if __name__ == "__main__":
    main()
