r"""
experiments/mir250_ur5_dynamic_pybullet_recovery.py

Phase 2: Dynamic visual PyBullet validation for the full 8-action recovery space (v4).

What this does
--------------
Instead of symbolically forcing the next state, this script:
    1. Observes the current PyBullet world.
    2. Constructs a RecoveryState from measurements.
    3. Chooses ONE recovery action using a deterministic rule policy.
    4. Physically executes that action in PyBullet.
    5. Re-observes the changed world.
    6. Repeats until success or safe abort.

Default mode is GUI so the recovery can be watched visually.

Nine validation scenarios cover all eight recovery actions:
    PATH_BLOCKED_PLUS_OBJECT_MOVED
    ARM_UNREACHABLE_PLUS_OBJECT_MOVED
    BASE_POSE_ERROR
    IK_FAILURE
    TRANSIENT_MOTION_BLOCK
    PERCEPTION_UNCERTAIN
    PERSISTENT_BLOCK_NO_ALTERNATIVE
    OBJECT_MOVED
    TRIPLE_FAILURE_NAV_ARM_OBJECT

Run all three:
    py experiments\mir250_ur5_dynamic_pybullet_recovery.py

Run one:
    py experiments\mir250_ur5_dynamic_pybullet_recovery.py --scenario PATH_BLOCKED_PLUS_OBJECT_MOVED

Headless quick test:
    py experiments\mir250_ur5_dynamic_pybullet_recovery.py --headless

Notes
-----
- This is still a proxy MiR250 + UR5 validation environment.
- The base and arm geometry are simplified.
- State variables are now measured from the simulator rather than manually set.
- Higher-fidelity robot assets can replace the proxies later without changing
  the recovery-policy interface.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pybullet as p
import pybullet_data


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UR5_PROXY = PROJECT_ROOT / "models" / "generated" / "ur5_proxy.urdf"

SCENARIOS = [
    "PATH_BLOCKED_PLUS_OBJECT_MOVED",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
    "BASE_POSE_ERROR",
    "IK_FAILURE",
    "TRANSIENT_MOTION_BLOCK",
    "PERCEPTION_UNCERTAIN",
    "PERSISTENT_BLOCK_NO_ALTERNATIVE",
    "OBJECT_MOVED",
    "TRIPLE_FAILURE_NAV_ARM_OBJECT",
]

BASE_GOAL = (0.72, 0.00, 0.10)
BASE_START = (0.00, 0.00, 0.10)

BASE_XY_TOL = 0.06
BASE_YAW_TOL_DEG = 6.0
OBJECT_MOVED_TOL = 0.05

# Approximate reach envelope for the proxy UR5.
ARM_REACH_MIN = 0.18
ARM_REACH_MAX = 0.72

SIM_DT = 1.0 / 120.0


# =============================================================================
# DATA TYPES
# =============================================================================

@dataclass
class RecoveryState:
    scenario_family: str

    base_at_pose: bool
    base_xy_error_m: float
    base_yaw_error_deg: float

    path_blocked: bool
    alternate_path_available: bool

    object_detected: bool
    perception_confident: bool
    object_displaced: bool
    object_displacement_m: float

    arm_reachable: bool
    ik_feasible: bool

    motion_blocked: bool
    motion_blocked_transient: bool
    motion_blocked_persistent: bool

    retry_remaining: int


@dataclass
class World:
    scenario: str
    base_id: int
    arm_id: int
    object_id: int
    obstacle_id: Optional[int]

    expected_object_xyz: tuple
    base_goal_xyz: tuple

    retry_remaining: int = 1
    perception_confident: bool = True
    object_detected: bool = True

    transient_block: bool = False
    persistent_block: bool = False

    active_route_goal: Optional[tuple] = None
    last_replan_waypoint: Optional[tuple] = None
    navigation_complete: bool = False
    forced_ik_failure: bool = False


# =============================================================================
# SMALL HELPERS
# =============================================================================

def yaw_to_quat(yaw_rad: float):
    return p.getQuaternionFromEuler([0.0, 0.0, yaw_rad])


def quat_to_yaw(q):
    return p.getEulerFromQuaternion(q)[2]


def wrap_angle_deg(deg: float):
    while deg > 180.0:
        deg -= 360.0
    while deg < -180.0:
        deg += 360.0
    return deg


def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist3d(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2
        + (a[1] - b[1]) ** 2
        + (a[2] - b[2]) ** 2
    )


def step_sim(n=1):
    for _ in range(n):
        p.stepSimulation()


def sleep_visual(seconds: float, headless: bool):
    if headless:
        return
    t0 = time.time()
    while time.time() - t0 < seconds:
        p.stepSimulation()
        time.sleep(SIM_DT)


# =============================================================================
# PROXY ROBOT / WORLD CREATION
# =============================================================================

def make_box(half_extents, mass, pos, rgba):
    col = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )
    vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=rgba,
    )
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos,
    )


def create_base():
    # Simplified MiR250 proxy.
    return make_box(
        half_extents=[0.28, 0.20, 0.10],
        mass=0.0,
        pos=BASE_START,
        rgba=[0.20, 0.45, 0.80, 1.0],
    )


def create_arm(base_xyz):
    if not UR5_PROXY.exists():
        raise FileNotFoundError(
            f"\nUR5 proxy not found:\n  {UR5_PROXY}\n\n"
            "Run your earlier UR5 proxy generation/test script first so that "
            "models/generated/ur5_proxy.urdf exists."
        )

    arm_mount = [base_xyz[0], base_xyz[1], base_xyz[2] + 0.18]

    return p.loadURDF(
        str(UR5_PROXY),
        basePosition=arm_mount,
        baseOrientation=yaw_to_quat(0.0),
        useFixedBase=True,
    )


def create_target(pos):
    col = p.createCollisionShape(
        p.GEOM_SPHERE,
        radius=0.045,
    )
    vis = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.045,
        rgbaColor=[0.90, 0.20, 0.20, 1.0],
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos,
    )


def create_obstacle(pos):
    return make_box(
        half_extents=[0.11, 0.22, 0.22],
        mass=0.0,
        pos=pos,
        rgba=[0.35, 0.35, 0.35, 1.0],
    )


def move_robot_rigid(world: World, xyz, yaw=0.0):
    """
    Move the base and arm together as a rigid mobile-manipulator proxy.
    """
    p.resetBasePositionAndOrientation(
        world.base_id,
        xyz,
        yaw_to_quat(yaw),
    )

    arm_mount = [
        xyz[0],
        xyz[1],
        xyz[2] + 0.18,
    ]

    p.resetBasePositionAndOrientation(
        world.arm_id,
        arm_mount,
        yaw_to_quat(yaw),
    )

    step_sim(2)


def make_world(scenario: str):
    p.resetSimulation()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0.0, 0.0, -9.81)
    p.setTimeStep(SIM_DT)

    p.loadURDF("plane.urdf")

    base_id = create_base()
    arm_id = create_arm(BASE_START)

    expected = (1.05, 0.15, 0.52)
    actual = expected
    obstacle_id = None

    # Scenarios are intentionally constructed so that the current rule policy's
    # FIRST recovery action covers the full 8-action vocabulary.
    if scenario == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        actual = (1.05, 0.29, 0.52)
        obstacle_id = create_obstacle((0.38, 0.0, 0.22))

    elif scenario == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        actual = (1.48, 0.33, 0.52)

    elif scenario == "BASE_POSE_ERROR":
        actual = expected

    elif scenario == "IK_FAILURE":
        actual = expected

    elif scenario == "TRANSIENT_MOTION_BLOCK":
        actual = expected

    elif scenario == "PERCEPTION_UNCERTAIN":
        actual = expected

    elif scenario == "PERSISTENT_BLOCK_NO_ALTERNATIVE":
        actual = expected
        obstacle_id = create_obstacle((0.38, 0.0, 0.22))

    elif scenario == "OBJECT_MOVED":
        actual = (1.05, 0.27, 0.52)

    elif scenario == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        actual = (1.48, 0.33, 0.52)
        obstacle_id = create_obstacle((0.37, 0.0, 0.22))

    else:
        raise ValueError(scenario)

    object_id = create_target(actual)

    nav_complete = scenario in {
        "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
        "BASE_POSE_ERROR",
        "IK_FAILURE",
        "TRANSIENT_MOTION_BLOCK",
        "PERCEPTION_UNCERTAIN",
        "OBJECT_MOVED",
    }

    world = World(
        scenario=scenario,
        base_id=base_id,
        arm_id=arm_id,
        object_id=object_id,
        obstacle_id=obstacle_id,
        expected_object_xyz=expected,
        base_goal_xyz=BASE_GOAL,
        retry_remaining=1,
        perception_confident=True,
        object_detected=True,
        active_route_goal=BASE_GOAL,
        navigation_complete=nav_complete,
        forced_ik_failure=False,
    )

    if scenario in {
        "PATH_BLOCKED_PLUS_OBJECT_MOVED",
        "PERSISTENT_BLOCK_NO_ALTERNATIVE",
        "TRIPLE_FAILURE_NAV_ARM_OBJECT",
    }:
        move_robot_rigid(world, BASE_START)

    elif scenario == "BASE_POSE_ERROR":
        # Arrived, but outside base pose tolerance.
        move_robot_rigid(
            world,
            (BASE_GOAL[0] - 0.14, BASE_GOAL[1] + 0.08, BASE_GOAL[2]),
            yaw=math.radians(10.0),
        )

    else:
        move_robot_rigid(world, BASE_GOAL)

    if scenario == "IK_FAILURE":
        world.forced_ik_failure = True
        world.retry_remaining = 1

    elif scenario == "TRANSIENT_MOTION_BLOCK":
        world.transient_block = True
        world.retry_remaining = 1

    elif scenario == "PERCEPTION_UNCERTAIN":
        world.object_detected = False
        world.perception_confident = False

    elif scenario == "PERSISTENT_BLOCK_NO_ALTERNATIVE":
        world.persistent_block = True
        world.retry_remaining = 0

    return world


# =============================================================================
# STATE OBSERVATION FROM PYBULLET
# =============================================================================

def get_base_pose(world: World):
    pos, orn = p.getBasePositionAndOrientation(world.base_id)
    return pos, quat_to_yaw(orn)


def get_object_pos(world: World):
    pos, _ = p.getBasePositionAndOrientation(world.object_id)
    return pos


def arm_base_pos(world: World):
    pos, _ = p.getBasePositionAndOrientation(world.arm_id)
    return pos


def end_effector_link_index(arm_id: int):
    # Last link works for the generated 6-DOF proxy used in this project.
    return p.getNumJoints(arm_id) - 1


def movable_joint_indices(arm_id: int):
    ids = []
    for j in range(p.getNumJoints(arm_id)):
        info = p.getJointInfo(arm_id, j)
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            ids.append(j)
    return ids


def check_ik_feasible(world: World, target_xyz):
    """
    Calculate IK, apply it temporarily, measure EE error, then restore joints.
    """
    joints = movable_joint_indices(world.arm_id)
    if not joints:
        return False

    ee = end_effector_link_index(world.arm_id)

    current = [
        p.getJointState(world.arm_id, j)[0]
        for j in joints
    ]

    try:
        sol = p.calculateInverseKinematics(
            world.arm_id,
            ee,
            target_xyz,
            maxNumIterations=150,
            residualThreshold=1e-4,
        )

        for idx, j in enumerate(joints):
            if idx < len(sol):
                p.resetJointState(
                    world.arm_id,
                    j,
                    sol[idx],
                )

        step_sim(2)

        ee_pos = p.getLinkState(
            world.arm_id,
            ee,
            computeForwardKinematics=True,
        )[4]

        err = dist3d(ee_pos, target_xyz)

        feasible = err <= 0.08

    except Exception:
        feasible = False

    finally:
        for j, q in zip(joints, current):
            p.resetJointState(world.arm_id, j, q)

        step_sim(1)

    return feasible


def segment_intersects_obstacle(world: World, start_xy, goal_xy):
    """
    Dynamic line-of-sight path blockage check using PyBullet ray testing.
    The ray is above the ground but intersects the box obstacle.
    """
    if world.obstacle_id is None:
        return False

    ray_z = 0.18

    hit = p.rayTest(
        [start_xy[0], start_xy[1], ray_z],
        [goal_xy[0], goal_xy[1], ray_z],
    )[0]

    return hit[0] == world.obstacle_id


def observe_state(world: World):
    base_pos, base_yaw = get_base_pose(world)
    obj = get_object_pos(world)

    xy_err = dist2d(base_pos, world.base_goal_xyz)
    yaw_err = abs(
        wrap_angle_deg(
            math.degrees(base_yaw)
        )
    )

    geometrically_at_pose = (
        xy_err <= BASE_XY_TOL
        and yaw_err <= BASE_YAW_TOL_DEG
    )

    # During normal navigation, being away from the goal is not itself a
    # BASE_POSE_ERROR. That failure is meaningful only after navigation
    # has completed / the robot is expected to be at its manipulation pose.
    base_at_pose = geometrically_at_pose if world.navigation_complete else True

    object_disp = dist3d(
        obj,
        world.expected_object_xyz,
    )

    object_displaced = (
        object_disp > OBJECT_MOVED_TOL
    )

    # We use the currently intended navigation destination to detect blockage.
    goal = (
        world.active_route_goal
        if world.active_route_goal is not None
        else world.base_goal_xyz
    )

    path_blocked = segment_intersects_obstacle(
        world,
        base_pos,
        goal,
    )

    # For this proxy, an alternate route is available if blockage is not
    # deliberately persistent.
    alternate_path_available = (
        path_blocked
        and not world.persistent_block
    )

    arm_origin = arm_base_pos(world)

    reach_distance = dist3d(
        arm_origin,
        obj,
    )

    geometric_arm_reachable = (
        ARM_REACH_MIN
        <= reach_distance
        <= ARM_REACH_MAX
    )

    # Arm reachability is always measured from the robot's CURRENT base pose.
    # This is a physical state variable, not a claim that arm recovery should
    # be attempted before higher-priority navigation recovery. The policy
    # still resolves PATH_BLOCKED first.
    arm_reachable = geometric_arm_reachable

    ik_feasible = False
    if arm_reachable:
        if world.forced_ik_failure:
            ik_feasible = False
        else:
            ik_feasible = check_ik_feasible(
                world,
                obj,
            )

    return RecoveryState(
        scenario_family=world.scenario,

        base_at_pose=base_at_pose,
        base_xy_error_m=xy_err,
        base_yaw_error_deg=yaw_err,

        path_blocked=path_blocked,
        alternate_path_available=alternate_path_available,

        object_detected=world.object_detected,
        perception_confident=world.perception_confident,
        object_displaced=object_displaced,
        object_displacement_m=object_disp,

        arm_reachable=arm_reachable,
        ik_feasible=ik_feasible,

        motion_blocked=(
            world.transient_block
            or world.persistent_block
        ),
        motion_blocked_transient=world.transient_block,
        motion_blocked_persistent=world.persistent_block,

        retry_remaining=world.retry_remaining,
    )


# =============================================================================
# CLOSED-LOOP RULE POLICY
# =============================================================================

def active_failures(s: RecoveryState):
    failures = []

    if not s.perception_confident or not s.object_detected:
        failures.append("PERCEPTION_UNCERTAIN")

    if s.path_blocked:
        failures.append("PATH_BLOCKED")

    if not s.base_at_pose:
        failures.append("BASE_POSE_ERROR")

    if not s.arm_reachable:
        failures.append("ARM_UNREACHABLE")

    elif not s.ik_feasible:
        failures.append("IK_FAILURE")

    if s.motion_blocked_persistent:
        failures.append("PERSISTENT_MOTION_BLOCK")

    elif s.motion_blocked_transient:
        failures.append("TRANSIENT_MOTION_BLOCK")

    if s.object_displaced:
        failures.append("OBJECT_MOVED")

    return failures


def choose_action(s: RecoveryState):
    if not s.perception_confident or not s.object_detected:
        return "SEARCH_AND_REOBSERVE"

    if (
        s.motion_blocked_persistent
        and not s.alternate_path_available
    ):
        return "ABORT_SAFE"

    if s.path_blocked:
        if s.alternate_path_available:
            return "REPLAN_BASE_PATH"
        return "ABORT_SAFE"

    if s.motion_blocked:
        if (
            s.motion_blocked_transient
            and s.retry_remaining > 0
        ):
            return "RETRY_MOTION"
        return "ABORT_SAFE"

    # If the robot is still in navigation phase and the route is now clear,
    # proceed to the nominal manipulation pose. We keep CORRECT_BASE_POSE as
    # the existing high-level action label so the action vocabulary stays fixed.
    if not s.path_blocked and not s.base_at_pose:
        return "CORRECT_BASE_POSE"

    if not s.arm_reachable:
        return "MOVE_BASE_TO_MANIPULATION_POSE"

    if not s.ik_feasible:
        if s.retry_remaining > 0:
            return "RETRY_ARM_IK"
        return "ABORT_SAFE"

    if not s.base_at_pose:
        return "CORRECT_BASE_POSE"

    if s.object_displaced:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    return "CONTINUE"


def task_complete(s: RecoveryState):
    return (
        s.base_at_pose
        and not s.path_blocked
        and s.object_detected
        and s.perception_confident
        and s.arm_reachable
        and s.ik_feasible
        and not s.motion_blocked
        and not s.object_displaced
    )


# =============================================================================
# VISUALIZATION
# =============================================================================

def clear_debug():
    p.removeAllUserDebugItems()


def show_status(world: World, step_no: int, s: RecoveryState, action: str):
    clear_debug()

    base_pos, _ = get_base_pose(world)

    text = (
        f"Scenario: {world.scenario}\n"
        f"Step: {step_no}\n"
        f"Failures: {', '.join(active_failures(s)) or 'NONE'}\n"
        f"Selected action: {action}\n"
        f"Base error: {s.base_xy_error_m:.3f} m\n"
        f"Object displacement: {s.object_displacement_m:.3f} m"
    )

    p.addUserDebugText(
        text,
        [base_pos[0] - 0.40, base_pos[1] + 0.48, 1.05],
        textColorRGB=[0.05, 0.05, 0.05],
        textSize=1.35,
        lifeTime=0,
    )

    # Goal marker.
    p.addUserDebugLine(
        [world.base_goal_xyz[0] - 0.08, world.base_goal_xyz[1], 0.01],
        [world.base_goal_xyz[0] + 0.08, world.base_goal_xyz[1], 0.01],
        [0.0, 0.8, 0.0],
        4.0,
    )

    p.addUserDebugLine(
        [world.base_goal_xyz[0], world.base_goal_xyz[1] - 0.08, 0.01],
        [world.base_goal_xyz[0], world.base_goal_xyz[1] + 0.08, 0.01],
        [0.0, 0.8, 0.0],
        4.0,
    )

    # Expected object marker.
    ex = world.expected_object_xyz

    p.addUserDebugLine(
        [ex[0] - 0.05, ex[1], ex[2]],
        [ex[0] + 0.05, ex[1], ex[2]],
        [0.1, 0.7, 0.1],
        3.0,
    )

    p.addUserDebugLine(
        [ex[0], ex[1] - 0.05, ex[2]],
        [ex[0], ex[1] + 0.05, ex[2]],
        [0.1, 0.7, 0.1],
        3.0,
    )


# =============================================================================
# MOTION EXECUTION
# =============================================================================

def interpolate_robot_motion(
    world: World,
    start,
    goal,
    headless,
    seconds=1.7,
):
    steps = max(
        1,
        int(seconds / SIM_DT),
    )

    for i in range(1, steps + 1):
        a = i / steps

        xyz = [
            start[0] + a * (goal[0] - start[0]),
            start[1] + a * (goal[1] - start[1]),
            start[2] + a * (goal[2] - start[2]),
        ]

        move_robot_rigid(
            world,
            xyz,
            yaw=0.0,
        )

        if not headless:
            time.sleep(SIM_DT)


def move_robot_to(
    world: World,
    target_xyz,
    headless,
    seconds=1.7,
):
    start, _ = get_base_pose(world)

    interpolate_robot_motion(
        world,
        start,
        target_xyz,
        headless,
        seconds=seconds,
    )


def execute_replan_base_path(world: World, headless: bool):
    """
    Move visibly to an offset waypoint that goes around the obstacle.
    The next closed-loop observation determines what still needs recovery.
    """
    base_pos, _ = get_base_pose(world)

    obstacle_y = 0.0

    # Pick a waypoint to one side of the obstacle.
    waypoint = (
        0.44,
        obstacle_y + 0.48,
        base_pos[2],
    )

    world.last_replan_waypoint = waypoint
    world.active_route_goal = waypoint

    move_robot_to(
        world,
        waypoint,
        headless,
        seconds=1.6,
    )

    # Continue from the bypass waypoint to the nominal manipulation pose.
    # This is still physical PyBullet execution; the resulting state is observed
    # again afterward.
    world.active_route_goal = world.base_goal_xyz

    move_robot_to(
        world,
        world.base_goal_xyz,
        headless,
        seconds=1.5,
    )

    world.navigation_complete = True


def execute_correct_base_pose(world: World, headless: bool):
    # If direct line from current location to goal is still blocked,
    # first use a safe offset point.
    base_pos, _ = get_base_pose(world)

    if segment_intersects_obstacle(
        world,
        base_pos,
        world.base_goal_xyz,
    ):
        via = (
            max(base_pos[0], 0.48),
            0.48,
            base_pos[2],
        )
        move_robot_to(
            world,
            via,
            headless,
            seconds=1.0,
        )

    move_robot_to(
        world,
        world.base_goal_xyz,
        headless,
        seconds=1.6,
    )
    world.navigation_complete = True


def manipulation_pose_for_object(world: World):
    obj = get_object_pos(world)

    # Stand off from the object toward the negative-x side.
    return (
        obj[0] - 0.42,
        obj[1] - 0.04,
        BASE_GOAL[2],
    )


def execute_move_base_to_manipulation_pose(world: World, headless: bool):
    target = manipulation_pose_for_object(world)

    base_pos, _ = get_base_pose(world)

    # If obstacle still blocks direct motion, visibly route around it.
    if segment_intersects_obstacle(
        world,
        base_pos,
        target,
    ):
        via = (
            0.45,
            0.48,
            base_pos[2],
        )

        move_robot_to(
            world,
            via,
            headless,
            seconds=1.0,
        )

    move_robot_to(
        world,
        target,
        headless,
        seconds=1.8,
    )

    # In the dynamic version, the manipulation pose becomes the active
    # desired base pose. This avoids treating deliberate repositioning
    # as a remaining BASE_POSE_ERROR.
    world.base_goal_xyz = target
    world.active_route_goal = target
    world.navigation_complete = True


def execute_arm_to_object(world: World, headless: bool):
    target = get_object_pos(world)

    joints = movable_joint_indices(world.arm_id)
    ee = end_effector_link_index(world.arm_id)

    sol = p.calculateInverseKinematics(
        world.arm_id,
        ee,
        target,
        maxNumIterations=200,
        residualThreshold=1e-4,
    )

    current = [
        p.getJointState(
            world.arm_id,
            j,
        )[0]
        for j in joints
    ]

    duration = 2.0
    steps = max(
        1,
        int(duration / SIM_DT),
    )

    for k in range(1, steps + 1):
        a = k / steps

        for idx, j in enumerate(joints):
            if idx >= len(sol):
                continue

            q = (
                current[idx]
                + a * (sol[idx] - current[idx])
            )

            p.resetJointState(
                world.arm_id,
                j,
                q,
            )

        p.stepSimulation()

        if not headless:
            time.sleep(SIM_DT)

    ee_pos = p.getLinkState(
        world.arm_id,
        ee,
        computeForwardKinematics=True,
    )[4]

    err = dist3d(
        ee_pos,
        target,
    )

    # If the arm physically reaches the observed object, that object's
    # current position is now accepted as the task target.
    if err <= 0.08:
        world.expected_object_xyz = tuple(target)

    return err


def execute_retry_ik(world: World, headless: bool):
    world.retry_remaining = max(
        0,
        world.retry_remaining - 1,
    )

    # The retry represents changing seed / IK branch / solver attempt.
    # Clear the injected first-attempt failure, then physically execute IK.
    world.forced_ik_failure = False

    return execute_arm_to_object(
        world,
        headless,
    )


def execute_action(world: World, action: str, headless: bool):
    if action == "REPLAN_BASE_PATH":
        execute_replan_base_path(
            world,
            headless,
        )
        return True

    if action == "CORRECT_BASE_POSE":
        execute_correct_base_pose(
            world,
            headless,
        )
        return True

    if action == "MOVE_BASE_TO_MANIPULATION_POSE":
        execute_move_base_to_manipulation_pose(
            world,
            headless,
        )
        return True

    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        err = execute_arm_to_object(
            world,
            headless,
        )
        print(
            f"    End-effector error after arm recovery: {err:.4f} m"
        )
        return err <= 0.08

    if action == "RETRY_ARM_IK":
        err = execute_retry_ik(
            world,
            headless,
        )
        print(
            f"    End-effector error after IK retry: {err:.4f} m"
        )
        return err <= 0.08

    if action == "RETRY_MOTION":
        world.retry_remaining = max(
            0,
            world.retry_remaining - 1,
        )
        world.transient_block = False
        return True

    if action == "SEARCH_AND_REOBSERVE":
        world.object_detected = True
        world.perception_confident = True
        return True

    if action == "ABORT_SAFE":
        return True

    if action == "CONTINUE":
        return True

    raise ValueError(action)


# =============================================================================
# SCENARIO LOOP
# =============================================================================

def print_state(step_no, s, action):
    print()
    print(
        f"Step {step_no}: "
        f"failures={active_failures(s)}"
    )
    print(
        f"  base_error={s.base_xy_error_m:.3f} m | "
        f"path_blocked={s.path_blocked} | "
        f"arm_reachable={s.arm_reachable} | "
        f"ik_feasible={s.ik_feasible}"
    )
    print(
        f"  object_displacement={s.object_displacement_m:.3f} m | "
        f"retry_remaining={s.retry_remaining}"
    )
    print(
        f"  selected_action={action}"
    )


def run_scenario(
    scenario: str,
    headless: bool,
    pause_s: float,
    max_steps: int,
):
    world = make_world(
        scenario,
    )

    print()
    print("=" * 92)
    print(
        f"DYNAMIC PYBULLET RECOVERY: {scenario}"
    )
    print("=" * 92)

    if not headless:
        p.resetDebugVisualizerCamera(
            cameraDistance=2.35,
            cameraYaw=45,
            cameraPitch=-34,
            cameraTargetPosition=[
                0.65,
                0.10,
                0.25,
            ],
        )

    sleep_visual(
        1.0,
        headless,
    )

    for step_no in range(
        1,
        max_steps + 1,
    ):
        s = observe_state(
            world,
        )

        if task_complete(s):
            show_status(
                world,
                step_no,
                s,
                "SUCCESS",
            )
            print(
                "\nSUCCESS: task recovered."
            )
            sleep_visual(
                2.0,
                headless,
            )
            return True

        action = choose_action(
            s,
        )

        show_status(
            world,
            step_no,
            s,
            action,
        )

        print_state(
            step_no,
            s,
            action,
        )

        sleep_visual(
            pause_s,
            headless,
        )

        if action == "ABORT_SAFE":
            print(
                "\nSAFE ABORT."
            )
            sleep_visual(
                2.0,
                headless,
            )
            return False

        if action == "CONTINUE":
            print(
                "\nNo failure remains requiring recovery."
            )
            return task_complete(
                observe_state(world)
            )

        ok = execute_action(
            world,
            action,
            headless,
        )

        if not ok:
            print(
                "  Execution did not achieve the required physical tolerance."
            )

        sleep_visual(
            pause_s,
            headless,
        )

    final = observe_state(
        world,
    )

    success = task_complete(
        final,
    )

    print()
    print(
        "SUCCESS"
        if success
        else "MAX STEPS REACHED WITHOUT SUCCESS"
    )

    sleep_visual(
        2.0,
        headless,
    )

    return success


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        default="ALL",
        choices=["ALL"] + SCENARIOS,
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Use PyBullet DIRECT mode instead of GUI.",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=0.8,
        help="Visual pause between observe/act steps.",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    mode = (
        p.DIRECT
        if args.headless
        else p.GUI
    )

    client = p.connect(
        mode,
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    try:
        scenarios = (
            SCENARIOS
            if args.scenario == "ALL"
            else [args.scenario]
        )

        results = []

        for scenario in scenarios:
            success = run_scenario(
                scenario=scenario,
                headless=args.headless,
                pause_s=args.pause,
                max_steps=args.max_steps,
            )

            results.append(
                (scenario, success)
            )

            if (
                not args.headless
                and scenario != scenarios[-1]
            ):
                sleep_visual(
                    1.5,
                    False,
                )

        print()
        print("=" * 92)
        print("DYNAMIC VALIDATION SUMMARY")
        print("=" * 92)

        for scenario, success in results:
            print(
                f"{scenario:<40} "
                f"{'SUCCESS' if success else 'FAILED/ABORTED'}"
            )

        print()

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
