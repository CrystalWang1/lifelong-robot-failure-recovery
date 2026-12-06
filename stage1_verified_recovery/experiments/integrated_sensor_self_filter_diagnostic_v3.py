r"""
experiments/integrated_sensor_self_filter_diagnostic_v3.py

Third integration diagnostic.

The previous diagnostic established:
  - RGB-D rays are heavily occluded by robot self-geometry even in a CLEAN scene.
  - LiDAR rays hit UR5 links after arm motion, creating false navigation blockage.

This V3 diagnostic explicitly SELF-FILTERS the mobile base, UR5 arm, and target
object for navigation sensing, and self-filters the robot for RGB-D target sensing.

It does NOT evaluate ML yet.

Goals
-----
1) Verify clean RGB-D becomes confident and low-bias.
2) Verify LiDAR remains clear before and after arm motion.
3) Verify a moved target is detected as moved.
4) Verify a real external obstacle is still detected.
5) Verify an external occluder still reduces RGB-D visibility.

Run:
    py experiments\integrated_sensor_self_filter_diagnostic_v3.py --seed 2027
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from pathlib import Path

import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def create_box(center_xyz, half_extents):
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents)
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center_xyz,
    )


def build_clean_world(env):
    world = env.make_world("OBJECT_MOVED")

    expected = tuple(
        float(v)
        for v in getattr(
            world,
            "expected_object_xyz",
            env.get_object_pos(world),
        )
    )

    p.resetBasePositionAndOrientation(
        world.object_id,
        expected,
        [0, 0, 0, 1],
    )

    env.move_robot_rigid(
        world,
        env.BASE_GOAL,
        yaw=0.0,
    )

    world.base_goal_xyz = env.BASE_GOAL
    world.active_route_goal = env.BASE_GOAL
    world.navigation_complete = True
    world.forced_ik_failure = False
    world.retry_remaining = 1
    world.persistent_block = False
    world.transient_block = False

    if world.obstacle_id is not None:
        try:
            p.removeBody(world.obstacle_id)
        except Exception:
            pass
        world.obstacle_id = None

    p.stepSimulation()
    return world


def vec_add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vec_mul(a, s):
    return tuple(x * s for x in a)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def unit(v):
    n = norm(v)
    if n <= 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(x / n for x in v)


def raycast_ignoring(start, end, ignore_body_ids, max_skips=8):
    """
    Raycast while transparently skipping selected robot/self bodies.

    Returns the first non-ignored hit tuple in standard PyBullet style,
    or None if no non-ignored body is hit.
    """
    direction = unit(vec_sub(end, start))
    current_start = tuple(start)

    for _ in range(max_skips):
        hit = p.rayTest(current_start, end)[0]
        body_id = int(hit[0])

        if body_id < 0:
            return None

        if body_id not in ignore_body_ids:
            return hit

        hit_pos = tuple(float(v) for v in hit[3])

        # Step slightly beyond ignored surface.
        current_start = vec_add(
            hit_pos,
            vec_mul(direction, 0.003),
        )

        if norm(vec_sub(end, current_start)) < 0.005:
            return None

    return None


# =============================================================================
# SELF-FILTERED LIDAR
# =============================================================================

def self_filtered_lidar(env, world, obstacle_ids=None):
    bp, yaw = env.get_base_pose(world)

    # Use a low planar LiDAR height that avoids the target/object and arm where possible.
    z = 0.25
    max_range = 2.5
    start_radius = 0.34

    # Ignore robot and workpiece for navigation sensing.
    ignore = {
        int(world.base_id),
        int(world.arm_id),
        int(world.object_id),
    }

    distances = []
    hit_external = 0

    for deg in range(-90, 91, 2):
        a = yaw + math.radians(deg)

        start = (
            bp[0] + start_radius * math.cos(a),
            bp[1] + start_radius * math.sin(a),
            z,
        )

        end = (
            bp[0] + max_range * math.cos(a),
            bp[1] + max_range * math.sin(a),
            z,
        )

        hit = raycast_ignoring(
            start,
            end,
            ignore,
        )

        if hit is None:
            d = max_range
        else:
            hp = tuple(float(v) for v in hit[3])
            d = norm(vec_sub(hp, start))
            hit_external += 1

        distances.append((deg, d))

    # Front +/- 20 degrees.
    front = [
        d for deg, d in distances
        if abs(deg) <= 20
    ]

    front_min = min(front) if front else max_range

    # Conservative blockage proxy for the diagnostic.
    blocked_rays = sum(
        1 for deg, d in distances
        if abs(deg) <= 20 and d < 0.65
    )

    front_count = sum(
        1 for deg, _ in distances
        if abs(deg) <= 20
    )

    blockage_fraction = (
        blocked_rays / front_count
        if front_count
        else 0.0
    )

    traversable = int(
        front_min >= 0.45
        and blockage_fraction < 0.35
    )

    return {
        "traversable": traversable,
        "front_min_clearance": front_min,
        "front_blockage_fraction": blockage_fraction,
        "external_hit_count": hit_external,
    }


# =============================================================================
# SELF-FILTERED RGB-D
# =============================================================================

def camera_pose(env, world):
    bp, yaw = env.get_base_pose(world)

    # High, slightly forward and lateral mount to reduce occlusion.
    forward = 0.10
    lateral = 0.22
    z = 0.88

    fx = math.cos(yaw)
    fy = math.sin(yaw)
    lx = -math.sin(yaw)
    ly = math.cos(yaw)

    return (
        bp[0] + forward * fx + lateral * lx,
        bp[1] + forward * fy + lateral * ly,
        z,
    )


def target_sample_points(center, half):
    """
    Sample the visible front/side volume of the target.
    """
    cx, cy, cz = center
    hx, hy, hz = half

    pts = []

    xs = [-hx, 0.0, hx]
    ys = [-hy, -0.5 * hy, 0.0, 0.5 * hy, hy]
    zs = [-hz, -0.5 * hz, 0.0, 0.5 * hz, hz]

    for dx in xs:
        for dy in ys:
            for dz in zs:
                pts.append(
                    (cx + dx, cy + dy, cz + dz)
                )

    return pts


def self_filtered_rgbd(env, world, external_occluder_ids=None):
    obj = tuple(float(v) for v in env.get_object_pos(world))
    expected = tuple(float(v) for v in world.expected_object_xyz)

    half = (0.06, 0.11, 0.16)
    cam = camera_pose(env, world)

    ignore = {
        int(world.base_id),
        int(world.arm_id),
    }

    points = target_sample_points(obj, half)

    visible_points = []
    depths = []

    for pt in points:
        # Extend ray slightly through target so target is the first relevant hit.
        direction = unit(vec_sub(pt, cam))
        end = vec_add(
            pt,
            vec_mul(direction, 0.08),
        )

        hit = raycast_ignoring(
            cam,
            end,
            ignore,
        )

        if hit is None:
            continue

        body_id = int(hit[0])

        if body_id == int(world.object_id):
            hp = tuple(float(v) for v in hit[3])
            visible_points.append(hp)
            depths.append(norm(vec_sub(hp, cam)))

    visibility = len(visible_points) / max(1, len(points))
    valid_depth_fraction = len(depths) / max(1, len(points))

    detected = int(visibility >= 0.10)

    # Reconstruct object center from the known proxy half-extent along x.
    # This mirrors the earlier V3 correction.
    if visible_points:
        mean_x = sum(pt[0] for pt in visible_points) / len(visible_points)
        mean_y = sum(pt[1] for pt in visible_points) / len(visible_points)
        mean_z = sum(pt[2] for pt in visible_points) / len(visible_points)

        # Camera is on lower-x side of object in this workcell.
        est_center = (
            mean_x + half[0],
            mean_y,
            mean_z,
        )

        shift = math.sqrt(
            (est_center[0] - expected[0]) ** 2
            + (est_center[1] - expected[1]) ** 2
            + (est_center[2] - expected[2]) ** 2
        )
    else:
        shift = float("nan")

    # Confidence: intentionally simple and calibrated to visibility/support.
    confidence = max(
        0.0,
        min(
            1.0,
            0.55 * visibility
            + 0.45 * valid_depth_fraction,
        ),
    )

    movement_known = int(
        detected
        and confidence >= 0.65
        and not math.isnan(shift)
    )

    moved = (
        int(shift >= 0.06)
        if movement_known
        else -1
    )

    return {
        "camera_xyz": cam,
        "visibility": visibility,
        "valid_depth_fraction": valid_depth_fraction,
        "detected": detected,
        "confidence": confidence,
        "movement_known": movement_known,
        "estimated_shift": shift,
        "moved": moved,
    }


def print_sensor_state(title, env, world):
    lidar = self_filtered_lidar(env, world)
    rgbd = self_filtered_rgbd(env, world)

    shift = rgbd["estimated_shift"]
    shift_text = (
        "nan"
        if math.isnan(shift)
        else f"{shift:.4f}"
    )

    print()
    print(title)
    print("-" * 108)
    print(
        "LiDAR: "
        f"traversable={lidar['traversable']} "
        f"front_min={lidar['front_min_clearance']:.3f} "
        f"block_frac={lidar['front_blockage_fraction']:.3f} "
        f"external_hits={lidar['external_hit_count']}"
    )
    print(
        "RGB-D: "
        f"vis={rgbd['visibility']:.3f} "
        f"depth={rgbd['valid_depth_fraction']:.3f} "
        f"det={rgbd['detected']} "
        f"conf={rgbd['confidence']:.3f} "
        f"known={rgbd['movement_known']} "
        f"shift={shift_text} "
        f"moved={rgbd['moved']}"
    )
    print(
        f"Camera mount: "
        f"x={rgbd['camera_xyz'][0]:.3f}, "
        f"y={rgbd['camera_xyz'][1]:.3f}, "
        f"z={rgbd['camera_xyz'][2]:.3f}"
    )

    return lidar, rgbd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    env = load_module(
        ENV_PATH,
        "self_filter_diag_env",
    )

    p.connect(p.DIRECT)

    print()
    print("=" * 108)
    print("INTEGRATED SENSOR SELF-FILTER DIAGNOSTIC V3")
    print("=" * 108)

    try:
        # ---------------------------------------------------------------------
        # Clean
        # ---------------------------------------------------------------------
        world = build_clean_world(env)
        print_sensor_state(
            "A) CLEAN — BEFORE ARM MOTION",
            env,
            world,
        )

        ok = bool(
            env.execute_action(
                world,
                "RETRY_ARM_IK",
                headless=True,
            )
        )

        print(f"\nArm motion returned: {ok}")

        print_sensor_state(
            "B) CLEAN — AFTER ARM MOTION",
            env,
            world,
        )

        # ---------------------------------------------------------------------
        # Moved object
        # ---------------------------------------------------------------------
        world = build_clean_world(env)

        expected = tuple(world.expected_object_xyz)
        moved = (
            expected[0] + 0.04,
            expected[1] + 0.14,
            expected[2],
        )

        p.resetBasePositionAndOrientation(
            world.object_id,
            moved,
            [0, 0, 0, 1],
        )

        print_sensor_state(
            "C) MOVED OBJECT — SHOULD REPORT MOVED",
            env,
            world,
        )

        # ---------------------------------------------------------------------
        # External path obstacle
        # ---------------------------------------------------------------------
        world = build_clean_world(env)

        obstacle = create_box(
            (0.95, 0.0, 0.22),
            (0.12, 0.30, 0.22),
        )

        print_sensor_state(
            "D) EXTERNAL PATH OBSTACLE — SHOULD BLOCK LIDAR",
            env,
            world,
        )

        # ---------------------------------------------------------------------
        # External visual occluder
        # ---------------------------------------------------------------------
        world = build_clean_world(env)

        cam = camera_pose(env, world)
        obj = env.get_object_pos(world)

        frac = 0.60

        occ = (
            cam[0] + frac * (obj[0] - cam[0]),
            cam[1] + frac * (obj[1] - cam[1]),
            cam[2] + frac * (obj[2] - cam[2]),
        )

        occluder = create_box(
            occ,
            (0.075, 0.11, 0.18),
        )

        print_sensor_state(
            "E) EXTERNAL TARGET OCCLUDER — SHOULD REDUCE RGB-D",
            env,
            world,
        )

        print()
        print("=" * 108)
        print("TARGET PASS CONDITIONS")
        print("=" * 108)
        print("A CLEAN: RGB-D confidence >= 0.65, known=1, shift < 0.06; LiDAR traversable=1.")
        print("B AFTER ARM: LiDAR should remain traversable=1; RGB-D should remain usable.")
        print("C MOVED OBJECT: known=1 and moved=1.")
        print("D PATH OBSTACLE: LiDAR traversable=0.")
        print("E OCCLUDER: RGB-D confidence/visibility should fall substantially.")

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
