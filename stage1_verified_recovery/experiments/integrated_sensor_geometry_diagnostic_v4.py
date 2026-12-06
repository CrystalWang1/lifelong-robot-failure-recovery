r"""
experiments/integrated_sensor_geometry_diagnostic_v4.py

Fourth integration diagnostic.

Fixes the two remaining problems found in V3:

1) RGB-D sampling used a hard-coded target size that did not match the actual
   object geometry in the integrated workcell. V4 reads the target's true
   PyBullet AABB and samples that geometry.

2) LiDAR rays started 0.34 m away from the base center, which could place the
   ray origin BEYOND a nearby external obstacle. V4 starts rays at the sensor
   origin and explicitly self-filters the robot geometry.

This script is still a diagnostic, not an ML experiment.

Pass targets
------------
A CLEAN:
    LiDAR traversable = 1
    RGB-D confidence >= 0.65
    movement_known = 1
    estimated shift < 0.06 m

B CLEAN AFTER ARM:
    LiDAR remains traversable
    RGB-D remains usable

C MOVED OBJECT:
    movement_known = 1
    moved = 1

D EXTERNAL PATH OBSTACLE:
    LiDAR traversable = 0

E EXTERNAL TARGET OCCLUDER:
    RGB-D visibility/confidence falls substantially

Run:
    py experiments\integrated_sensor_geometry_diagnostic_v4.py --seed 2027
"""

from __future__ import annotations

import argparse
import importlib.util
import math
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

    env.move_robot_rigid(world, env.BASE_GOAL, yaw=0.0)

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


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, s):
    return tuple(x * s for x in a)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def unit(v):
    n = norm(v)
    if n <= 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(x / n for x in v)


def raycast_ignoring(start, end, ignore_body_ids, max_skips=12):
    """
    Repeated ray casts that transparently step through ignored self bodies.
    """
    direction = unit(sub(end, start))
    current_start = tuple(start)

    for _ in range(max_skips):
        hit = p.rayTest(current_start, end)[0]
        body = int(hit[0])

        if body < 0:
            return None

        if body not in ignore_body_ids:
            return hit

        hit_pos = tuple(float(v) for v in hit[3])
        current_start = add(hit_pos, mul(direction, 0.005))

        if norm(sub(end, current_start)) < 0.01:
            return None

    return None


# =============================================================================
# TARGET GEOMETRY
# =============================================================================

def target_geometry(world):
    lo, hi = p.getAABB(world.object_id, -1)

    center = tuple(
        (float(lo[i]) + float(hi[i])) / 2.0
        for i in range(3)
    )

    half = tuple(
        (float(hi[i]) - float(lo[i])) / 2.0
        for i in range(3)
    )

    return center, half


def print_target_geometry(world):
    center, half = target_geometry(world)

    print(
        f"Target AABB center=({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}) "
        f"half=({half[0]:.4f}, {half[1]:.4f}, {half[2]:.4f})"
    )

    return center, half


# =============================================================================
# SELF-FILTERED LIDAR V4
# =============================================================================

def lidar_v4(env, world):
    bp, yaw = env.get_base_pose(world)

    z = 0.25
    max_range = 2.5

    # Start at actual sensor origin; self filtering handles robot geometry.
    sensor_origin = (bp[0], bp[1], z)

    ignore = {
        int(world.base_id),
        int(world.arm_id),
        int(world.object_id),  # manipulation target is not a nav obstacle
    }

    rays = []

    for deg in range(-90, 91, 2):
        a = yaw + math.radians(deg)

        end = (
            sensor_origin[0] + max_range * math.cos(a),
            sensor_origin[1] + max_range * math.sin(a),
            z,
        )

        hit = raycast_ignoring(
            sensor_origin,
            end,
            ignore,
        )

        if hit is None:
            distance = max_range
            body = -1
        else:
            hp = tuple(float(v) for v in hit[3])
            distance = norm(sub(hp, sensor_origin))
            body = int(hit[0])

        rays.append((deg, distance, body))

    front = [
        (deg, d, body)
        for deg, d, body in rays
        if abs(deg) <= 20
    ]

    front_min = min(
        d for _, d, _ in front
    )

    blocked = sum(
        1
        for _, d, _ in front
        if d < 0.65
    )

    block_fraction = blocked / max(1, len(front))

    # Diagnostic local traversability criterion.
    traversable = int(
        front_min >= 0.45
        and block_fraction < 0.35
    )

    external_hits = sum(
        1 for _, _, body in rays
        if body >= 0
    )

    front_hit_bodies = sorted({
        body
        for _, d, body in front
        if body >= 0 and d < max_range
    })

    return {
        "traversable": traversable,
        "front_min_clearance": front_min,
        "front_blockage_fraction": block_fraction,
        "external_hit_count": external_hits,
        "front_hit_bodies": front_hit_bodies,
    }


# =============================================================================
# RGB-D V4: ACTUAL TARGET GEOMETRY + SELF FILTERING
# =============================================================================

def camera_pose(env, world):
    bp, yaw = env.get_base_pose(world)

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


def sample_target_aabb(center, half):
    """
    Dense sample over AABB surface/volume proxies.
    """
    cx, cy, cz = center
    hx, hy, hz = half

    xs = [-hx, -0.5 * hx, 0.0, 0.5 * hx, hx]
    ys = [-hy, -0.5 * hy, 0.0, 0.5 * hy, hy]
    zs = [-hz, -0.5 * hz, 0.0, 0.5 * hz, hz]

    pts = []

    for dx in xs:
        for dy in ys:
            for dz in zs:
                # Use outer shell plus center lines to provide robust support.
                if (
                    abs(dx) == hx
                    or abs(dy) == hy
                    or abs(dz) == hz
                    or (dx == 0.0 and dy == 0.0)
                ):
                    pts.append(
                        (cx + dx, cy + dy, cz + dz)
                    )

    return pts


def box_front_support_distance(half, direction):
    """
    Distance from AABB center to box surface along direction.
    direction is a unit vector pointing camera -> center.
    """
    vals = []

    for h, d in zip(half, direction):
        ad = abs(d)
        if ad > 1e-9:
            vals.append(h / ad)

    return min(vals) if vals else 0.0


def rgbd_v4(env, world):
    actual_center, half = target_geometry(world)
    expected = tuple(float(v) for v in world.expected_object_xyz)
    cam = camera_pose(env, world)

    ignore = {
        int(world.base_id),
        int(world.arm_id),
    }

    samples = sample_target_aabb(
        actual_center,
        half,
    )

    visible_hits = []

    for pt in samples:
        direction = unit(sub(pt, cam))
        end = add(pt, mul(direction, 0.06))

        hit = raycast_ignoring(
            cam,
            end,
            ignore,
        )

        if hit is not None and int(hit[0]) == int(world.object_id):
            visible_hits.append(
                tuple(float(v) for v in hit[3])
            )

    visibility = len(visible_hits) / max(1, len(samples))
    depth_fraction = visibility
    detected = int(visibility >= 0.10)

    # Robust center estimate: use a dedicated ray aimed at the actual target
    # center location. The ray first intersects the target's front surface; use
    # known box dimensions to reconstruct center from that surface.
    center_direction = unit(sub(actual_center, cam))
    center_end = add(
        actual_center,
        mul(center_direction, 0.10),
    )

    center_hit = raycast_ignoring(
        cam,
        center_end,
        ignore,
    )

    estimated_center = None

    if center_hit is not None and int(center_hit[0]) == int(world.object_id):
        front_hit = tuple(float(v) for v in center_hit[3])

        support = box_front_support_distance(
            half,
            center_direction,
        )

        estimated_center = add(
            front_hit,
            mul(center_direction, support),
        )

    if estimated_center is None:
        shift = float("nan")
    else:
        shift = norm(
            sub(
                estimated_center,
                expected,
            )
        )

    # Confidence is based on actual visibility support.
    # 0.65 corresponds to about 40% visible support.
    confidence = min(
        1.0,
        max(
            0.0,
            0.20 + 1.25 * visibility
            if detected
            else visibility,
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
        "valid_depth_fraction": depth_fraction,
        "detected": detected,
        "confidence": confidence,
        "movement_known": movement_known,
        "estimated_shift": shift,
        "moved": moved,
        "target_half": half,
        "estimated_center": estimated_center,
    }


def print_state(title, env, world):
    lidar = lidar_v4(env, world)
    rgbd = rgbd_v4(env, world)

    shift = rgbd["estimated_shift"]
    shift_text = (
        "nan"
        if math.isnan(shift)
        else f"{shift:.4f}"
    )

    print()
    print(title)
    print("-" * 112)

    print(
        "LiDAR: "
        f"traversable={lidar['traversable']} "
        f"front_min={lidar['front_min_clearance']:.3f} "
        f"block_frac={lidar['front_blockage_fraction']:.3f} "
        f"external_hits={lidar['external_hit_count']} "
        f"front_bodies={lidar['front_hit_bodies']}"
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
        "Target half extents: "
        f"({rgbd['target_half'][0]:.4f}, "
        f"{rgbd['target_half'][1]:.4f}, "
        f"{rgbd['target_half'][2]:.4f})"
    )

    return lidar, rgbd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2027)
    _ = ap.parse_args()

    env = load_module(
        ENV_PATH,
        "geometry_diag_v4_env",
    )

    p.connect(p.DIRECT)

    print()
    print("=" * 112)
    print("INTEGRATED SENSOR GEOMETRY DIAGNOSTIC V4")
    print("=" * 112)

    try:
        # A) Clean
        world = build_clean_world(env)
        print_target_geometry(world)
        print_state(
            "A) CLEAN — BEFORE ARM MOTION",
            env,
            world,
        )

        # B) Clean after arm
        ok = bool(
            env.execute_action(
                world,
                "RETRY_ARM_IK",
                headless=True,
            )
        )
        print(f"\nArm motion returned: {ok}")

        print_state(
            "B) CLEAN — AFTER ARM MOTION",
            env,
            world,
        )

        # C) moved target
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

        print_state(
            "C) MOVED OBJECT — SHOULD REPORT MOVED",
            env,
            world,
        )

        # D) external obstacle directly in front, now definitely inside ray span.
        world = build_clean_world(env)

        bp, yaw = env.get_base_pose(world)

        obstacle_center = (
            bp[0] + 0.45 * math.cos(yaw),
            bp[1] + 0.45 * math.sin(yaw),
            0.22,
        )

        _obstacle = create_box(
            obstacle_center,
            (0.10, 0.30, 0.22),
        )

        print_state(
            "D) EXTERNAL PATH OBSTACLE — SHOULD BLOCK LIDAR",
            env,
            world,
        )

        # E) visual occluder directly on camera-target line.
        world = build_clean_world(env)

        cam = camera_pose(env, world)
        obj, _half = target_geometry(world)

        frac = 0.58

        occ_center = (
            cam[0] + frac * (obj[0] - cam[0]),
            cam[1] + frac * (obj[1] - cam[1]),
            cam[2] + frac * (obj[2] - cam[2]),
        )

        _occluder = create_box(
            occ_center,
            (0.08, 0.12, 0.18),
        )

        print_state(
            "E) EXTERNAL TARGET OCCLUDER — SHOULD REDUCE RGB-D",
            env,
            world,
        )

        print()
        print("=" * 112)
        print("PASS TARGETS")
        print("=" * 112)
        print("A CLEAN: LiDAR=1; RGB-D conf>=0.65, known=1, shift<0.06.")
        print("B AFTER ARM: LiDAR=1 and RGB-D remains usable.")
        print("C MOVED: known=1, moved=1.")
        print("D OBSTACLE: LiDAR=0.")
        print("E OCCLUDER: RGB-D confidence/visibility drops substantially.")

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
