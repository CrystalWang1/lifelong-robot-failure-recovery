r"""
experiments/diagnose_integrated_sensor_mounting_v2.py

Second integration diagnostic.

The first diagnostic showed two concrete problems even in the CLEAN scene:
  1) RGB-D clean target: visibility ~0.20, confidence ~0.32, shift ~0.08 m.
  2) After arm motion, LiDAR suddenly sees a blockage in an otherwise empty scene.

This script isolates those two issues.

It does NOT train or evaluate ML.

Part A
------
Searches candidate RGB-D camera mount positions around the mobile base and
reports clean-scene:
  - visibility
  - perception confidence
  - movement-known flag
  - apparent target shift

Part B
------
Moves the arm using RETRY_ARM_IK and re-tests the best camera mounts.

Part C
------
Examines raw PyBullet ray hits before and after arm motion to identify which
body/link is causing LiDAR self-occlusion.

Run:
    py experiments\diagnose_integrated_sensor_mounting_v2.py --seed 2027
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"
RGBD_PATH = EXPERIMENTS_DIR / "rgbd_occlusion_sensor_grounding_study_v3.py"


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def body_name(body_id):
    try:
        info = p.getBodyInfo(body_id)
        raw = info[1] if len(info) > 1 else info[0]
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    except Exception:
        return "?"


def world_body_mapping(world):
    """
    Best-effort mapping from integer world attributes to active PyBullet body ids.
    """
    active = set(
        p.getBodyUniqueId(i)
        for i in range(p.getNumBodies())
    )

    mapping = defaultdict(list)

    try:
        attrs = vars(world)
    except Exception:
        attrs = {}

    for name, value in attrs.items():
        if isinstance(value, int) and value in active:
            mapping[value].append(name)

    return mapping


def print_body_inventory(world):
    mapping = world_body_mapping(world)

    print()
    print("ACTIVE PYBULLET BODIES")
    print("-" * 100)

    for i in range(p.getNumBodies()):
        bid = p.getBodyUniqueId(i)
        attrs = ",".join(mapping.get(bid, [])) or "-"
        print(
            f"body_id={bid:<4} "
            f"name={body_name(bid):<28} "
            f"world_attrs={attrs:<40} "
            f"num_joints={p.getNumJoints(bid)}"
        )


def camera_xyz_from_local_offset(env, world, forward, lateral, z):
    bp, yaw = env.get_base_pose(world)

    fx = math.cos(yaw)
    fy = math.sin(yaw)

    lx = -math.sin(yaw)
    ly = math.cos(yaw)

    return (
        bp[0] + forward * fx + lateral * lx,
        bp[1] + forward * fy + lateral * ly,
        z,
    )


def eval_camera(env, rgbd_mod, world, camera_xyz, rng):
    obj = env.get_object_pos(world)
    target_half = (0.06, 0.11, 0.16)

    obs = rgbd_mod.observe_target_rgbd(
        camera_xyz=camera_xyz,
        target_id=world.object_id,
        target_center=obj,
        target_half_extents=target_half,
        rng=rng,
        depth_noise_sigma=0.0,
        depth_dropout_prob=0.0,
    )

    perception = rgbd_mod.derive_perception_state(
        obs,
        nominal_target_xyz=world.expected_object_xyz,
        target_half_extents=target_half,
    )

    shift = perception["estimated_shift_m"]

    return {
        "camera_xyz": camera_xyz,
        "visibility": float(obs["visibility_fraction"]),
        "valid_depth": float(obs["valid_depth_fraction"]),
        "detected": int(perception["object_detected"]),
        "confidence": float(perception["perception_confidence"]),
        "movement_known": int(perception["movement_known"]),
        "shift": float(shift) if not math.isnan(shift) else float("nan"),
    }


def camera_search(env, rgbd_mod, world, seed):
    """
    Search plausible camera mount points.

    We intentionally include positions above and slightly forward/lateral of the
    base so the camera can see around the arm.
    """
    candidates = []

    forward_offsets = [-0.10, 0.00, 0.10, 0.18]
    lateral_offsets = [-0.28, -0.18, 0.00, 0.18, 0.28]
    heights = [0.62, 0.72, 0.82, 0.95, 1.08]

    idx = 0

    for fwd in forward_offsets:
        for lat in lateral_offsets:
            for z in heights:
                idx += 1
                rng = random.Random(seed + idx)

                xyz = camera_xyz_from_local_offset(
                    env,
                    world,
                    fwd,
                    lat,
                    z,
                )

                result = eval_camera(
                    env,
                    rgbd_mod,
                    world,
                    xyz,
                    rng,
                )

                result["forward"] = fwd
                result["lateral"] = lat
                result["z"] = z

                # Prefer:
                # 1) movement-known
                # 2) high confidence
                # 3) high visibility
                # 4) low clean-scene apparent shift
                shift_penalty = (
                    result["shift"]
                    if not math.isnan(result["shift"])
                    else 9.0
                )

                result["score"] = (
                    4.0 * result["movement_known"]
                    + 2.0 * result["confidence"]
                    + 1.5 * result["visibility"]
                    - 4.0 * shift_penalty
                )

                candidates.append(result)

    candidates.sort(
        key=lambda r: r["score"],
        reverse=True,
    )

    return candidates


def print_top_cameras(candidates, title, n=12):
    print()
    print(title)
    print("-" * 118)
    print(
        f"{'rank':>4} {'fwd':>6} {'lat':>6} {'z':>6} "
        f"{'vis':>7} {'conf':>7} {'known':>7} {'shift':>8} {'score':>8}"
    )

    for rank, r in enumerate(candidates[:n], start=1):
        shift = (
            "nan"
            if math.isnan(r["shift"])
            else f"{r['shift']:.4f}"
        )

        print(
            f"{rank:>4} "
            f"{r['forward']:>6.2f} "
            f"{r['lateral']:>6.2f} "
            f"{r['z']:>6.2f} "
            f"{r['visibility']:>7.3f} "
            f"{r['confidence']:>7.3f} "
            f"{r['movement_known']:>7d} "
            f"{shift:>8} "
            f"{r['score']:>8.3f}"
        )


def lidar_hit_distribution(env, world, z, start_radius=0.36, max_range=2.5):
    """
    Cast a simple 180-degree planar fan from just outside the base footprint.
    This is diagnostic only.

    Returns hit counts by (body_id, link_id).
    """
    bp, yaw = env.get_base_pose(world)

    starts = []
    ends = []

    for deg in range(-90, 91, 2):
        a = yaw + math.radians(deg)

        sx = bp[0] + start_radius * math.cos(a)
        sy = bp[1] + start_radius * math.sin(a)

        ex = bp[0] + max_range * math.cos(a)
        ey = bp[1] + max_range * math.sin(a)

        starts.append((sx, sy, z))
        ends.append((ex, ey, z))

    hits = p.rayTestBatch(starts, ends)

    counts = Counter()

    for h in hits:
        body_id = int(h[0])
        link_id = int(h[1])

        if body_id >= 0:
            counts[(body_id, link_id)] += 1

    return counts


def print_lidar_hits(env, world, title):
    mapping = world_body_mapping(world)

    print()
    print(title)
    print("-" * 118)

    for z in [0.18, 0.25, 0.32, 0.40, 0.50, 0.62]:
        counts = lidar_hit_distribution(
            env,
            world,
            z=z,
        )

        total = sum(counts.values())

        print(f"\n  LiDAR height z={z:.2f} m | rays hitting bodies={total}")

        if not counts:
            print("    no hits")
            continue

        for (bid, link), n in counts.most_common(10):
            attrs = ",".join(mapping.get(bid, [])) or "-"
            print(
                f"    hits={n:>3} "
                f"body={bid:<4} "
                f"link={link:<3} "
                f"name={body_name(bid):<24} "
                f"world_attrs={attrs}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    env = load_module(
        ENV_PATH,
        "sensor_mount_diag_env",
    )

    rgbd_mod = load_module(
        RGBD_PATH,
        "sensor_mount_diag_rgbd",
    )

    p.connect(p.DIRECT)

    print()
    print("=" * 118)
    print("INTEGRATED SENSOR MOUNTING / SELF-OCCLUSION DIAGNOSTIC")
    print("=" * 118)

    try:
        world = build_clean_world(env)

        print_body_inventory(world)

        # ---------------------------------------------------------------------
        # Camera before arm movement
        # ---------------------------------------------------------------------
        before = camera_search(
            env,
            rgbd_mod,
            world,
            args.seed,
        )

        print_top_cameras(
            before,
            "TOP CAMERA MOUNTS — CLEAN SCENE BEFORE ARM MOTION",
        )

        print_lidar_hits(
            env,
            world,
            "RAW RAY HIT DISTRIBUTION — BEFORE ARM MOTION",
        )

        # ---------------------------------------------------------------------
        # Move arm in otherwise clean scene.
        # ---------------------------------------------------------------------
        print()
        print("=" * 118)
        print("MOVING ARM WITH RETRY_ARM_IK")
        print("=" * 118)

        ok = bool(
            env.execute_action(
                world,
                "RETRY_ARM_IK",
                headless=True,
            )
        )

        print(f"execute_action returned: {ok}")

        p.stepSimulation()

        after = camera_search(
            env,
            rgbd_mod,
            world,
            args.seed + 100000,
        )

        print_top_cameras(
            after,
            "TOP CAMERA MOUNTS — CLEAN SCENE AFTER ARM MOTION",
        )

        print_lidar_hits(
            env,
            world,
            "RAW RAY HIT DISTRIBUTION — AFTER ARM MOTION",
        )

        print()
        print("=" * 118)
        print("DIAGNOSTIC INTERPRETATION TARGETS")
        print("=" * 118)
        print(
            "1) Choose a camera mount that has CLEAN confidence >= 0.65, "
            "movement_known=1, and apparent clean shift well below 0.06 m."
        )
        print(
            "2) Check whether the same camera remains usable after arm motion."
        )
        print(
            "3) In the LiDAR tables, identify whether post-arm hits come from "
            "the robot base/arm body itself. If so, integrated LiDAR must exclude "
            "self geometry rather than treating it as an obstacle."
        )

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
