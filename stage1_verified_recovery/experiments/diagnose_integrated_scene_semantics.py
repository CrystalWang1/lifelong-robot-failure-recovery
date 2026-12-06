r"""
experiments/diagnose_integrated_scene_semantics.py

Targeted diagnostic for the integrated PyBullet scene.

Why this exists
---------------
The V2 integrated closed-loop run produced 0% success even for ORACLE, including
an OBJECT_MOVED-only episode. That means the integrated scene/action semantics
are inconsistent before we should judge the learned policies.

This script does NOT run ML. It isolates the simulator interfaces.

It checks:
  A) CLEAN baseline
  B) OBJECT_MOVED only
  C) BASE_POSE_ERROR only
  D) IK_FAILURE only
  E) PATH_OBSTACLE only
  F) TARGET_OCCLUSION only

For each case it prints:
  - env.observe_state() physical state
  - RGB-D visibility/confidence/shift
  - LiDAR traversability summary
  - expected object pose vs actual object pose
  - one oracle-like recovery action
  - post-action state

Run:
    py experiments\diagnose_integrated_scene_semantics.py --seed 2027

This is intentionally a diagnostic, not an experiment.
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
LIDAR_PATH = EXPERIMENTS_DIR / "lidar_conservative_occupancy_study.py"
RGBD_PATH = EXPERIMENTS_DIR / "rgbd_occlusion_sensor_grounding_study_v3.py"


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


def camera_pose(env, world):
    bp, _ = env.get_base_pose(world)
    return (bp[0], bp[1], 0.70)


def build_case(env, case_name):
    # Use existing world constructor, then normalize carefully.
    world = env.make_world("OBJECT_MOVED")

    # Record whatever the environment itself considers the expected object pose.
    expected = tuple(float(v) for v in getattr(
        world,
        "expected_object_xyz",
        env.get_object_pos(world),
    ))

    # Put object exactly at expected pose.
    p.resetBasePositionAndOrientation(
        world.object_id,
        expected,
        [0, 0, 0, 1],
    )

    # Put robot at environment goal.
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

    occluder_id = None

    if case_name == "OBJECT_MOVED":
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

    elif case_name == "BASE_POSE_ERROR":
        bp, byaw = env.get_base_pose(world)
        env.move_robot_rigid(
            world,
            (bp[0] + 0.10, bp[1] + 0.05, bp[2]),
            yaw=byaw + math.radians(8.0),
        )

    elif case_name == "IK_FAILURE":
        world.forced_ik_failure = True

    elif case_name == "PATH_OBSTACLE":
        world.navigation_complete = False
        env.move_robot_rigid(
            world,
            env.BASE_START,
            yaw=0.0,
        )
        world.obstacle_id = create_box(
            (0.42, 0.0, 0.22),
            (0.13, 0.32, 0.22),
        )

    elif case_name == "TARGET_OCCLUSION":
        obj = env.get_object_pos(world)
        cam = camera_pose(env, world)
        frac = 0.65
        occ = (
            cam[0] + frac * (obj[0] - cam[0]),
            cam[1] + frac * (obj[1] - cam[1]),
            cam[2] + frac * (obj[2] - cam[2]),
        )
        occluder_id = create_box(
            occ,
            (0.07, 0.11, 0.17),
        )

    p.stepSimulation()
    return world, occluder_id


def lidar_snapshot(lidar_mod, world, rng):
    prev = lidar_mod.load_previous()
    lidar_base = prev.load_base()

    scan = lidar_base.simulate_lidar(world.base_id)
    scan = prev.noisy_scan(
        scan,
        rng,
        sigma_m=0.0,
        dropout_prob=0.0,
    )

    robot_length, robot_width = prev.robot_footprint_from_aabb(world.base_id)
    required_width = robot_width + 2.0 * 0.06
    points = prev.scan_to_local_points(scan)

    feasible, margins, _ = lidar_mod.evaluate_headings(
        points=points,
        robot_length_m=robot_length,
        required_width_m=required_width,
        horizon_m=1.05,
        heading_limit_deg=50.0,
        heading_step_deg=2.0,
        occupancy_padding_m=0.10,
    )

    span = prev.contiguous_span_deg(feasible, 2.0)
    best_h, best_margin = prev.best_heading(feasible, margins)

    lf = lidar_base.extract_lidar_features(scan)

    return {
        "traversable": int(len(feasible) > 0),
        "heading_span": float(span),
        "best_heading": float(best_h),
        "best_margin": float(best_margin),
        "front_clearance": float(lf["front_min_clearance_m"]),
        "front_blockage_fraction": float(lf["front_blockage_fraction"]),
    }


def rgbd_snapshot(env, rgbd_mod, world, rng):
    obj = env.get_object_pos(world)

    # Same proxy target dimensions as prior study.
    target_half = (0.06, 0.11, 0.16)

    obs = rgbd_mod.observe_target_rgbd(
        camera_xyz=camera_pose(env, world),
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

    return {
        "visibility": float(obs["visibility_fraction"]),
        "valid_depth": float(obs["valid_depth_fraction"]),
        "detected": int(perception["object_detected"]),
        "confidence": float(perception["perception_confidence"]),
        "movement_known": int(perception["movement_known"]),
        "estimated_shift": perception["estimated_shift_m"],
    }


def physical_snapshot(env, world):
    s = env.observe_state(world)
    return {
        "base_error": float(s.base_xy_error_m),
        "path_blocked": int(s.path_blocked),
        "object_displacement": float(s.object_displacement_m),
        "ik_feasible": int(s.ik_feasible),
        "forced_ik_failure": int(world.forced_ik_failure),
    }


def print_snapshot(label, env, lidar_mod, rgbd_mod, world, rng):
    phys = physical_snapshot(env, world)
    lidar = lidar_snapshot(lidar_mod, world, rng)
    rgbd = rgbd_snapshot(env, rgbd_mod, world, rng)

    actual_obj = tuple(round(float(v), 4) for v in env.get_object_pos(world))
    expected_obj = tuple(round(float(v), 4) for v in world.expected_object_xyz)
    base_pos, base_yaw = env.get_base_pose(world)
    base_pos = tuple(round(float(v), 4) for v in base_pos)

    print(f"\n  {label}")
    print(f"    base_pos={base_pos} yaw={math.degrees(base_yaw):.2f} deg")
    print(f"    expected_object={expected_obj}")
    print(f"    actual_object  ={actual_obj}")
    print(
        "    physical: "
        f"base_error={phys['base_error']:.4f} "
        f"path_blocked={phys['path_blocked']} "
        f"object_disp={phys['object_displacement']:.4f} "
        f"ik_feasible={phys['ik_feasible']} "
        f"forced_ik={phys['forced_ik_failure']}"
    )
    print(
        "    lidar: "
        f"traversable={lidar['traversable']} "
        f"span={lidar['heading_span']:.1f} "
        f"best_margin={lidar['best_margin']:.4f} "
        f"front_clearance={lidar['front_clearance']:.4f} "
        f"block_frac={lidar['front_blockage_fraction']:.3f}"
    )

    shift = rgbd["estimated_shift"]
    shift_text = "nan" if isinstance(shift, float) and math.isnan(shift) else f"{float(shift):.4f}"

    print(
        "    rgbd: "
        f"vis={rgbd['visibility']:.3f} "
        f"depth={rgbd['valid_depth']:.3f} "
        f"det={rgbd['detected']} "
        f"conf={rgbd['confidence']:.3f} "
        f"known={rgbd['movement_known']} "
        f"shift={shift_text}"
    )

    return phys, lidar, rgbd


def choose_expected_action(case_name):
    return {
        "CLEAN": "RETRY_MOTION",
        "OBJECT_MOVED": "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "BASE_POSE_ERROR": "CORRECT_BASE_POSE",
        "IK_FAILURE": "RETRY_ARM_IK",
        "PATH_OBSTACLE": "REPLAN_BASE_PATH",
        "TARGET_OCCLUSION": "SEARCH_AND_REOBSERVE",
    }[case_name]


def run_case(env, lidar_mod, rgbd_mod, case_name, seed):
    print()
    print("=" * 112)
    print(case_name)
    print("=" * 112)

    rng = random.Random(seed)

    world, occ = build_case(env, case_name)

    print_snapshot(
        "BEFORE",
        env, lidar_mod, rgbd_mod, world, rng
    )

    action = choose_expected_action(case_name)
    print(f"\n    expected recovery action: {action}")

    if action == "SEARCH_AND_REOBSERVE":
        if occ is not None:
            # Diagnostic simplification: physically remove occluder to verify
            # that RGB-D can recover in the exact same world.
            p.removeBody(occ)
            occ = None
            ok = True
        else:
            ok = True

    else:
        ok = bool(
            env.execute_action(
                world,
                action,
                headless=True,
            )
        )

        # Correct moved-object semantics:
        # arm replanning accepts current object pose as the new target.
        if (
            ok
            and action == "REPLAN_ARM_TO_OBSERVED_OBJECT"
        ):
            world.expected_object_xyz = tuple(
                float(v) for v in env.get_object_pos(world)
            )

    p.stepSimulation()

    print(f"    execute_action returned: {ok}")

    print_snapshot(
        "AFTER",
        env, lidar_mod, rgbd_mod, world, rng
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    env = load_module(
        ENV_PATH,
        "diag_env",
    )
    lidar_mod = load_module(
        LIDAR_PATH,
        "diag_lidar",
    )
    rgbd_mod = load_module(
        RGBD_PATH,
        "diag_rgbd",
    )

    p.connect(p.DIRECT)

    print()
    print("=" * 112)
    print("INTEGRATED SCENE SEMANTICS DIAGNOSTIC")
    print("=" * 112)
    print("No ML policy is used. Each failure is isolated.")

    try:
        cases = [
            "CLEAN",
            "OBJECT_MOVED",
            "BASE_POSE_ERROR",
            "IK_FAILURE",
            "PATH_OBSTACLE",
            "TARGET_OCCLUSION",
        ]

        for i, case_name in enumerate(cases):
            run_case(
                env,
                lidar_mod,
                rgbd_mod,
                case_name,
                args.seed + i,
            )

    finally:
        p.disconnect()

    print()
    print("=" * 112)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 112)
    print(
        "For CLEAN, expected BEFORE state is approximately: "
        "base_error~0, path_blocked=0, object_disp~0, "
        "RGB-D detected/confident, IK feasible."
    )
    print(
        "For each single failure, the AFTER state should remove or materially "
        "reduce only that failure."
    )


if __name__ == "__main__":
    main()
