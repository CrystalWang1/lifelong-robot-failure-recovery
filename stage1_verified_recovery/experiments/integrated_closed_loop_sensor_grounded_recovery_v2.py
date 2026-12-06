r"""
experiments/integrated_closed_loop_sensor_grounded_recovery_v2.py

Integrated closed-loop recovery V2.

Fixes the 0%-success pathology in V1 by correcting the task semantics and
adding an oracle control.

Key fixes
---------
1) Replanning to a moved object does NOT require moving the object back.
   After REPLAN_ARM_TO_OBSERVED_OBJECT succeeds, the robot's expected target
   pose is updated to the object's current observed pose. The displacement
   error should then collapse on the next observation.

2) The nominal target pose is taken from the environment/world rather than
   hard-coded.

3) SEARCH_AND_REOBSERVE uses a wider active-perception viewpoint search.

4) Adds ORACLE as a control policy. If ORACLE cannot recover an episode, the
   issue is with the integrated simulator/action semantics rather than the
   learned policy.

5) Prints final unresolved conditions for failed episodes.

Pilot:
    py experiments\integrated_closed_loop_sensor_grounded_recovery_v2.py --episodes 60 --seed 2027

Outputs
-------
data/integrated_closed_loop_v2_episodes.csv
data/integrated_closed_loop_v2_steps.csv
results/integrated_closed_loop_v2_summary.csv
results/integrated_closed_loop_v2_by_compound.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"
LIDAR_PATH = EXPERIMENTS_DIR / "lidar_conservative_occupancy_study.py"
RGBD_PATH = EXPERIMENTS_DIR / "rgbd_occlusion_sensor_grounding_study_v3.py"
SHELL_PATH = EXPERIMENTS_DIR / "sensor_grounded_distilled_xgb_safety_shell.py"
MODEL_PATH = MODELS_DIR / "sensor_grounded_llm_distilled_xgb.joblib"

EPISODES_PATH = DATA_DIR / "integrated_closed_loop_v2_episodes.csv"
STEPS_PATH = DATA_DIR / "integrated_closed_loop_v2_steps.csv"
SUMMARY_PATH = RESULTS_DIR / "integrated_closed_loop_v2_summary.csv"
BY_COMPOUND_PATH = RESULTS_DIR / "integrated_closed_loop_v2_by_compound.csv"


DISTURBANCES = [
    "PATH_OBSTACLE",
    "TARGET_OCCLUSION",
    "BASE_POSE_ERROR",
    "OBJECT_MOVED",
    "IK_FAILURE",
]


@dataclass(frozen=True)
class EpisodeSpec:
    episode: int
    disturbances: tuple
    obstacle_x: float
    obstacle_y: float
    obstacle_half_x: float
    obstacle_half_y: float
    occluder_fraction: float
    occluder_side: int
    base_dx: float
    base_dy: float
    base_yaw_deg: float
    object_dx: float
    object_dy: float
    sensor_seed: int


def load_module(path, name):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_specs(n, seed):
    rng = random.Random(seed)
    specs = []
    for ep in range(1, n + 1):
        k = rng.choices([1, 2, 3, 4], weights=[0.10, 0.35, 0.35, 0.20], k=1)[0]
        disturbances = tuple(sorted(rng.sample(DISTURBANCES, k=k)))
        specs.append(EpisodeSpec(
            episode=ep,
            disturbances=disturbances,
            obstacle_x=rng.uniform(0.30, 0.52),
            obstacle_y=rng.uniform(-0.06, 0.06),
            obstacle_half_x=rng.uniform(0.10, 0.16),
            obstacle_half_y=rng.uniform(0.24, 0.38),
            occluder_fraction=rng.uniform(0.45, 0.95),
            occluder_side=rng.choice([-1, 1]),
            base_dx=rng.choice([-1, 1]) * rng.uniform(0.07, 0.15),
            base_dy=rng.choice([-1, 1]) * rng.uniform(0.03, 0.09),
            base_yaw_deg=rng.choice([-1, 1]) * rng.uniform(6.0, 14.0),
            object_dx=rng.uniform(-0.02, 0.08),
            object_dy=rng.choice([-1, 1]) * rng.uniform(0.08, 0.20),
            sensor_seed=seed * 100000 + ep * 7919,
        ))
    return specs


def create_box(center_xyz, half_extents):
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents)
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center_xyz,
    )


def get_nominal_object_xyz(env, world):
    x = getattr(world, "expected_object_xyz", None)
    if x is not None:
        return tuple(float(v) for v in x)
    return tuple(float(v) for v in env.get_object_pos(world))


def build_world(env, spec):
    world = env.make_world("OBJECT_MOVED")

    nominal_object = get_nominal_object_xyz(env, world)

    # Clean baseline.
    env.move_robot_rigid(world, env.BASE_GOAL, yaw=0.0)
    world.navigation_complete = True
    world.base_goal_xyz = env.BASE_GOAL
    world.active_route_goal = env.BASE_GOAL
    world.expected_object_xyz = nominal_object
    world.forced_ik_failure = False
    world.retry_remaining = 1
    world.persistent_block = False
    world.transient_block = False

    p.resetBasePositionAndOrientation(
        world.object_id,
        nominal_object,
        [0, 0, 0, 1],
    )

    if world.obstacle_id is not None:
        try:
            p.removeBody(world.obstacle_id)
        except Exception:
            pass
        world.obstacle_id = None

    # Navigation disturbance.
    if "PATH_OBSTACLE" in spec.disturbances:
        world.obstacle_id = create_box(
            (spec.obstacle_x, spec.obstacle_y, 0.22),
            (spec.obstacle_half_x, spec.obstacle_half_y, 0.22),
        )
        world.navigation_complete = False
        env.move_robot_rigid(world, env.BASE_START, yaw=0.0)

    # Base arrival/localization error.
    if "BASE_POSE_ERROR" in spec.disturbances:
        bp, byaw = env.get_base_pose(world)
        env.move_robot_rigid(
            world,
            (bp[0] + spec.base_dx, bp[1] + spec.base_dy, bp[2]),
            yaw=byaw + math.radians(spec.base_yaw_deg),
        )
        if "PATH_OBSTACLE" not in spec.disturbances:
            world.navigation_complete = True

    # Target physically moves.
    if "OBJECT_MOVED" in spec.disturbances:
        ex = world.expected_object_xyz
        moved = (
            ex[0] + spec.object_dx,
            ex[1] + spec.object_dy,
            ex[2],
        )
        p.resetBasePositionAndOrientation(world.object_id, moved, [0, 0, 0, 1])

    if "IK_FAILURE" in spec.disturbances:
        world.forced_ik_failure = True

    occluder_id = None
    if "TARGET_OCCLUSION" in spec.disturbances:
        obj = env.get_object_pos(world)
        base_pos, _ = env.get_base_pose(world)
        cam_z = 0.70
        frac = spec.occluder_fraction
        occ = (
            base_pos[0] + frac * (obj[0] - base_pos[0]),
            base_pos[1] + frac * (obj[1] - base_pos[1]) + spec.occluder_side * 0.035,
            cam_z + frac * (obj[2] - cam_z),
        )
        occluder_id = create_box(occ, (0.055, 0.085, 0.16))

    p.stepSimulation()
    return world, occluder_id


def camera_pose(env, world, lateral_offset=0.0):
    bp, byaw = env.get_base_pose(world)
    lx = -math.sin(byaw)
    ly = math.cos(byaw)
    return (
        bp[0] + lateral_offset * lx,
        bp[1] + lateral_offset * ly,
        0.70,
    )


def sense(env, lidar_mod, rgbd_mod, world, rng, args, camera_offset):
    prev = lidar_mod.load_previous()
    lidar_base = prev.load_base()

    raw_scan = lidar_base.simulate_lidar(world.base_id)
    scan = prev.noisy_scan(
        raw_scan,
        rng,
        sigma_m=args.range_noise,
        dropout_prob=args.lidar_dropout,
    )

    robot_length, robot_width = prev.robot_footprint_from_aabb(world.base_id)
    required_width = robot_width + 2.0 * args.safety_margin
    points = prev.scan_to_local_points(scan)

    feasible, margins, _ = lidar_mod.evaluate_headings(
        points=points,
        robot_length_m=robot_length,
        required_width_m=required_width,
        horizon_m=args.horizon,
        heading_limit_deg=args.heading_limit,
        heading_step_deg=args.heading_step,
        occupancy_padding_m=args.occupancy_padding,
    )

    traversable = int(len(feasible) > 0)
    heading_span = prev.contiguous_span_deg(feasible, args.heading_step)
    best_h, best_margin = prev.best_heading(feasible, margins)

    lidar_conf = prev.compute_confidence(
        estimated_available=traversable,
        feasible_headings=feasible,
        heading_span_deg=heading_span,
        best_margin_m=best_margin,
        num_points=len(points),
        required_width_m=required_width,
    )

    lf = lidar_base.extract_lidar_features(scan)

    obj = env.get_object_pos(world)
    target_half = (0.06, 0.11, 0.16)

    obs = rgbd_mod.observe_target_rgbd(
        camera_xyz=camera_pose(env, world, camera_offset),
        target_id=world.object_id,
        target_center=obj,
        target_half_extents=target_half,
        rng=rng,
        depth_noise_sigma=args.depth_noise,
        depth_dropout_prob=args.depth_dropout,
    )

    perception = rgbd_mod.derive_perception_state(
        obs,
        nominal_target_xyz=world.expected_object_xyz,
        target_half_extents=target_half,
    )

    shift = perception["estimated_shift_m"]
    shift_available = int(not math.isnan(shift))
    shift_filled = float(shift) if shift_available else 0.0

    physical = env.observe_state(world)

    observed_base_error = max(
        0.0,
        physical.base_xy_error_m + rng.gauss(0.0, args.odom_noise),
    )

    ik_failed = int(world.forced_ik_failure or not physical.ik_feasible)

    row = {
        "front_min_clearance_m": float(lf["front_min_clearance_m"]),
        "front_blockage_fraction": float(lf["front_blockage_fraction"]),
        "lidar_best_heading_deg": float(best_h),
        "lidar_heading_span_deg": float(heading_span),
        "lidar_best_margin_m": float(best_margin),
        "lidar_confidence": float(lidar_conf),
        "visibility_fraction": float(obs["visibility_fraction"]),
        "valid_depth_fraction": float(obs["valid_depth_fraction"]),
        "perception_confidence": float(perception["perception_confidence"]),
        "estimated_shift_m_filled": shift_filled,
        "shift_measurement_available": shift_available,
        "observed_base_error_m": float(observed_base_error),
        "ik_failed": ik_failed,

        "object_detected": int(perception["object_detected"]),
        "movement_known": int(perception["movement_known"]),
        "physical_base_error_m": float(physical.base_xy_error_m),
        "physical_path_blocked": int(physical.path_blocked),
        "physical_object_displacement_m": float(physical.object_displacement_m),
        "physical_ik_feasible": int(physical.ik_feasible),
        "forced_ik_failure": int(world.forced_ik_failure),
    }

    return row, physical


def load_model():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    mapping = bundle["action_mapping"]
    features = bundle.get("features")
    inv = {int(v): k for k, v in mapping.items()}
    return model, inv, features


def predict(model, inv, features, s):
    x = pd.DataFrame([[s[f] for f in features]], columns=features).astype(float)
    return inv[int(model.predict(x)[0])]


def oracle_action(s):
    # Uses current resolved/unresolved state, not original disturbance labels.
    if (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    ):
        return "SEARCH_AND_REOBSERVE"

    if s["physical_path_blocked"] == 1:
        return "REPLAN_BASE_PATH"

    if s["physical_base_error_m"] >= 0.06:
        return "CORRECT_BASE_POSE"

    if (
        s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] >= 0.06
    ):
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if s["ik_failed"] == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def best_reobserve_offset(env, rgbd_mod, world, rng, args):
    target_half = (0.06, 0.11, 0.16)
    obj = env.get_object_pos(world)

    candidates = [
        -0.36, -0.27, -0.18,
        0.0,
        0.18, 0.27, 0.36,
    ]

    best_offset = 0.0
    best_vis = -1.0

    for off in candidates:
        o = rgbd_mod.observe_target_rgbd(
            camera_xyz=camera_pose(env, world, off),
            target_id=world.object_id,
            target_center=obj,
            target_half_extents=target_half,
            rng=rng,
            depth_noise_sigma=0.0,
            depth_dropout_prob=0.0,
        )
        vis = float(o["visibility_fraction"])
        if vis > best_vis:
            best_vis = vis
            best_offset = off

    return best_offset


def execute_action(env, rgbd_mod, world, action, rng, args, camera_offset):
    """
    Execute action and apply the correct semantic update for a moved target.
    """
    new_camera_offset = camera_offset

    if action == "SEARCH_AND_REOBSERVE":
        new_camera_offset = best_reobserve_offset(
            env, rgbd_mod, world, rng, args
        )
        return True, new_camera_offset

    result = env.execute_action(world, action, headless=True)
    ok = bool(result)

    if ok and action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        # Critical V2 fix:
        # The object does NOT have to move back. Replanning makes its current
        # pose the newly accepted manipulation target.
        world.expected_object_xyz = tuple(
            float(v) for v in env.get_object_pos(world)
        )

    p.stepSimulation()
    return ok, new_camera_offset


def task_complete(s):
    return bool(
        s["physical_base_error_m"] <= 0.06
        and s["physical_path_blocked"] == 0
        and s["object_detected"] == 1
        and s["perception_confidence"] >= 0.65
        and s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] < 0.06
        and s["physical_ik_feasible"] == 1
        and s["forced_ik_failure"] == 0
    )


def unresolved_string(s):
    items = []
    if s["physical_path_blocked"]:
        items.append("PATH")
    if s["physical_base_error_m"] > 0.06:
        items.append("BASE")
    if s["perception_confidence"] < 0.65 or not s["object_detected"]:
        items.append("VISION")
    if not s["shift_measurement_available"]:
        items.append("SHIFT_UNKNOWN")
    elif s["estimated_shift_m_filled"] >= 0.06:
        items.append("OBJECT")
    if not s["physical_ik_feasible"] or s["forced_ik_failure"]:
        items.append("IK")
    return "|".join(items) if items else "NONE"


def run_episode(policy, spec, env, lidar_mod, rgbd_mod, shell_mod,
                model, inv, model_features, args):
    world, _ = build_world(env, spec)
    rng = random.Random(spec.sensor_seed)
    camera_offset = 0.0
    steps = []
    overrides = 0

    for step in range(1, args.max_steps + 1):
        s, physical = sense(
            env, lidar_mod, rgbd_mod, world, rng, args, camera_offset
        )

        if task_complete(s):
            return True, "SUCCESS", steps, overrides, s

        if policy == "ORACLE":
            raw = oracle_action(s)
            action = raw
            reason = ""
        else:
            raw = predict(model, inv, model_features, s)
            action = raw
            reason = ""

            if policy == "Hybrid_XGB":
                tmp = dict(s)
                tmp["Distilled_XGB_prediction"] = raw
                action, reason = shell_mod.apply_minimal_shell(tmp)
                if reason:
                    overrides += 1

        ok, camera_offset = execute_action(
            env, rgbd_mod, world, action, rng, args, camera_offset
        )

        steps.append({
            "episode": spec.episode,
            "policy": policy,
            "step": step,
            "initial_disturbances": "|".join(spec.disturbances),
            **s,
            "raw_action": raw,
            "executed_action": action,
            "override_reason": reason,
            "execution_ok": int(ok),
        })

    final_s, _ = sense(
        env, lidar_mod, rgbd_mod, world, rng, args, camera_offset
    )

    success = task_complete(final_s)
    return success, ("SUCCESS" if success else "MAX_STEPS"), steps, overrides, final_s


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-steps", type=int, default=8)

    ap.add_argument("--safety-margin", type=float, default=0.06)
    ap.add_argument("--occupancy-padding", type=float, default=0.10)
    ap.add_argument("--horizon", type=float, default=1.05)
    ap.add_argument("--heading-limit", type=float, default=50.0)
    ap.add_argument("--heading-step", type=float, default=2.0)

    ap.add_argument("--range-noise", type=float, default=0.015)
    ap.add_argument("--lidar-dropout", type=float, default=0.01)
    ap.add_argument("--depth-noise", type=float, default=0.010)
    ap.add_argument("--depth-dropout", type=float, default=0.03)
    ap.add_argument("--odom-noise", type=float, default=0.010)
    return ap.parse_args()


def main():
    args = parse_args()

    env = load_module(ENV_PATH, "integrated_v2_env")
    lidar_mod = load_module(LIDAR_PATH, "integrated_v2_lidar")
    rgbd_mod = load_module(RGBD_PATH, "integrated_v2_rgbd")
    shell_mod = load_module(SHELL_PATH, "integrated_v2_shell")
    model, inv, model_features = load_model()

    specs = make_specs(args.episodes, args.seed)

    p.connect(p.DIRECT)

    episode_rows = []
    step_rows = []

    print()
    print("=" * 126)
    print("INTEGRATED CLOSED-LOOP SENSOR-GROUNDED RECOVERY V2")
    print("=" * 126)
    print("Policies: ORACLE, Distilled_XGB, Hybrid_XGB")
    print(f"Episodes per policy={args.episodes} | max_steps={args.max_steps} | seed={args.seed}")

    try:
        for policy in ["ORACLE", "Distilled_XGB", "Hybrid_XGB"]:
            print()
            print("-" * 126)
            print(policy)
            print("-" * 126)

            for spec in specs:
                success, terminal, steps, overrides, final_s = run_episode(
                    policy, spec, env, lidar_mod, rgbd_mod, shell_mod,
                    model, inv, model_features, args
                )

                step_rows.extend(steps)

                episode_rows.append({
                    "episode": spec.episode,
                    "policy": policy,
                    "initial_disturbances": "|".join(spec.disturbances),
                    "n_initial_disturbances": len(spec.disturbances),
                    "task_success": int(success),
                    "terminal_reason": terminal,
                    "steps": len(steps),
                    "overrides": overrides,
                    "final_unresolved": unresolved_string(final_s),
                })

                if (
                    spec.episode <= 8
                    or spec.episode % 10 == 0
                    or spec.episode == args.episodes
                ):
                    print(
                        f"[{spec.episode:>3}/{args.episodes}] "
                        f"failures={'|'.join(spec.disturbances):<65} | "
                        f"success={int(success)} | steps={len(steps)} | "
                        f"overrides={overrides} | unresolved={unresolved_string(final_s)}"
                    )
    finally:
        p.disconnect()

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)

    episodes.to_csv(EPISODES_PATH, index=False)
    steps.to_csv(STEPS_PATH, index=False)

    summary_rows = []
    for policy, d in episodes.groupby("policy"):
        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
            "task_success_rate": d["task_success"].mean(),
            "mean_steps": d["steps"].mean(),
            "mean_overrides": d["overrides"].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    family_rows = []
    for (policy, family), d in episodes.groupby(["policy", "initial_disturbances"]):
        family_rows.append({
            "policy": policy,
            "initial_disturbances": family,
            "n": len(d),
            "task_success_rate": d["task_success"].mean(),
            "mean_steps": d["steps"].mean(),
            "mean_overrides": d["overrides"].mean(),
        })

    by_family = pd.DataFrame(family_rows).sort_values(
        ["n", "initial_disturbances"], ascending=[False, True]
    )
    by_family.to_csv(BY_COMPOUND_PATH, index=False)

    print()
    print("=" * 126)
    print("INTEGRATED CLOSED-LOOP V2 RESULTS")
    print("=" * 126)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<15} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f} | "
            f"overrides/ep={r['mean_overrides']:.2f}"
        )

    print()
    print("Most common unresolved conditions among failures:")
    failed = episodes[episodes["task_success"] == 0]
    if len(failed):
        print(
            failed.groupby(["policy", "final_unresolved"])
            .size()
            .sort_values(ascending=False)
            .head(20)
            .to_string()
        )
    else:
        print("None")

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_COMPOUND_PATH}")


if __name__ == "__main__":
    main()
