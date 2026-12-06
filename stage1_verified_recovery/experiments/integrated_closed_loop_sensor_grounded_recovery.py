r"""
experiments/integrated_closed_loop_sensor_grounded_recovery.py

Integrated, single-scene, closed-loop evaluation of the final sensor-grounded
recovery architecture.

This is the next step after:
  - LiDAR sensor grounding
  - RGB-D occlusion / displacement grounding
  - sensor-grounded compositional learning
  - validated LLM-to-XGBoost distillation
  - minimal safety / precedence shell

What is new here
----------------
Each episode is ONE PyBullet world containing:
  - MiR250 proxy + UR5 proxy
  - target object
  - optional navigation obstacle
  - optional camera occluder
  - optional base-pose error
  - optional target displacement
  - optional injected IK failure

The controller repeatedly performs:

    sense LiDAR + RGB-D + odometry + IK
        -> XGBoost action
        -> optional minimal safety shell
        -> physically execute recovery
        -> re-sense the SAME scene
        -> continue until success or max steps

No LLM calls are made at runtime.

Policies compared on matched randomized episodes:
  1) Distilled_XGB
  2) Hybrid_XGB = Distilled_XGB + minimal safety/precedence shell

Pilot:
    py experiments\integrated_closed_loop_sensor_grounded_recovery.py --episodes 60 --seed 2027

Larger:
    py experiments\integrated_closed_loop_sensor_grounded_recovery.py --episodes 500 --seed 2027

Required existing files
-----------------------
experiments/mir250_ur5_dynamic_pybullet_recovery_v4_full8.py
experiments/lidar_conservative_occupancy_study.py
experiments/rgbd_occlusion_sensor_grounding_study_v3.py
experiments/sensor_grounded_distilled_xgb_safety_shell.py

models/sensor_grounded_llm_distilled_xgb.joblib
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
import numpy as np
import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"
LIDAR_PATH = EXPERIMENTS_DIR / "lidar_conservative_occupancy_study.py"
RGBD_PATH = EXPERIMENTS_DIR / "rgbd_occlusion_sensor_grounding_study_v3.py"
SHELL_PATH = EXPERIMENTS_DIR / "sensor_grounded_distilled_xgb_safety_shell.py"

MODEL_PATH = MODELS_DIR / "sensor_grounded_llm_distilled_xgb.joblib"

EPISODES_PATH = DATA_DIR / "integrated_closed_loop_sensor_grounded_episodes.csv"
STEPS_PATH = DATA_DIR / "integrated_closed_loop_sensor_grounded_steps.csv"
SUMMARY_PATH = RESULTS_DIR / "integrated_closed_loop_sensor_grounded_summary.csv"
BY_COMPOUND_PATH = RESULTS_DIR / "integrated_closed_loop_sensor_grounded_by_compound.csv"


FEATURES = [
    "front_min_clearance_m",
    "front_blockage_fraction",
    "lidar_best_heading_deg",
    "lidar_heading_span_deg",
    "lidar_best_margin_m",
    "lidar_confidence",
    "visibility_fraction",
    "valid_depth_fraction",
    "perception_confidence",
    "estimated_shift_m_filled",
    "shift_measurement_available",
    "observed_base_error_m",
    "ik_failed",
]


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n  {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# RANDOM EPISODE SPEC
# =============================================================================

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


def make_specs(n, seed):
    rng = random.Random(seed)
    specs = []

    for ep in range(1, n + 1):
        # Deliberately emphasize compound states.
        k = rng.choices(
            [1, 2, 3, 4],
            weights=[0.10, 0.35, 0.35, 0.20],
            k=1,
        )[0]

        disturbances = tuple(
            sorted(rng.sample(DISTURBANCES, k=k))
        )

        specs.append(
            EpisodeSpec(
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
            )
        )

    return specs


# =============================================================================
# INTEGRATED WORLD
# =============================================================================

def create_box(center_xyz, half_extents):
    c = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )
    v = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center_xyz,
    )


def build_integrated_world(env, spec):
    """
    Start from the existing MiR250+UR5 proxy and then independently inject
    physical disturbances.
    """
    # OBJECT_MOVED gives us the standard robot/object workcell without obstacle.
    world = env.make_world("OBJECT_MOVED")

    # Normalize to a clean baseline.
    env.move_robot_rigid(
        world,
        env.BASE_GOAL,
        yaw=0.0,
    )
    world.navigation_complete = True
    world.base_goal_xyz = env.BASE_GOAL
    world.active_route_goal = env.BASE_GOAL
    world.expected_object_xyz = (1.05, 0.15, 0.52)
    world.forced_ik_failure = False
    world.retry_remaining = 1
    world.persistent_block = False
    world.transient_block = False

    p.resetBasePositionAndOrientation(
        world.object_id,
        world.expected_object_xyz,
        [0.0, 0.0, 0.0, 1.0],
    )

    if world.obstacle_id is not None:
        try:
            p.removeBody(world.obstacle_id)
        except Exception:
            pass
        world.obstacle_id = None

    occluder_id = None

    # Physical navigation obstacle.
    if "PATH_OBSTACLE" in spec.disturbances:
        world.obstacle_id = create_box(
            (
                spec.obstacle_x,
                spec.obstacle_y,
                0.22,
            ),
            (
                spec.obstacle_half_x,
                spec.obstacle_half_y,
                0.22,
            ),
        )
        world.navigation_complete = False
        env.move_robot_rigid(
            world,
            env.BASE_START,
            yaw=0.0,
        )

    # Base-pose error is injected after navigation placement.
    if "BASE_POSE_ERROR" in spec.disturbances:
        bp, _ = env.get_base_pose(world)
        env.move_robot_rigid(
            world,
            (
                bp[0] + spec.base_dx,
                bp[1] + spec.base_dy,
                bp[2],
            ),
            yaw=math.radians(spec.base_yaw_deg),
        )

        # If there is no active navigation failure, this is an arrival error.
        if "PATH_OBSTACLE" not in spec.disturbances:
            world.navigation_complete = True

    # Physical target displacement.
    if "OBJECT_MOVED" in spec.disturbances:
        ex = world.expected_object_xyz
        moved = (
            ex[0] + spec.object_dx,
            ex[1] + spec.object_dy,
            ex[2],
        )
        p.resetBasePositionAndOrientation(
            world.object_id,
            moved,
            [0.0, 0.0, 0.0, 1.0],
        )

    # Inject a first-attempt IK failure.
    if "IK_FAILURE" in spec.disturbances:
        world.forced_ik_failure = True

    # Physical camera occluder between base-mounted camera and target.
    if "TARGET_OCCLUSION" in spec.disturbances:
        obj = env.get_object_pos(world)
        base_pos, _ = env.get_base_pose(world)

        cam_z = 0.70
        frac = spec.occluder_fraction

        occ_x = (
            base_pos[0]
            + frac * (obj[0] - base_pos[0])
        )

        occ_y = (
            base_pos[1]
            + frac * (obj[1] - base_pos[1])
            + spec.occluder_side * 0.035
        )

        occ_z = (
            cam_z
            + frac * (obj[2] - cam_z)
        )

        occluder_id = create_box(
            (occ_x, occ_y, occ_z),
            (0.055, 0.085, 0.16),
        )

    p.stepSimulation()

    return world, occluder_id


# =============================================================================
# SENSING IN THE SAME PHYSICAL SCENE
# =============================================================================

def camera_pose_for_world(env, world, lateral_offset=0.0):
    base_pos, base_yaw = env.get_base_pose(world)

    # Approximate RGB-D camera mounted above/near center of base.
    # Offset is expressed in robot-local lateral direction.
    left_x = -math.sin(base_yaw)
    left_y = math.cos(base_yaw)

    return (
        base_pos[0] + lateral_offset * left_x,
        base_pos[1] + lateral_offset * left_y,
        0.70,
    )


def sense_world(
    env,
    lidar_mod,
    rgbd_mod,
    world,
    sensor_rng,
    args,
    camera_lateral_offset,
):
    """
    Build the exact 13-feature vector used by the distilled XGBoost model,
    using measurements from the CURRENT integrated PyBullet scene.
    """

    # -------------------------------------------------------------------------
    # LiDAR
    # -------------------------------------------------------------------------
    prev = lidar_mod.load_previous()
    lidar_base = prev.load_base()

    raw_scan = lidar_base.simulate_lidar(
        world.base_id
    )

    scan = prev.noisy_scan(
        raw_scan,
        sensor_rng,
        sigma_m=args.range_noise,
        dropout_prob=args.lidar_dropout,
    )

    robot_length, robot_width = prev.robot_footprint_from_aabb(
        world.base_id
    )

    required_width = (
        robot_width
        + 2.0 * args.safety_margin
    )

    points = prev.scan_to_local_points(
        scan
    )

    est_feasible, margins, _ = lidar_mod.evaluate_headings(
        points=points,
        robot_length_m=robot_length,
        required_width_m=required_width,
        horizon_m=args.horizon,
        heading_limit_deg=args.heading_limit,
        heading_step_deg=args.heading_step,
        occupancy_padding_m=args.occupancy_padding,
    )

    est_traversable = int(
        len(est_feasible) > 0
    )

    heading_span = prev.contiguous_span_deg(
        est_feasible,
        args.heading_step,
    )

    best_h, best_margin = prev.best_heading(
        est_feasible,
        margins,
    )

    lidar_confidence = prev.compute_confidence(
        estimated_available=est_traversable,
        feasible_headings=est_feasible,
        heading_span_deg=heading_span,
        best_margin_m=best_margin,
        num_points=len(points),
        required_width_m=required_width,
    )

    lidar_features = lidar_base.extract_lidar_features(
        scan
    )

    # -------------------------------------------------------------------------
    # RGB-D
    # -------------------------------------------------------------------------
    obj = env.get_object_pos(world)

    # Match the target geometry used by the RGB-D proxy approximately.
    target_half = (
        0.06,
        0.11,
        0.16,
    )

    camera_xyz = camera_pose_for_world(
        env,
        world,
        camera_lateral_offset,
    )

    obs = rgbd_mod.observe_target_rgbd(
        camera_xyz=camera_xyz,
        target_id=world.object_id,
        target_center=obj,
        target_half_extents=target_half,
        rng=sensor_rng,
        depth_noise_sigma=args.depth_noise,
        depth_dropout_prob=args.depth_dropout,
    )

    perception = rgbd_mod.derive_perception_state(
        obs,
        nominal_target_xyz=world.expected_object_xyz,
        target_half_extents=target_half,
    )

    shift = perception[
        "estimated_shift_m"
    ]

    shift_available = int(
        not math.isnan(shift)
    )

    shift_filled = (
        float(shift)
        if shift_available
        else 0.0
    )

    # -------------------------------------------------------------------------
    # Odometry / kinematics
    # -------------------------------------------------------------------------
    physical = env.observe_state(
        world
    )

    observed_base_error = max(
        0.0,
        physical.base_xy_error_m
        + sensor_rng.gauss(
            0.0,
            args.odom_noise,
        ),
    )

    ik_failed = int(
        world.forced_ik_failure
        or not physical.ik_feasible
    )

    row = {
        "front_min_clearance_m": float(
            lidar_features["front_min_clearance_m"]
        ),
        "front_blockage_fraction": float(
            lidar_features["front_blockage_fraction"]
        ),
        "lidar_best_heading_deg": float(
            best_h
        ),
        "lidar_heading_span_deg": float(
            heading_span
        ),
        "lidar_best_margin_m": float(
            best_margin
        ),
        "lidar_confidence": float(
            lidar_confidence
        ),

        "visibility_fraction": float(
            obs["visibility_fraction"]
        ),
        "valid_depth_fraction": float(
            obs["valid_depth_fraction"]
        ),
        "perception_confidence": float(
            perception["perception_confidence"]
        ),

        "estimated_shift_m_filled": shift_filled,
        "shift_measurement_available": shift_available,

        "observed_base_error_m": float(
            observed_base_error
        ),
        "ik_failed": ik_failed,

        # extra diagnostics
        "lidar_est_traversable": est_traversable,
        "object_detected": int(
            perception["object_detected"]
        ),
        "movement_known": int(
            perception["movement_known"]
        ),
        "physical_base_error_m": float(
            physical.base_xy_error_m
        ),
        "physical_path_blocked": int(
            physical.path_blocked
        ),
        "physical_object_displacement_m": float(
            physical.object_displacement_m
        ),
        "physical_ik_feasible": int(
            physical.ik_feasible
        ),
        "camera_lateral_offset_m": float(
            camera_lateral_offset
        ),
    }

    return row, physical


# =============================================================================
# MODEL / SAFETY SHELL
# =============================================================================

def load_distilled_xgb():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained model:\n  {MODEL_PATH}\n"
            "Run sensor_grounded_llm_distillation_study.py first."
        )

    bundle = joblib.load(
        MODEL_PATH
    )

    if isinstance(bundle, dict):
        model = bundle["model"]
        mapping = bundle["action_mapping"]
        features = bundle.get(
            "features",
            FEATURES,
        )
    else:
        raise ValueError(
            "Expected XGBoost joblib bundle with model/action_mapping."
        )

    inv = {
        int(v): k
        for k, v in mapping.items()
    }

    return model, inv, features


def predict_action(model, inv, features, sensor_row):
    x = pd.DataFrame(
        [[sensor_row[f] for f in features]],
        columns=features,
    ).astype(float)

    pred_int = int(
        model.predict(x)[0]
    )

    return inv[
        pred_int
    ]


def apply_runtime_shell(shell_mod, action, sensor_row):
    # Reuse the exact minimal shell already evaluated.
    row = dict(sensor_row)
    row["Distilled_XGB_prediction"] = action

    a, reason = shell_mod.apply_minimal_shell(
        row
    )

    return a, reason


# =============================================================================
# PHYSICAL ACTION EXECUTION
# =============================================================================

def best_reobservation_offset(
    env,
    rgbd_mod,
    world,
    sensor_rng,
    args,
):
    """
    Active-perception proxy:
    test two base-mounted camera lateral viewpoints and keep the one with
    stronger target visibility. The robot itself is not teleported.
    """
    target_half = (
        0.06,
        0.11,
        0.16,
    )

    obj = env.get_object_pos(
        world
    )

    candidates = [
        -args.reobserve_offset,
        args.reobserve_offset,
    ]

    best_offset = 0.0
    best_score = -1.0

    for offset in candidates:
        cam = camera_pose_for_world(
            env,
            world,
            offset,
        )

        obs = rgbd_mod.observe_target_rgbd(
            camera_xyz=cam,
            target_id=world.object_id,
            target_center=obj,
            target_half_extents=target_half,
            rng=sensor_rng,
            depth_noise_sigma=0.0,
            depth_dropout_prob=0.0,
        )

        score = float(
            obs["visibility_fraction"]
        )

        if score > best_score:
            best_score = score
            best_offset = offset

    return best_offset


def execute_integrated_action(
    env,
    rgbd_mod,
    world,
    action,
    sensor_rng,
    args,
    camera_lateral_offset,
):
    """
    Execute one recovery in the same PyBullet world.
    """
    success = True
    new_camera_offset = camera_lateral_offset

    if action == "SEARCH_AND_REOBSERVE":
        new_camera_offset = best_reobservation_offset(
            env,
            rgbd_mod,
            world,
            sensor_rng,
            args,
        )

    elif action in {
        "REPLAN_BASE_PATH",
        "CORRECT_BASE_POSE",
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
        "RETRY_MOTION",
    }:
        result = env.execute_action(
            world,
            action,
            headless=True,
        )
        success = bool(
            result
        )

    else:
        success = False

    p.stepSimulation()

    return success, new_camera_offset


# =============================================================================
# TERMINATION
# =============================================================================

def integrated_task_complete(
    env,
    world,
    sensor_row,
    physical,
):
    """
    Closed-loop task completion from current physical/sensor state.
    """
    perception_ok = (
        sensor_row["object_detected"] == 1
        and sensor_row["perception_confidence"] >= 0.65
    )

    movement_resolved = (
        sensor_row["shift_measurement_available"] == 1
        and sensor_row["estimated_shift_m_filled"] < 0.06
    )

    return bool(
        physical.base_xy_error_m <= 0.06
        and not physical.path_blocked
        and perception_ok
        and movement_resolved
        and physical.ik_feasible
        and not world.forced_ik_failure
    )


# =============================================================================
# ONE POLICY / ONE EPISODE
# =============================================================================

def run_episode(
    policy_name,
    spec,
    env,
    lidar_mod,
    rgbd_mod,
    shell_mod,
    model,
    inv,
    model_features,
    args,
):
    world, occluder_id = build_integrated_world(
        env,
        spec,
    )

    sensor_rng = random.Random(
        spec.sensor_seed
        + (
            0
            if policy_name == "Distilled_XGB"
            else 100000000
        )
    )

    # Use same deterministic noise sequence structure per policy but distinct
    # RNG object; the physical spec remains identical.
    if policy_name == "Hybrid_XGB":
        sensor_rng = random.Random(
            spec.sensor_seed
        )

    camera_offset = 0.0
    step_rows = []
    override_count = 0
    execution_failures = 0

    initial_disturbances = "|".join(
        spec.disturbances
    )

    terminal_reason = "MAX_STEPS"
    task_success = False

    for step in range(
        1,
        args.max_steps + 1,
    ):
        sensor_row, physical = sense_world(
            env,
            lidar_mod,
            rgbd_mod,
            world,
            sensor_rng,
            args,
            camera_offset,
        )

        if integrated_task_complete(
            env,
            world,
            sensor_row,
            physical,
        ):
            terminal_reason = "SUCCESS"
            task_success = True
            break

        raw_action = predict_action(
            model,
            inv,
            model_features,
            sensor_row,
        )

        action = raw_action
        override_reason = ""

        if policy_name == "Hybrid_XGB":
            action, override_reason = apply_runtime_shell(
                shell_mod,
                raw_action,
                sensor_row,
            )

            if override_reason:
                override_count += 1

        t0 = time.perf_counter()

        execution_ok, camera_offset = execute_integrated_action(
            env,
            rgbd_mod,
            world,
            action,
            sensor_rng,
            args,
            camera_offset,
        )

        decision_execution_ms = (
            time.perf_counter() - t0
        ) * 1000.0

        if not execution_ok:
            execution_failures += 1

        step_rows.append({
            "episode": spec.episode,
            "policy": policy_name,
            "step": step,
            "initial_disturbances": initial_disturbances,

            **sensor_row,

            "raw_action": raw_action,
            "executed_action": action,
            "override_reason": override_reason,
            "execution_ok": int(execution_ok),
            "action_execution_ms": decision_execution_ms,
        })

    # final re-sense
    final_sensor, final_physical = sense_world(
        env,
        lidar_mod,
        rgbd_mod,
        world,
        sensor_rng,
        args,
        camera_offset,
    )

    if integrated_task_complete(
        env,
        world,
        final_sensor,
        final_physical,
    ):
        task_success = True
        terminal_reason = "SUCCESS"

    return {
        "episode": spec.episode,
        "policy": policy_name,
        "initial_disturbances": initial_disturbances,
        "n_initial_disturbances": len(
            spec.disturbances
        ),
        "task_success": int(
            task_success
        ),
        "terminal_reason": terminal_reason,
        "steps": len(
            step_rows
        ),
        "overrides": override_count,
        "execution_failures": execution_failures,

        "final_base_error_m": float(
            final_physical.base_xy_error_m
        ),
        "final_path_blocked": int(
            final_physical.path_blocked
        ),
        "final_perception_confidence": float(
            final_sensor["perception_confidence"]
        ),
        "final_shift_m": float(
            final_sensor["estimated_shift_m_filled"]
        ),
        "final_shift_available": int(
            final_sensor[
                "shift_measurement_available"
            ]
        ),
        "final_ik_feasible": int(
            final_physical.ik_feasible
        ),
    }, step_rows


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--episodes",
        type=int,
        default=60,
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=6,
    )

    # Sensor settings matched to prior studies.
    ap.add_argument(
        "--safety-margin",
        type=float,
        default=0.06,
    )
    ap.add_argument(
        "--occupancy-padding",
        type=float,
        default=0.10,
    )
    ap.add_argument(
        "--horizon",
        type=float,
        default=1.05,
    )
    ap.add_argument(
        "--heading-limit",
        type=float,
        default=50.0,
    )
    ap.add_argument(
        "--heading-step",
        type=float,
        default=2.0,
    )

    ap.add_argument(
        "--range-noise",
        type=float,
        default=0.015,
    )
    ap.add_argument(
        "--lidar-dropout",
        type=float,
        default=0.01,
    )

    ap.add_argument(
        "--depth-noise",
        type=float,
        default=0.010,
    )
    ap.add_argument(
        "--depth-dropout",
        type=float,
        default=0.03,
    )

    ap.add_argument(
        "--odom-noise",
        type=float,
        default=0.010,
    )

    ap.add_argument(
        "--reobserve-offset",
        type=float,
        default=0.18,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    env = load_module(
        ENV_PATH,
        "integrated_env",
    )

    lidar_mod = load_module(
        LIDAR_PATH,
        "integrated_lidar",
    )

    rgbd_mod = load_module(
        RGBD_PATH,
        "integrated_rgbd",
    )

    shell_mod = load_module(
        SHELL_PATH,
        "integrated_shell",
    )

    model, inv, model_features = load_distilled_xgb()

    specs = make_specs(
        args.episodes,
        args.seed,
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    episode_rows = []
    all_steps = []

    print()
    print("=" * 124)
    print("INTEGRATED CLOSED-LOOP SENSOR-GROUNDED RECOVERY")
    print("=" * 124)
    print(
        f"Episodes per policy={args.episodes} | "
        f"max_steps={args.max_steps} | "
        f"seed={args.seed}"
    )
    print(
        "Policies: Distilled_XGB vs Hybrid_XGB"
    )
    print()

    try:
        for policy_name in [
            "Distilled_XGB",
            "Hybrid_XGB",
        ]:
            print()
            print("-" * 124)
            print(policy_name)
            print("-" * 124)

            for spec in specs:
                result, steps = run_episode(
                    policy_name,
                    spec,
                    env,
                    lidar_mod,
                    rgbd_mod,
                    shell_mod,
                    model,
                    inv,
                    model_features,
                    args,
                )

                episode_rows.append(
                    result
                )
                all_steps.extend(
                    steps
                )

                if (
                    spec.episode <= 8
                    or spec.episode % 10 == 0
                    or spec.episode == args.episodes
                ):
                    print(
                        f"[{spec.episode:>3}/{args.episodes}] "
                        f"failures={result['initial_disturbances']:<65} | "
                        f"success={result['task_success']} | "
                        f"steps={result['steps']} | "
                        f"overrides={result['overrides']}"
                    )

    finally:
        p.disconnect()

    episodes_df = pd.DataFrame(
        episode_rows
    )

    steps_df = pd.DataFrame(
        all_steps
    )

    episodes_df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    steps_df.to_csv(
        STEPS_PATH,
        index=False,
    )

    summary_rows = []

    for policy, d in episodes_df.groupby(
        "policy"
    ):
        step_d = steps_df[
            steps_df["policy"] == policy
        ]

        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides_per_episode": d[
                "overrides"
            ].mean(),
            "execution_failure_rate_per_episode": d[
                "execution_failures"
            ].mean(),
            "mean_action_execution_ms": (
                step_d[
                    "action_execution_ms"
                ].mean()
                if len(step_d)
                else float("nan")
            ),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    family_rows = []

    for (
        policy,
        family,
    ), d in episodes_df.groupby(
        [
            "policy",
            "initial_disturbances",
        ]
    ):
        family_rows.append({
            "policy": policy,
            "initial_disturbances": family,
            "n": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
        })

    by_compound = pd.DataFrame(
        family_rows
    ).sort_values(
        ["n", "initial_disturbances"],
        ascending=[
            False,
            True,
        ],
    )

    by_compound.to_csv(
        BY_COMPOUND_PATH,
        index=False,
    )

    print()
    print("=" * 124)
    print("INTEGRATED CLOSED-LOOP RESULTS")
    print("=" * 124)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<15} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"overrides/ep={r['mean_overrides_per_episode']:.2f} | "
            f"execution_failures/ep={r['execution_failure_rate_per_episode']:.2f}"
        )

    print()
    print("Most common matched disturbance combinations:")
    print(
        by_compound.head(
            20
        ).to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(
        f"  {EPISODES_PATH}"
    )
    print(
        f"  {STEPS_PATH}"
    )
    print(
        f"  {SUMMARY_PATH}"
    )
    print(
        f"  {BY_COMPOUND_PATH}"
    )
    print()


if __name__ == "__main__":
    main()
