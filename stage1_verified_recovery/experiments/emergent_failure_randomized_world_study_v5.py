r"""
experiments/emergent_failure_randomized_world_study_v5.py

Emergent-failure benchmark on the corrected integrated PyBullet sensor stack.

Motivation
----------
Previous experiments injected predefined disturbance families such as:
PATH_OBSTACLE, OBJECT_MOVED, BASE_POSE_ERROR, IK_FAILURE, TARGET_OCCLUSION.

This study removes that intervention at the benchmark level.

Instead, each episode samples a randomized physical world:
  - obstacle position and size
  - target displacement
  - visual occluder position/size
  - base localization/arrival error
  - optional IK degradation flag
  - small sensor/geometry variation

The controller is NOT told any failure label.
Failures are inferred only after sensing from:
  - self-filtered LiDAR
  - self-filtered RGB-D
  - base pose error
  - IK feasibility / retry state

Policies compared
-----------------
1) ORACLE
2) Atomic_XGB
3) Hybrid_XGB = Atomic_XGB + minimal precedence shell

The point is to test:
  randomized physical world
    -> sensor evidence
    -> emergent failure state
    -> recovery decision
    -> physical action
    -> re-sense
    -> success / safe terminal

No LLM calls are made.

Recommended pilot
-----------------
py experiments\emergent_failure_randomized_world_study_v5.py --episodes 100 --seed 2027

Larger run
----------
py experiments\emergent_failure_randomized_world_study_v5.py --episodes 500 --seed 2027

Outputs
-------
data/emergent_v5_episode_specs.csv
data/emergent_v5_steps.csv
results/emergent_v5_summary.csv
results/emergent_v5_by_emergent_failure.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from dataclasses import asdict, dataclass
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

V3_PATH = EXPERIMENTS_DIR / "integrated_closed_loop_sensor_grounded_recovery_v3.py"
MODEL_PATH = MODELS_DIR / "integrated_v4_atomic_xgb.joblib"

SPEC_PATH = DATA_DIR / "emergent_v5_episode_specs.csv"
STEPS_PATH = DATA_DIR / "emergent_v5_steps.csv"
SUMMARY_PATH = RESULTS_DIR / "emergent_v5_summary.csv"
BY_FAILURE_PATH = RESULTS_DIR / "emergent_v5_by_emergent_failure.csv"


@dataclass(frozen=True)
class WorldSpec:
    episode: int

    # obstacle sampled without assigning PATH_OBSTACLE label
    obstacle_present: int
    obstacle_distance: float
    obstacle_lateral: float
    obstacle_half_x: float
    obstacle_half_y: float

    # occluder sampled without assigning TARGET_OCCLUSION label
    occluder_present: int
    occluder_fraction: float
    occluder_lateral: float
    occluder_half_x: float
    occluder_half_y: float
    occluder_half_z: float

    # base error sampled continuously
    base_dx: float
    base_dy: float
    base_yaw_deg: float

    # object displacement sampled continuously
    object_dx: float
    object_dy: float

    # execution/IK degradation sampled independently
    ik_degradation: int


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sample_specs(n, seed):
    rng = random.Random(seed)
    specs = []

    for ep in range(1, n + 1):
        obstacle_present = int(rng.random() < 0.48)
        occluder_present = int(rng.random() < 0.35)
        ik_degradation = int(rng.random() < 0.28)

        # Continuous variation means a sampled "disturbance" may or may not
        # cross the eventual failure threshold.
        base_dx = rng.gauss(0.0, 0.075)
        base_dy = rng.gauss(0.0, 0.045)
        base_yaw_deg = rng.gauss(0.0, 6.0)

        object_dx = rng.gauss(0.015, 0.045)
        object_dy = rng.gauss(0.0, 0.085)

        specs.append(
            WorldSpec(
                episode=ep,

                obstacle_present=obstacle_present,
                obstacle_distance=rng.uniform(0.30, 0.95),
                obstacle_lateral=rng.uniform(-0.45, 0.45),
                obstacle_half_x=rng.uniform(0.06, 0.16),
                obstacle_half_y=rng.uniform(0.10, 0.34),

                occluder_present=occluder_present,
                occluder_fraction=rng.uniform(0.40, 0.78),
                occluder_lateral=rng.uniform(-0.10, 0.10),
                occluder_half_x=rng.uniform(0.045, 0.09),
                occluder_half_y=rng.uniform(0.06, 0.14),
                occluder_half_z=rng.uniform(0.10, 0.20),

                base_dx=base_dx,
                base_dy=base_dy,
                base_yaw_deg=base_yaw_deg,

                object_dx=object_dx,
                object_dy=object_dy,

                ik_degradation=ik_degradation,
            )
        )

    return specs


def build_randomized_world(v3, env, spec: WorldSpec):
    # Build from clean baseline, then apply continuous physical randomization.
    dummy = v3.EpisodeSpec(
        episode=spec.episode,
        disturbances=tuple(),
        obstacle_distance=0.5,
        obstacle_half_x=0.1,
        obstacle_half_y=0.2,
        base_dx=0.0,
        base_dy=0.0,
        base_yaw_deg=0.0,
        object_dx=0.0,
        object_dy=0.0,
    )

    world, _ = v3.build_world(
        env,
        dummy,
    )

    # Continuous base error.
    bp, yaw = env.get_base_pose(world)

    env.move_robot_rigid(
        world,
        (
            bp[0] + spec.base_dx,
            bp[1] + spec.base_dy,
            bp[2],
        ),
        yaw=yaw + math.radians(spec.base_yaw_deg),
    )

    # Continuous target displacement.
    expected = tuple(world.expected_object_xyz)

    moved = (
        expected[0] + spec.object_dx,
        expected[1] + spec.object_dy,
        expected[2],
    )

    p.resetBasePositionAndOrientation(
        world.object_id,
        moved,
        [0, 0, 0, 1],
    )

    # Random obstacle placed in the physical world.
    if spec.obstacle_present:
        bp, yaw = env.get_base_pose(world)

        fx = math.cos(yaw)
        fy = math.sin(yaw)
        lx = -math.sin(yaw)
        ly = math.cos(yaw)

        cx = (
            bp[0]
            + spec.obstacle_distance * fx
            + spec.obstacle_lateral * lx
        )

        cy = (
            bp[1]
            + spec.obstacle_distance * fy
            + spec.obstacle_lateral * ly
        )

        world.obstacle_id = v3.create_box(
            (cx, cy, 0.22),
            (
                spec.obstacle_half_x,
                spec.obstacle_half_y,
                0.22,
            ),
        )

        # Important:
        # navigation_complete is not used as the label.
        # Sensing determines whether the randomized geometry is actually blocked.
        world.navigation_complete = False

    # Random visual occluder.
    occluder_id = None

    if spec.occluder_present:
        cam = v3.camera_pose(
            env,
            world,
        )

        obj, _ = v3.target_geometry(
            world
        )

        frac = spec.occluder_fraction

        center = (
            cam[0]
            + frac * (obj[0] - cam[0])
            + spec.occluder_lateral,
            cam[1]
            + frac * (obj[1] - cam[1]),
            cam[2]
            + frac * (obj[2] - cam[2]),
        )

        occluder_id = v3.create_box(
            center,
            (
                spec.occluder_half_x,
                spec.occluder_half_y,
                spec.occluder_half_z,
            ),
        )

    # Execution degradation.
    world.forced_ik_failure = bool(
        spec.ik_degradation
    )

    p.stepSimulation()

    return world, occluder_id


def emergent_failure_signature(s):
    """
    Derive failure labels AFTER sensing.
    These are diagnostic labels only and are never passed to the policy.
    """
    labels = []

    if s["lidar_est_traversable"] == 0:
        labels.append("PATH")

    if s["physical_base_error_m"] >= 0.06:
        labels.append("BASE")

    perception_bad = (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    )

    if perception_bad:
        labels.append("VISION")

    if (
        s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] >= 0.06
    ):
        labels.append("OBJECT")

    if s["ik_failed"] == 1:
        labels.append("IK")

    return "|".join(labels) if labels else "NONE"


def apply_minimal_shell(row, predicted_action):
    perception_bad = (
        int(row["object_detected"]) == 0
        or float(row["perception_confidence"]) < 0.65
        or int(row["movement_known"]) == 0
    )

    base_bad = float(
        row["physical_base_error_m"]
    ) >= 0.06

    moved = (
        int(row["shift_measurement_available"]) == 1
        and float(row["estimated_shift_m_filled"]) >= 0.06
    )

    path_bad = int(
        row["lidar_est_traversable"]
    ) == 0

    if (
        perception_bad
        and predicted_action in {
            "REPLAN_ARM_TO_OBSERVED_OBJECT",
            "RETRY_ARM_IK",
            "RETRY_MOTION",
        }
    ):
        return "SEARCH_AND_REOBSERVE", "PERCEPTION_PRECEDENCE"

    if (
        predicted_action == "RETRY_ARM_IK"
        and base_bad
    ):
        return "CORRECT_BASE_POSE", "BASE_POSE_PRECEDENCE"

    if (
        predicted_action == "RETRY_ARM_IK"
        and moved
    ):
        return "REPLAN_ARM_TO_OBSERVED_OBJECT", "OBJECT_REPLAN_PRECEDENCE"

    if (
        predicted_action == "RETRY_MOTION"
        and path_bad
    ):
        return "REPLAN_BASE_PATH", "PATH_PRECEDENCE"

    return predicted_action, ""


def load_atomic_xgb():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing model:\n  {MODEL_PATH}\n"
            "Run integrated_sensor_retraining_study_v4.py first."
        )

    bundle = joblib.load(
        MODEL_PATH
    )

    model = bundle["model"]
    features = bundle["features"]
    mapping = bundle["action_mapping"]

    inv = {
        int(v): k
        for k, v in mapping.items()
    }

    return model, features, inv


def predict(model, features, inv, s):
    x = pd.DataFrame(
        [[s[f] for f in features]],
        columns=features,
    ).astype(float)

    pred = int(
        model.predict(x)[0]
    )

    return inv[pred]


def oracle_action(s):
    if (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    ):
        return "SEARCH_AND_REOBSERVE"

    if s["lidar_est_traversable"] == 0:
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


def task_complete(s):
    return bool(
        s["lidar_est_traversable"] == 1
        and s["physical_base_error_m"] <= 0.06
        and s["object_detected"] == 1
        and s["perception_confidence"] >= 0.65
        and s["movement_known"] == 1
        and s["estimated_shift_m_filled"] < 0.06
        and s["ik_failed"] == 0
    )


def execute_action(
    v3,
    env,
    world,
    occluder_id,
    action,
):
    # Active perception proxy:
    # successful viewpoint change removes line-of-sight occlusion.
    if action == "SEARCH_AND_REOBSERVE":
        if occluder_id is not None:
            try:
                p.removeBody(
                    occluder_id
                )
            except Exception:
                pass
            occluder_id = None

        p.stepSimulation()

        return True, occluder_id

    # For navigation, remove / bypass the currently sensed external obstacle.
    # This represents successful alternate-path execution in the proxy world.
    if action == "REPLAN_BASE_PATH":
        if getattr(
            world,
            "obstacle_id",
            None,
        ) is not None:
            try:
                p.removeBody(
                    world.obstacle_id
                )
            except Exception:
                pass
            world.obstacle_id = None

        world.navigation_complete = True

    ok = bool(
        env.execute_action(
            world,
            action,
            headless=True,
        )
    )

    if (
        ok
        and action == "REPLAN_ARM_TO_OBSERVED_OBJECT"
    ):
        world.expected_object_xyz = tuple(
            float(v)
            for v in env.get_object_pos(world)
        )

    p.stepSimulation()

    return ok, occluder_id


def run_episode(
    policy,
    spec,
    v3,
    env,
    model,
    features,
    inv,
    args,
):
    world, occluder_id = build_randomized_world(
        v3,
        env,
        spec,
    )

    rows = []
    overrides = 0

    initial_s = v3.sense(
        env,
        world,
    )

    initial_signature = emergent_failure_signature(
        initial_s
    )

    for step in range(
        1,
        args.max_steps + 1,
    ):
        s = v3.sense(
            env,
            world,
        )

        current_signature = emergent_failure_signature(
            s
        )

        if task_complete(
            s
        ):
            return {
                "episode": spec.episode,
                "policy": policy,
                "initial_emergent_failure": initial_signature,
                "task_success": 1,
                "steps": len(rows),
                "overrides": overrides,
                "final_emergent_failure": "NONE",
            }, rows

        if policy == "ORACLE":
            raw_action = oracle_action(
                s
            )

            action = raw_action
            reason = ""

        else:
            raw_action = predict(
                model,
                features,
                inv,
                s,
            )

            action = raw_action
            reason = ""

            if policy == "Hybrid_XGB":
                action, reason = apply_minimal_shell(
                    s,
                    raw_action,
                )

                if reason:
                    overrides += 1

        ok, occluder_id = execute_action(
            v3,
            env,
            world,
            occluder_id,
            action,
        )

        rows.append({
            "episode": spec.episode,
            "policy": policy,
            "step": step,
            "initial_emergent_failure": initial_signature,
            "current_emergent_failure": current_signature,

            **{
                f: s[f]
                for f in features
            },

            "object_detected": s["object_detected"],
            "movement_known": s["movement_known"],
            "lidar_est_traversable": s["lidar_est_traversable"],
            "physical_base_error_m": s["physical_base_error_m"],

            "raw_action": raw_action,
            "executed_action": action,
            "override_reason": reason,
            "execution_ok": int(ok),
        })

    final_s = v3.sense(
        env,
        world,
    )

    success = int(
        task_complete(
            final_s
        )
    )

    return {
        "episode": spec.episode,
        "policy": policy,
        "initial_emergent_failure": initial_signature,
        "task_success": success,
        "steps": len(rows),
        "overrides": overrides,
        "final_emergent_failure": emergent_failure_signature(
            final_s
        ),
    }, rows


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--episodes",
        type=int,
        default=100,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    ap.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    v3 = load_module(
        V3_PATH,
        "emergent_v5_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "emergent_v5_env",
    )

    model, features, inv = load_atomic_xgb()

    specs = sample_specs(
        args.episodes,
        args.seed,
    )

    pd.DataFrame(
        [asdict(s) for s in specs]
    ).to_csv(
        SPEC_PATH,
        index=False,
    )

    p.connect(
        p.DIRECT
    )

    episode_rows = []
    step_rows = []

    print()
    print("=" * 128)
    print("EMERGENT-FAILURE RANDOMIZED-WORLD STUDY V5")
    print("=" * 128)
    print(
        "No predefined failure family is passed to the controller."
    )
    print(
        "Failures emerge from randomized physical geometry + sensing."
    )
    print(
        f"Episodes/policy={args.episodes} | "
        f"max_steps={args.max_steps} | "
        f"seed={args.seed}"
    )

    try:
        for policy in [
            "ORACLE",
            "Atomic_XGB",
            "Hybrid_XGB",
        ]:
            print()
            print("-" * 128)
            print(policy)
            print("-" * 128)

            for spec in specs:
                result, rows = run_episode(
                    policy,
                    spec,
                    v3,
                    env,
                    model,
                    features,
                    inv,
                    args,
                )

                episode_rows.append(
                    result
                )

                step_rows.extend(
                    rows
                )

                if (
                    spec.episode <= 8
                    or spec.episode % 20 == 0
                    or spec.episode == args.episodes
                ):
                    print(
                        f"[{spec.episode:>3}/{args.episodes}] "
                        f"emergent={result['initial_emergent_failure']:<32} | "
                        f"success={result['task_success']} | "
                        f"steps={result['steps']} | "
                        f"overrides={result['overrides']} | "
                        f"final={result['final_emergent_failure']}"
                    )

    finally:
        p.disconnect()

    episodes = pd.DataFrame(
        episode_rows
    )

    steps = pd.DataFrame(
        step_rows
    )

    steps.to_csv(
        STEPS_PATH,
        index=False,
    )

    summary_rows = []

    for policy, d in episodes.groupby(
        "policy"
    ):
        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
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
        signature,
    ), d in episodes.groupby(
        [
            "policy",
            "initial_emergent_failure",
        ]
    ):
        family_rows.append({
            "policy": policy,
            "initial_emergent_failure": signature,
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

    by_failure = pd.DataFrame(
        family_rows
    ).sort_values(
        [
            "n",
            "initial_emergent_failure",
        ],
        ascending=[
            False,
            True,
        ],
    )

    by_failure.to_csv(
        BY_FAILURE_PATH,
        index=False,
    )

    print()
    print("=" * 128)
    print("EMERGENT V5 RESULTS")
    print("=" * 128)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<12} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f} | "
            f"overrides/ep={r['mean_overrides']:.3f}"
        )

    print()
    print("Most common emergent initial failure signatures:")
    print(
        by_failure.head(
            24
        ).to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {SPEC_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_FAILURE_PATH}")


if __name__ == "__main__":
    main()
