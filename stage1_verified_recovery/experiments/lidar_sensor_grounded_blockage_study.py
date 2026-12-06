r"""
experiments/lidar_sensor_grounded_blockage_study.py

Sensor-grounded path blockage study for the MiR250 + UR5 recovery project.

Goal
----
Move away from directly setting:
    path_blocked = True / False

Instead:
    1. Randomly place physical obstacles.
    2. Simulate a simple planar LiDAR using PyBullet ray tests.
    3. Derive route-clearance features from the synthetic scan.
    4. Classify the navigation situation from sensor evidence.
    5. Feed the derived state into the recovery stack.

This is the first realism upgrade toward:
    random disturbance
      -> simulated sensor
      -> derived state
      -> recovery policy / LLM escalation

This script is intentionally focused on LiDAR/path blockage only.
It does NOT yet replace RGB-D or perception-confidence logic.

Pilot:
    py experiments\lidar_sensor_grounded_blockage_study.py --episodes 60 --seed 2027

Larger run:
    py experiments\lidar_sensor_grounded_blockage_study.py --episodes 600 --seed 2027

Outputs:
    data/lidar_sensor_grounded_episodes.csv
    results/lidar_sensor_grounded_summary.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from pathlib import Path

import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"

EPISODES_PATH = DATA_DIR / "lidar_sensor_grounded_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "lidar_sensor_grounded_summary.csv"


# =============================================================================
# LOAD ENV
# =============================================================================

def load_env():
    if not ENV_PATH.exists():
        raise FileNotFoundError(f"Required environment not found:\n  {ENV_PATH}")

    spec = importlib.util.spec_from_file_location("lidar_env", ENV_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidar_env"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# SYNTHETIC LIDAR
# =============================================================================

def yaw_from_quat(quat):
    return p.getEulerFromQuaternion(quat)[2]


def simulate_lidar(
    base_id,
    num_rays=181,
    fov_deg=180.0,
    max_range=2.5,
    sensor_height=0.22,
):
    """
    Simple planar LiDAR around the mobile base.

    Returns a DataFrame with:
        angle_deg
        range_m
        hit_uid
    """
    base_pos, base_quat = p.getBasePositionAndOrientation(base_id)
    yaw = yaw_from_quat(base_quat)

    start = (
        base_pos[0],
        base_pos[1],
        base_pos[2] + sensor_height,
    )

    angles = [
        -fov_deg / 2.0 + i * (fov_deg / (num_rays - 1))
        for i in range(num_rays)
    ]

    ray_from = []
    ray_to = []

    for a_deg in angles:
        a = yaw + math.radians(a_deg)
        ray_from.append(start)
        ray_to.append(
            (
                start[0] + max_range * math.cos(a),
                start[1] + max_range * math.sin(a),
                start[2],
            )
        )

    hits = p.rayTestBatch(ray_from, ray_to)

    rows = []

    for a_deg, hit in zip(angles, hits):
        uid = int(hit[0])
        hit_fraction = float(hit[2])

        if uid < 0:
            dist = max_range
        else:
            dist = max_range * hit_fraction

        rows.append({
            "angle_deg": float(a_deg),
            "range_m": float(dist),
            "hit_uid": uid,
        })

    return pd.DataFrame(rows)


# =============================================================================
# SENSOR FEATURE EXTRACTION
# =============================================================================

def sector_min(scan, lo, hi):
    d = scan[
        (scan["angle_deg"] >= lo)
        & (scan["angle_deg"] <= hi)
    ]
    return float(d["range_m"].min())


def sector_mean(scan, lo, hi):
    d = scan[
        (scan["angle_deg"] >= lo)
        & (scan["angle_deg"] <= hi)
    ]
    return float(d["range_m"].mean())


def blockage_fraction(scan, lo, hi, threshold_m):
    d = scan[
        (scan["angle_deg"] >= lo)
        & (scan["angle_deg"] <= hi)
    ]
    return float(
        (d["range_m"] < threshold_m).mean()
    )


def extract_lidar_features(scan):
    """
    Convert raw LiDAR rays into interpretable sensor evidence.
    """
    return {
        "front_min_clearance_m": sector_min(scan, -20, 20),
        "front_mean_clearance_m": sector_mean(scan, -20, 20),

        "left_min_clearance_m": sector_min(scan, 25, 80),
        "right_min_clearance_m": sector_min(scan, -80, -25),

        "front_blockage_fraction": blockage_fraction(
            scan,
            -25,
            25,
            0.75,
        ),

        "near_blockage_fraction": blockage_fraction(
            scan,
            -40,
            40,
            0.55,
        ),
    }


def derive_navigation_state(features):
    """
    Sensor-grounded navigation interpretation.

    Important:
    This does NOT use any manually assigned path_blocked flag.

    Returns:
        blockage_level
        path_blocked
        alternate_path_available
        sensor_confidence
    """
    front_min = features["front_min_clearance_m"]
    front_frac = features["front_blockage_fraction"]
    left = features["left_min_clearance_m"]
    right = features["right_min_clearance_m"]

    if front_min < 0.35 or front_frac >= 0.65:
        blockage_level = "SEVERE"
    elif front_min < 0.65 or front_frac >= 0.30:
        blockage_level = "PARTIAL"
    else:
        blockage_level = "CLEAR"

    path_blocked = blockage_level in {
        "PARTIAL",
        "SEVERE",
    }

    # Approximate side corridor availability.
    alternate_path_available = bool(
        max(left, right) >= 0.65
    )

    # Confidence is intentionally continuous rather than Boolean.
    if blockage_level == "CLEAR":
        margin = min(
            1.0,
            max(
                0.0,
                (front_min - 0.65) / 0.75,
            ),
        )
    else:
        margin = min(
            1.0,
            max(
                abs(front_min - 0.50) / 0.50,
                abs(front_frac - 0.30),
            ),
        )

    sensor_confidence = float(
        min(1.0, max(0.0, 0.55 + 0.45 * margin))
    )

    return {
        "blockage_level": blockage_level,
        "path_blocked": int(path_blocked),
        "alternate_path_available": int(
            alternate_path_available
        ),
        "sensor_confidence": sensor_confidence,
    }


# =============================================================================
# WORLD RANDOMIZATION
# =============================================================================

def create_box_obstacle(
    center_xyz,
    half_extents,
):
    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=center_xyz,
    )


def randomize_obstacle_scene(env, rng):
    """
    Generate one of several realistic navigation conditions:

        CLEAR
        PARTIAL_CENTER
        PARTIAL_LEFT
        PARTIAL_RIGHT
        FULL_BLOCK
        NARROW_GAP

    The "true" scene category is used only for evaluation.
    Recovery logic will see LiDAR-derived evidence.
    """
    scene = rng.choice([
        "CLEAR",
        "PARTIAL_CENTER",
        "PARTIAL_LEFT",
        "PARTIAL_RIGHT",
        "FULL_BLOCK",
        "NARROW_GAP",
    ])

    world = env.make_world(
        "PATH_BLOCKED_PLUS_OBJECT_MOVED"
    )

    # Remove the environment's default obstacle so only our randomized
    # sensor-grounded geometry remains.
    if world.obstacle_id is not None:
        try:
            p.removeBody(world.obstacle_id)
        except Exception:
            pass
        world.obstacle_id = None

    env.move_robot_rigid(
        world,
        (
            rng.uniform(-0.015, 0.015),
            rng.uniform(-0.015, 0.015),
            env.BASE_START[2],
        ),
    )

    world.navigation_complete = False

    obstacles = []

    if scene == "CLEAR":
        pass

    elif scene == "PARTIAL_CENTER":
        x = rng.uniform(0.55, 0.85)
        y = rng.uniform(-0.08, 0.08)
        obs = create_box_obstacle(
            (x, y, 0.22),
            (
                rng.uniform(0.12, 0.18),
                rng.uniform(0.10, 0.18),
                0.22,
            ),
        )
        obstacles.append(obs)

    elif scene == "PARTIAL_LEFT":
        x = rng.uniform(0.55, 0.85)
        y = rng.uniform(0.20, 0.34)
        obs = create_box_obstacle(
            (x, y, 0.22),
            (
                rng.uniform(0.14, 0.20),
                rng.uniform(0.16, 0.22),
                0.22,
            ),
        )
        obstacles.append(obs)

    elif scene == "PARTIAL_RIGHT":
        x = rng.uniform(0.55, 0.85)
        y = rng.uniform(-0.34, -0.20)
        obs = create_box_obstacle(
            (x, y, 0.22),
            (
                rng.uniform(0.14, 0.20),
                rng.uniform(0.16, 0.22),
                0.22,
            ),
        )
        obstacles.append(obs)

    elif scene == "FULL_BLOCK":
        x = rng.uniform(0.55, 0.80)
        obs = create_box_obstacle(
            (x, 0.0, 0.22),
            (
                rng.uniform(0.12, 0.18),
                rng.uniform(0.40, 0.52),
                0.22,
            ),
        )
        obstacles.append(obs)

    elif scene == "NARROW_GAP":
        x = rng.uniform(0.58, 0.78)

        left_obs = create_box_obstacle(
            (x, 0.42, 0.22),
            (
                0.15,
                rng.uniform(0.20, 0.25),
                0.22,
            ),
        )

        right_obs = create_box_obstacle(
            (x, -0.42, 0.22),
            (
                0.15,
                rng.uniform(0.20, 0.25),
                0.22,
            ),
        )

        obstacles.extend(
            [left_obs, right_obs]
        )

    p.stepSimulation()

    return world, scene, obstacles


# =============================================================================
# GROUND TRUTH
# =============================================================================

def scene_ground_truth(scene):
    """
    Evaluation-only ground truth.

    This is not passed to the controller.
    """
    if scene == "CLEAR":
        return {
            "true_path_blocked": 0,
            "true_alternate_available": 1,
        }

    if scene in {
        "PARTIAL_CENTER",
        "PARTIAL_LEFT",
        "PARTIAL_RIGHT",
        "NARROW_GAP",
    }:
        return {
            "true_path_blocked": 1,
            "true_alternate_available": 1,
        }

    if scene == "FULL_BLOCK":
        return {
            "true_path_blocked": 1,
            "true_alternate_available": 0,
        }

    raise ValueError(scene)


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

    return ap.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    env = load_env()

    client = p.connect(p.DIRECT)

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    rows = []

    print()
    print("=" * 108)
    print("LIDAR SENSOR-GROUNDED PATH BLOCKAGE STUDY")
    print("=" * 108)
    print(f"Episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print()

    try:
        for ep in range(
            1,
            args.episodes + 1,
        ):
            world, scene, _ = randomize_obstacle_scene(
                env,
                rng,
            )

            scan = simulate_lidar(
                world.base_id,
            )

            features = extract_lidar_features(
                scan
            )

            derived = derive_navigation_state(
                features
            )

            truth = scene_ground_truth(
                scene
            )

            blocked_correct = int(
                derived["path_blocked"]
                == truth["true_path_blocked"]
            )

            alternate_correct = int(
                derived["alternate_path_available"]
                == truth["true_alternate_available"]
            )

            row = {
                "episode": ep,
                "scene": scene,
                **features,
                **derived,
                **truth,
                "blocked_correct": blocked_correct,
                "alternate_correct": alternate_correct,
            }

            rows.append(row)

            if (
                ep <= 5
                or ep % 20 == 0
                or ep == args.episodes
            ):
                print(
                    f"[{ep:>4}/{args.episodes}] "
                    f"scene={scene:<15} | "
                    f"front_min={features['front_min_clearance_m']:.2f} m | "
                    f"block_frac={features['front_blockage_fraction']:.2f} | "
                    f"derived={derived['blockage_level']:<7} | "
                    f"path_blocked={derived['path_blocked']} | "
                    f"alt={derived['alternate_path_available']} | "
                    f"confidence={derived['sensor_confidence']:.2f}"
                )

    finally:
        p.disconnect()

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    summary_rows = []

    summary_rows.append({
        "group": "OVERALL",
        "episodes": len(df),
        "path_blocked_accuracy": df["blocked_correct"].mean(),
        "alternate_path_accuracy": df["alternate_correct"].mean(),
        "mean_sensor_confidence": df["sensor_confidence"].mean(),
    })

    for scene in sorted(
        df["scene"].unique()
    ):
        d = df[
            df["scene"] == scene
        ]

        summary_rows.append({
            "group": scene,
            "episodes": len(d),
            "path_blocked_accuracy": d["blocked_correct"].mean(),
            "alternate_path_accuracy": d["alternate_correct"].mean(),
            "mean_sensor_confidence": d["sensor_confidence"].mean(),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print()
    print("=" * 108)
    print("SENSOR-GROUNDED DETECTION RESULTS")
    print("=" * 108)
    print(
        f"Path-blocked accuracy: "
        f"{df['blocked_correct'].mean()*100:.2f}%"
    )
    print(
        f"Alternate-path accuracy: "
        f"{df['alternate_correct'].mean()*100:.2f}%"
    )
    print(
        f"Mean sensor confidence: "
        f"{df['sensor_confidence'].mean():.3f}"
    )

    print()
    print("By scene:")
    print(
        summary[
            summary["group"] != "OVERALL"
        ].to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {SUMMARY_PATH}")
    print()


if __name__ == "__main__":
    main()
