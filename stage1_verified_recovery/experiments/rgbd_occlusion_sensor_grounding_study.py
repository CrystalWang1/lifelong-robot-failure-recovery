r"""
experiments/rgbd_occlusion_sensor_grounding_study.py

RGB-D / target-occlusion sensor-grounding study.

Purpose
-------
Add a second realistic sensing channel after LiDAR.

Instead of directly setting:
    object_detected = True/False
    perception_confident = True/False
    object_moved = True/False

this study creates a physical target and occluder in PyBullet, then derives
perception evidence from ray-based RGB-D-like observations:

    physical target + occluder
        -> camera rays
        -> target visibility fraction
        -> noisy / dropped depth samples
        -> estimated target position
        -> confidence
        -> detected / uncertain / shifted state

This is not a photorealistic camera renderer. It is a lightweight geometric
RGB-D proxy designed for fast randomized experiments.

Recommended pilot
-----------------
py experiments\rgbd_occlusion_sensor_grounding_study.py --episodes 120 --seed 2027

Larger run
----------
py experiments\rgbd_occlusion_sensor_grounding_study.py --episodes 1200 --seed 2027

Outputs
-------
data/rgbd_occlusion_sensor_grounded_episodes.csv
results/rgbd_occlusion_sensor_grounded_summary.csv
results/rgbd_occlusion_sensor_grounded_by_scene.csv
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EPISODES_PATH = DATA_DIR / "rgbd_occlusion_sensor_grounded_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "rgbd_occlusion_sensor_grounded_summary.csv"
BY_SCENE_PATH = RESULTS_DIR / "rgbd_occlusion_sensor_grounded_by_scene.csv"


# =============================================================================
# GEOMETRY HELPERS
# =============================================================================

def create_box(center_xyz, half_extents, mass=0.0):
    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=center_xyz,
    )


def create_floor():
    collision = p.createCollisionShape(
        p.GEOM_PLANE,
    )

    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=collision,
    )


def sample_target_front_face(
    target_center,
    target_half_extents,
    nx=9,
    nz=9,
):
    """
    Sample points on the face of the target that faces the camera.

    Camera is assumed to be roughly at x=0 looking along +x.
    """
    cx, cy, cz = target_center
    hx, hy, hz = target_half_extents

    face_x = cx - hx - 0.002

    points = []

    for iy in range(nx):
        fy = -1.0 + 2.0 * iy / max(1, nx - 1)

        for iz in range(nz):
            fz = -1.0 + 2.0 * iz / max(1, nz - 1)

            y = cy + fy * hy * 0.92
            z = cz + fz * hz * 0.92

            points.append(
                (face_x, y, z)
            )

    return points


# =============================================================================
# RGB-D-LIKE SENSOR
# =============================================================================

def observe_target_rgbd(
    camera_xyz,
    target_id,
    target_center,
    target_half_extents,
    rng,
    depth_noise_sigma=0.010,
    depth_dropout_prob=0.03,
):
    """
    Ray-based RGB-D proxy.

    For each sampled point on the target:
      - cast a ray from camera to target point
      - if target is the first hit, the sample is visible
      - visible depth may be dropped
      - retained depth gets Gaussian noise

    Returns both raw sensor evidence and an estimated target position.
    """
    sample_points = sample_target_front_face(
        target_center,
        target_half_extents,
    )

    ray_from = [
        camera_xyz
        for _ in sample_points
    ]

    ray_to = sample_points

    hits = p.rayTestBatch(
        ray_from,
        ray_to,
    )

    visible_points = []
    noisy_depths = []
    valid_points = []

    cam_x, cam_y, cam_z = camera_xyz

    for target_point, hit in zip(
        sample_points,
        hits,
    ):
        hit_uid = int(hit[0])

        if hit_uid != target_id:
            continue

        visible_points.append(
            target_point
        )

        if rng.random() < depth_dropout_prob:
            continue

        dx = target_point[0] - cam_x
        dy = target_point[1] - cam_y
        dz = target_point[2] - cam_z

        true_depth = math.sqrt(
            dx * dx + dy * dy + dz * dz
        )

        measured_depth = (
            true_depth
            + rng.gauss(
                0.0,
                depth_noise_sigma,
            )
        )

        noisy_depths.append(
            measured_depth
        )

        # Approximate noisy 3-D point by preserving ray direction.
        if true_depth > 1e-9:
            scale = measured_depth / true_depth
        else:
            scale = 1.0

        px = cam_x + dx * scale
        py = cam_y + dy * scale
        pz = cam_z + dz * scale

        valid_points.append(
            (px, py, pz)
        )

    total_samples = len(sample_points)
    visible_count = len(visible_points)
    valid_depth_count = len(valid_points)

    visibility_fraction = (
        visible_count / total_samples
        if total_samples
        else 0.0
    )

    valid_depth_fraction = (
        valid_depth_count / total_samples
        if total_samples
        else 0.0
    )

    if valid_points:
        est_x = sum(v[0] for v in valid_points) / len(valid_points)
        est_y = sum(v[1] for v in valid_points) / len(valid_points)
        est_z = sum(v[2] for v in valid_points) / len(valid_points)

        depth_mean = sum(noisy_depths) / len(noisy_depths)

        if len(noisy_depths) > 1:
            depth_var = sum(
                (d - depth_mean) ** 2
                for d in noisy_depths
            ) / (len(noisy_depths) - 1)

            depth_std = math.sqrt(
                max(0.0, depth_var)
            )
        else:
            depth_std = 0.0
    else:
        est_x = float("nan")
        est_y = float("nan")
        est_z = float("nan")
        depth_mean = float("nan")
        depth_std = float("nan")

    return {
        "total_samples": total_samples,
        "visible_count": visible_count,
        "valid_depth_count": valid_depth_count,
        "visibility_fraction": visibility_fraction,
        "valid_depth_fraction": valid_depth_fraction,
        "depth_mean_m": depth_mean,
        "depth_std_m": depth_std,
        "estimated_target_x": est_x,
        "estimated_target_y": est_y,
        "estimated_target_z": est_z,
    }


# =============================================================================
# SENSOR-DERIVED PERCEPTION STATE
# =============================================================================

def derive_perception_state(
    observation,
    nominal_target_xyz,
    shift_threshold_m=0.06,
):
    visibility = observation[
        "visibility_fraction"
    ]

    valid_fraction = observation[
        "valid_depth_fraction"
    ]

    depth_std = observation[
        "depth_std_m"
    ]

    detected = int(
        observation["valid_depth_count"] >= 4
        and visibility >= 0.08
    )

    if not detected:
        confidence = 0.0

    else:
        visibility_score = min(
            1.0,
            visibility / 0.70,
        )

        depth_support = min(
            1.0,
            valid_fraction / 0.60,
        )

        if math.isnan(depth_std):
            stability_score = 0.0
        else:
            stability_score = max(
                0.0,
                1.0 - depth_std / 0.05,
            )

        confidence = (
            0.45 * visibility_score
            + 0.35 * depth_support
            + 0.20 * stability_score
        )

        confidence = float(
            max(
                0.0,
                min(
                    1.0,
                    confidence,
                ),
            )
        )

    perception_confident = int(
        detected
        and confidence >= 0.65
    )

    if detected:
        dx = (
            observation["estimated_target_x"]
            - nominal_target_xyz[0]
        )
        dy = (
            observation["estimated_target_y"]
            - nominal_target_xyz[1]
        )
        dz = (
            observation["estimated_target_z"]
            - nominal_target_xyz[2]
        )

        estimated_shift_m = math.sqrt(
            dx * dx + dy * dy + dz * dz
        )

        object_shifted = int(
            estimated_shift_m
            >= shift_threshold_m
        )
    else:
        estimated_shift_m = float("nan")
        object_shifted = 0

    return {
        "object_detected": detected,
        "perception_confident": perception_confident,
        "perception_confidence": confidence,
        "estimated_shift_m": estimated_shift_m,
        "object_shifted": object_shifted,
    }


# =============================================================================
# RANDOM PHYSICAL SCENES
# =============================================================================

def build_random_scene(rng):
    """
    Randomized target/occlusion conditions.

    Scene labels are retained only for evaluation/analysis.
    Sensor-derived decisions do not use the scene label.
    """
    p.resetSimulation()
    create_floor()

    camera_xyz = (
        0.0,
        0.0,
        0.72,
    )

    nominal_target_xyz = (
        1.35,
        0.0,
        0.45,
    )

    target_half = (
        0.06,
        0.11,
        0.16,
    )

    scene = rng.choice([
        "CLEAR",
        "PARTIAL_OCCLUSION",
        "HEAVY_OCCLUSION",
        "FULL_OCCLUSION",
        "TARGET_SHIFTED",
        "SHIFTED_PARTIAL_OCCLUSION",
    ])

    target_xyz = list(
        nominal_target_xyz
    )

    shifted_truth = 0

    if scene in {
        "TARGET_SHIFTED",
        "SHIFTED_PARTIAL_OCCLUSION",
    }:
        target_xyz[1] += rng.choice(
            [-1.0, 1.0]
        ) * rng.uniform(
            0.08,
            0.18,
        )

        target_xyz[0] += rng.uniform(
            -0.04,
            0.08,
        )

        shifted_truth = 1

    target_xyz = tuple(
        target_xyz
    )

    target_id = create_box(
        target_xyz,
        target_half,
    )

    occluder_ids = []

    if scene in {
        "PARTIAL_OCCLUSION",
        "SHIFTED_PARTIAL_OCCLUSION",
    }:
        occ_x = rng.uniform(
            0.70,
            1.05,
        )

        # Occluder overlaps only part of target projection.
        side = rng.choice(
            [-1.0, 1.0]
        )

        occ_y = (
            target_xyz[1]
            + side * rng.uniform(
                0.07,
                0.13,
            )
        )

        occ_z = rng.uniform(
            0.36,
            0.54,
        )

        occ = create_box(
            (
                occ_x,
                occ_y,
                occ_z,
            ),
            (
                rng.uniform(
                    0.04,
                    0.08,
                ),
                rng.uniform(
                    0.05,
                    0.09,
                ),
                rng.uniform(
                    0.12,
                    0.20,
                ),
            ),
        )

        occluder_ids.append(
            occ
        )

    elif scene == "HEAVY_OCCLUSION":
        occ_x = rng.uniform(
            0.70,
            1.00,
        )

        occ = create_box(
            (
                occ_x,
                target_xyz[1]
                + rng.uniform(
                    -0.025,
                    0.025,
                ),
                target_xyz[2]
                + rng.uniform(
                    -0.02,
                    0.02,
                ),
            ),
            (
                rng.uniform(
                    0.05,
                    0.09,
                ),
                rng.uniform(
                    0.09,
                    0.13,
                ),
                rng.uniform(
                    0.14,
                    0.19,
                ),
            ),
        )

        occluder_ids.append(
            occ
        )

    elif scene == "FULL_OCCLUSION":
        occ_x = rng.uniform(
            0.70,
            1.00,
        )

        occ = create_box(
            (
                occ_x,
                target_xyz[1],
                target_xyz[2],
            ),
            (
                0.08,
                0.18,
                0.24,
            ),
        )

        occluder_ids.append(
            occ
        )

    p.stepSimulation()

    return {
        "scene": scene,
        "camera_xyz": camera_xyz,
        "nominal_target_xyz": nominal_target_xyz,
        "target_xyz": target_xyz,
        "target_half": target_half,
        "target_id": target_id,
        "occluder_ids": occluder_ids,
        "true_object_shifted": shifted_truth,
    }


# =============================================================================
# PRIVILEGED GROUND TRUTH
# =============================================================================

def noiseless_visibility_fraction(
    camera_xyz,
    target_id,
    target_xyz,
    target_half,
):
    sample_points = sample_target_front_face(
        target_xyz,
        target_half,
    )

    hits = p.rayTestBatch(
        [camera_xyz] * len(sample_points),
        sample_points,
    )

    visible = sum(
        1
        for hit in hits
        if int(hit[0]) == target_id
    )

    return (
        visible / len(sample_points)
        if sample_points
        else 0.0
    )


def derive_truth(scene_data):
    vis = noiseless_visibility_fraction(
        scene_data["camera_xyz"],
        scene_data["target_id"],
        scene_data["target_xyz"],
        scene_data["target_half"],
    )

    true_detected = int(
        vis >= 0.08
    )

    # "Confident" is defined as having enough clean geometric visibility
    # for reliable target localization.
    true_confident = int(
        vis >= 0.45
    )

    return {
        "true_visibility_fraction": vis,
        "true_object_detected": true_detected,
        "true_perception_confident": true_confident,
        "true_object_shifted": scene_data[
            "true_object_shifted"
        ],
    }


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--episodes",
        type=int,
        default=120,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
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
        "--llm-confidence-threshold",
        type=float,
        default=0.65,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    rng = random.Random(
        args.seed
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    rows = []

    print()
    print("=" * 118)
    print("RGB-D OCCLUSION SENSOR-GROUNDING STUDY")
    print("=" * 118)
    print(f"Episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print(
        f"Depth noise sigma={args.depth_noise:.3f} m | "
        f"dropout={args.depth_dropout:.3f}"
    )
    print()

    try:
        for ep in range(
            1,
            args.episodes + 1,
        ):
            scene_data = build_random_scene(
                rng
            )

            obs = observe_target_rgbd(
                camera_xyz=scene_data[
                    "camera_xyz"
                ],
                target_id=scene_data[
                    "target_id"
                ],
                target_center=scene_data[
                    "target_xyz"
                ],
                target_half_extents=scene_data[
                    "target_half"
                ],
                rng=rng,
                depth_noise_sigma=args.depth_noise,
                depth_dropout_prob=args.depth_dropout,
            )

            derived = derive_perception_state(
                obs,
                nominal_target_xyz=scene_data[
                    "nominal_target_xyz"
                ],
            )

            truth = derive_truth(
                scene_data
            )

            detected_correct = int(
                derived["object_detected"]
                == truth["true_object_detected"]
            )

            confidence_correct = int(
                derived["perception_confident"]
                == truth[
                    "true_perception_confident"
                ]
            )

            shifted_correct = int(
                derived["object_shifted"]
                == truth[
                    "true_object_shifted"
                ]
            )

            # Escalate when target exists but perception is not confidently
            # resolved, or when confidence is near the decision boundary.
            llm_escalation = int(
                (
                    derived[
                        "object_detected"
                    ] == 0
                )
                or
                (
                    derived[
                        "perception_confidence"
                    ]
                    < args.llm_confidence_threshold
                )
            )

            row = {
                "episode": ep,
                "scene": scene_data[
                    "scene"
                ],

                "true_target_x": scene_data[
                    "target_xyz"
                ][0],
                "true_target_y": scene_data[
                    "target_xyz"
                ][1],
                "true_target_z": scene_data[
                    "target_xyz"
                ][2],

                **obs,
                **derived,
                **truth,

                "detected_correct": detected_correct,
                "confidence_correct": confidence_correct,
                "shifted_correct": shifted_correct,

                "llm_escalation_candidate": llm_escalation,
            }

            rows.append(
                row
            )

            if (
                ep <= 8
                or ep % 25 == 0
                or ep == args.episodes
            ):
                shift_text = (
                    "nan"
                    if math.isnan(
                        derived[
                            "estimated_shift_m"
                        ]
                    )
                    else
                    f"{derived['estimated_shift_m']:.3f}"
                )

                print(
                    f"[{ep:>4}/{args.episodes}] "
                    f"{scene_data['scene']:<27} | "
                    f"vis={obs['visibility_fraction']:.2f} | "
                    f"depth={obs['valid_depth_fraction']:.2f} | "
                    f"det={derived['object_detected']} | "
                    f"conf={derived['perception_confidence']:.2f} | "
                    f"shift={shift_text} | "
                    f"moved={derived['object_shifted']} | "
                    f"LLM={'YES' if llm_escalation else 'no'}"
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

    overall = pd.DataFrame([
        {
            "metric": "object_detection_accuracy",
            "value": df[
                "detected_correct"
            ].mean(),
        },
        {
            "metric": "perception_confidence_accuracy",
            "value": df[
                "confidence_correct"
            ].mean(),
        },
        {
            "metric": "object_shift_accuracy",
            "value": df[
                "shifted_correct"
            ].mean(),
        },
        {
            "metric": "llm_escalation_rate",
            "value": df[
                "llm_escalation_candidate"
            ].mean(),
        },
        {
            "metric": "mean_visibility_fraction",
            "value": df[
                "visibility_fraction"
            ].mean(),
        },
        {
            "metric": "mean_perception_confidence",
            "value": df[
                "perception_confidence"
            ].mean(),
        },
    ])

    overall.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    by_scene = (
        df.groupby(
            "scene",
            dropna=False,
        )
        .agg(
            episodes=(
                "episode",
                "count",
            ),
            object_detection_accuracy=(
                "detected_correct",
                "mean",
            ),
            perception_confidence_accuracy=(
                "confidence_correct",
                "mean",
            ),
            object_shift_accuracy=(
                "shifted_correct",
                "mean",
            ),
            mean_visibility_fraction=(
                "visibility_fraction",
                "mean",
            ),
            mean_perception_confidence=(
                "perception_confidence",
                "mean",
            ),
            llm_escalation_rate=(
                "llm_escalation_candidate",
                "mean",
            ),
        )
        .reset_index()
    )

    by_scene.to_csv(
        BY_SCENE_PATH,
        index=False,
    )

    print()
    print("=" * 118)
    print("RGB-D SENSOR-GROUNDING RESULTS")
    print("=" * 118)

    print(
        f"Object-detection accuracy: "
        f"{df['detected_correct'].mean()*100:.2f}%"
    )

    print(
        f"Perception-confidence accuracy: "
        f"{df['confidence_correct'].mean()*100:.2f}%"
    )

    print(
        f"Object-shift accuracy: "
        f"{df['shifted_correct'].mean()*100:.2f}%"
    )

    print(
        f"LLM-escalation candidate rate: "
        f"{df['llm_escalation_candidate'].mean()*100:.2f}%"
    )

    print()
    print("By scene:")
    print(
        by_scene.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_SCENE_PATH}")
    print()


if __name__ == "__main__":
    main()
