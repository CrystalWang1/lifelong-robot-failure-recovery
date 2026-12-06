r"""
experiments/rgbd_occlusion_sensor_grounding_study_v3.py

RGB-D sensor-grounding study V3.

Fixes two weaknesses found in V2:
1) Systematic center bias:
   V2 estimated the visible front face of the target, then compared that point
   directly with the nominal TARGET CENTER. Since target half-length in x is
   ~0.06 m, clear scenes appeared shifted by ~0.06 m.

   V3 reconstructs the target-center estimate by moving the observed front-face
   centroid inward by the known target half-depth.

2) Uncertainty-aware movement inference:
   If the target is poorly observed, V3 does not confidently declare
   "not moved." Instead it marks movement status as UNKNOWN and flags the case
   for escalation/re-observation.

Recommended pilot:
    py experiments\rgbd_occlusion_sensor_grounding_study_v3.py --episodes 120 --seed 2027

Outputs
-------
data/rgbd_occlusion_sensor_grounded_v3_episodes.csv
results/rgbd_occlusion_sensor_grounded_v3_summary.csv
results/rgbd_occlusion_sensor_grounded_v3_by_scene.csv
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

EPISODES_PATH = DATA_DIR / "rgbd_occlusion_sensor_grounded_v3_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "rgbd_occlusion_sensor_grounded_v3_summary.csv"
BY_SCENE_PATH = RESULTS_DIR / "rgbd_occlusion_sensor_grounded_v3_by_scene.csv"


# =============================================================================
# BASIC GEOMETRY
# =============================================================================

def create_box(center_xyz, half_extents, mass=0.0):
    c = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    v = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )

    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center_xyz,
    )


def create_floor():
    c = p.createCollisionShape(
        p.GEOM_PLANE
    )

    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
    )


# =============================================================================
# RAY SAMPLING
# =============================================================================

def sampled_target_rays(
    camera_xyz,
    target_center,
    target_half_extents,
    ny=9,
    nz=9,
):
    cx, cy, cz = target_center
    hx, hy, hz = target_half_extents

    starts = []
    surface_points = []
    ray_ends = []

    for iy in range(ny):
        fy = -1.0 + 2.0 * iy / max(1, ny - 1)

        for iz in range(nz):
            fz = -1.0 + 2.0 * iz / max(1, nz - 1)

            sy = cy + fy * hy * 0.92
            sz = cz + fz * hz * 0.92

            surface = (
                cx - hx,
                sy,
                sz,
            )

            endpoint = (
                cx + hx + 0.05,
                sy,
                sz,
            )

            starts.append(camera_xyz)
            surface_points.append(surface)
            ray_ends.append(endpoint)

    return starts, surface_points, ray_ends


# =============================================================================
# RGB-D PROXY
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
    ray_from, surface_points, ray_to = sampled_target_rays(
        camera_xyz,
        target_center,
        target_half_extents,
    )

    hits = p.rayTestBatch(
        ray_from,
        ray_to,
    )

    visible_count = 0
    valid_points = []
    noisy_depths = []

    cam_x, cam_y, cam_z = camera_xyz

    for surface, hit in zip(
        surface_points,
        hits,
    ):
        hit_uid = int(
            hit[0]
        )

        if hit_uid != target_id:
            continue

        visible_count += 1

        if rng.random() < depth_dropout_prob:
            continue

        dx = surface[0] - cam_x
        dy = surface[1] - cam_y
        dz = surface[2] - cam_z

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

        measured_depth = max(
            0.02,
            measured_depth,
        )

        scale = (
            measured_depth / true_depth
            if true_depth > 1e-9
            else 1.0
        )

        px = cam_x + dx * scale
        py = cam_y + dy * scale
        pz = cam_z + dz * scale

        valid_points.append(
            (px, py, pz)
        )

        noisy_depths.append(
            measured_depth
        )

    total = len(
        surface_points
    )

    valid_count = len(
        valid_points
    )

    visibility_fraction = (
        visible_count / total
        if total
        else 0.0
    )

    valid_depth_fraction = (
        valid_count / total
        if total
        else 0.0
    )

    if valid_points:
        face_x = sum(
            v[0] for v in valid_points
        ) / valid_count

        face_y = sum(
            v[1] for v in valid_points
        ) / valid_count

        face_z = sum(
            v[2] for v in valid_points
        ) / valid_count

        depth_mean = sum(
            noisy_depths
        ) / valid_count

        if valid_count > 1:
            depth_var = sum(
                (d - depth_mean) ** 2
                for d in noisy_depths
            ) / (
                valid_count - 1
            )

            depth_std = math.sqrt(
                max(
                    0.0,
                    depth_var,
                )
            )
        else:
            depth_std = 0.0
    else:
        face_x = float("nan")
        face_y = float("nan")
        face_z = float("nan")
        depth_mean = float("nan")
        depth_std = float("nan")

    return {
        "total_samples": total,
        "visible_count": visible_count,
        "valid_depth_count": valid_count,

        "visibility_fraction": visibility_fraction,
        "valid_depth_fraction": valid_depth_fraction,

        "depth_mean_m": depth_mean,
        "depth_std_m": depth_std,

        "estimated_face_x": face_x,
        "estimated_face_y": face_y,
        "estimated_face_z": face_z,
    }


# =============================================================================
# PERCEPTION STATE
# =============================================================================

def derive_perception_state(
    observation,
    nominal_target_xyz,
    target_half_extents,
    move_threshold_m=0.06,
    move_confidence_threshold=0.65,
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
        observation[
            "valid_depth_count"
        ] >= 4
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

        if math.isnan(
            depth_std
        ):
            stability_score = 0.0
        else:
            stability_score = max(
                0.0,
                1.0
                - depth_std / 0.05,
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

    # -------------------------------------------------------------------------
    # Critical V3 fix:
    # visible points represent the FRONT FACE, not target center.
    # Camera looks roughly along +x, so center is hx behind the front face.
    # -------------------------------------------------------------------------
    if detected:
        hx = target_half_extents[
            0
        ]

        estimated_center_x = (
            observation[
                "estimated_face_x"
            ]
            + hx
        )

        estimated_center_y = observation[
            "estimated_face_y"
        ]

        estimated_center_z = observation[
            "estimated_face_z"
        ]

        dx = (
            estimated_center_x
            - nominal_target_xyz[0]
        )

        dy = (
            estimated_center_y
            - nominal_target_xyz[1]
        )

        dz = (
            estimated_center_z
            - nominal_target_xyz[2]
        )

        estimated_shift_m = math.sqrt(
            dx * dx
            + dy * dy
            + dz * dz
        )

    else:
        estimated_center_x = float(
            "nan"
        )
        estimated_center_y = float(
            "nan"
        )
        estimated_center_z = float(
            "nan"
        )
        estimated_shift_m = float(
            "nan"
        )

    # -------------------------------------------------------------------------
    # Movement is tri-state:
    #   1  = moved
    #   0  = not moved
    #  -1  = unknown / perception too weak
    # -------------------------------------------------------------------------
    if (
        not detected
        or confidence
        < move_confidence_threshold
    ):
        movement_status = -1
        object_shifted = -1

    else:
        object_shifted = int(
            estimated_shift_m
            >= move_threshold_m
        )

        movement_status = object_shifted

    return {
        "object_detected": detected,
        "perception_confident": perception_confident,
        "perception_confidence": confidence,

        "estimated_target_x": estimated_center_x,
        "estimated_target_y": estimated_center_y,
        "estimated_target_z": estimated_center_z,

        "estimated_shift_m": estimated_shift_m,

        "object_shifted": object_shifted,
        "movement_status": movement_status,
        "movement_known": int(
            movement_status != -1
        ),
    }


# =============================================================================
# RANDOM SCENE GENERATION
# =============================================================================

def build_random_scene(
    rng
):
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
        target_xyz[1] += (
            rng.choice(
                [-1.0, 1.0]
            )
            * rng.uniform(
                0.08,
                0.18,
            )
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

    if scene in {
        "PARTIAL_OCCLUSION",
        "SHIFTED_PARTIAL_OCCLUSION",
    }:
        occ_x = rng.uniform(
            0.70,
            1.05,
        )

        side = rng.choice(
            [-1.0, 1.0]
        )

        occ_y = (
            target_xyz[1]
            + side
            * rng.uniform(
                0.07,
                0.13,
            )
        )

        occ_z = rng.uniform(
            0.36,
            0.54,
        )

        create_box(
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

    elif scene == "HEAVY_OCCLUSION":
        occ_x = rng.uniform(
            0.70,
            1.00,
        )

        create_box(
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

    elif scene == "FULL_OCCLUSION":
        occ_x = rng.uniform(
            0.70,
            1.00,
        )

        create_box(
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

    p.stepSimulation()

    return {
        "scene": scene,
        "camera_xyz": camera_xyz,
        "nominal_target_xyz": nominal_target_xyz,
        "target_xyz": target_xyz,
        "target_half": target_half,
        "target_id": target_id,
        "true_object_shifted": shifted_truth,
    }


# =============================================================================
# GROUND TRUTH
# =============================================================================

def noiseless_visibility_fraction(
    camera_xyz,
    target_id,
    target_xyz,
    target_half,
):
    ray_from, surface_points, ray_to = sampled_target_rays(
        camera_xyz,
        target_xyz,
        target_half,
    )

    hits = p.rayTestBatch(
        ray_from,
        ray_to,
    )

    visible = sum(
        1
        for hit in hits
        if int(
            hit[0]
        ) == target_id
    )

    return (
        visible
        / len(
            surface_points
        )
        if surface_points
        else 0.0
    )


def derive_truth(
    scene_data
):
    vis = noiseless_visibility_fraction(
        scene_data[
            "camera_xyz"
        ],
        scene_data[
            "target_id"
        ],
        scene_data[
            "target_xyz"
        ],
        scene_data[
            "target_half"
        ],
    )

    return {
        "true_visibility_fraction": vis,
        "true_object_detected": int(
            vis >= 0.08
        ),
        "true_perception_confident": int(
            vis >= 0.45
        ),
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
    print("=" * 120)
    print("RGB-D OCCLUSION SENSOR-GROUNDING STUDY V3")
    print("=" * 120)
    print(
        "Fix: target-center reconstruction + uncertainty-aware movement status"
    )
    print(
        f"Episodes: {args.episodes} | Seed: {args.seed}"
    )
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
                target_half_extents=scene_data[
                    "target_half"
                ],
            )

            truth = derive_truth(
                scene_data
            )

            detected_correct = int(
                derived[
                    "object_detected"
                ]
                == truth[
                    "true_object_detected"
                ]
            )

            confidence_correct = int(
                derived[
                    "perception_confident"
                ]
                == truth[
                    "true_perception_confident"
                ]
            )

            # Movement accuracy is evaluated two ways:
            # 1) coverage: fraction on which the sensor is willing to decide
            # 2) conditional accuracy: accuracy among decided cases
            if derived[
                "movement_known"
            ]:
                shifted_correct_known = int(
                    derived[
                        "object_shifted"
                    ]
                    == truth[
                        "true_object_shifted"
                    ]
                )
            else:
                shifted_correct_known = float(
                    "nan"
                )

            # Escalate if perception itself is weak OR movement is unknown.
            llm_escalation = int(
                derived[
                    "object_detected"
                ] == 0
                or derived[
                    "perception_confidence"
                ]
                < args.llm_confidence_threshold
                or derived[
                    "movement_known"
                ] == 0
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
                "shifted_correct_known": shifted_correct_known,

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
                    else f"{derived['estimated_shift_m']:.3f}"
                )

                move_text = (
                    "UNKNOWN"
                    if derived[
                        "movement_known"
                    ] == 0
                    else str(
                        derived[
                            "object_shifted"
                        ]
                    )
                )

                print(
                    f"[{ep:>4}/{args.episodes}] "
                    f"{scene_data['scene']:<27} | "
                    f"vis={obs['visibility_fraction']:.2f} | "
                    f"conf={derived['perception_confidence']:.2f} | "
                    f"shift={shift_text} | "
                    f"moved={move_text:<7} | "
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

    decided = df[
        df[
            "movement_known"
        ] == 1
    ]

    movement_coverage = (
        len(
            decided
        )
        / len(
            df
        )
        if len(
            df
        )
        else 0.0
    )

    conditional_shift_accuracy = (
        decided[
            "shifted_correct_known"
        ].mean()
        if len(
            decided
        )
        else float(
            "nan"
        )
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
            "metric": "movement_decision_coverage",
            "value": movement_coverage,
        },
        {
            "metric": "movement_accuracy_when_decided",
            "value": conditional_shift_accuracy,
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

    grouped_rows = []

    for scene, d in df.groupby(
        "scene",
        dropna=False,
    ):
        d_known = d[
            d[
                "movement_known"
            ] == 1
        ]

        grouped_rows.append({
            "scene": scene,
            "episodes": len(
                d
            ),
            "object_detection_accuracy": d[
                "detected_correct"
            ].mean(),
            "perception_confidence_accuracy": d[
                "confidence_correct"
            ].mean(),
            "movement_decision_coverage": (
                len(
                    d_known
                )
                / len(
                    d
                )
                if len(
                    d
                )
                else 0.0
            ),
            "movement_accuracy_when_decided": (
                d_known[
                    "shifted_correct_known"
                ].mean()
                if len(
                    d_known
                )
                else float(
                    "nan"
                )
            ),
            "mean_visibility_fraction": d[
                "visibility_fraction"
            ].mean(),
            "mean_perception_confidence": d[
                "perception_confidence"
            ].mean(),
            "llm_escalation_rate": d[
                "llm_escalation_candidate"
            ].mean(),
        })

    by_scene = pd.DataFrame(
        grouped_rows
    )

    by_scene.to_csv(
        BY_SCENE_PATH,
        index=False,
    )

    print()
    print("=" * 120)
    print("RGB-D SENSOR-GROUNDING V3 RESULTS")
    print("=" * 120)

    print(
        f"Object-detection accuracy: "
        f"{df['detected_correct'].mean()*100:.2f}%"
    )

    print(
        f"Perception-confidence accuracy: "
        f"{df['confidence_correct'].mean()*100:.2f}%"
    )

    print(
        f"Movement decision coverage: "
        f"{movement_coverage*100:.2f}%"
    )

    print(
        f"Movement accuracy when decided: "
        f"{conditional_shift_accuracy*100:.2f}%"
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
    print(
        f"  {EPISODES_PATH}"
    )
    print(
        f"  {SUMMARY_PATH}"
    )
    print(
        f"  {BY_SCENE_PATH}"
    )
    print()


if __name__ == "__main__":
    main()
