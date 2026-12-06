r"""
experiments/lidar_conservative_occupancy_study.py

Fourth LiDAR realism study:
conservative occupancy inflation for safer traversability decisions.

Motivation
----------
The point-cloud swept-footprint study improved confidence separation but still
produced unsafe false positives, especially for PARTIAL_CENTER and PARTIAL_RIGHT.
The reason is realistic: a sparse planar LiDAR sees obstacle surfaces, not the
full hidden obstacle volume. A path can appear geometrically open even though
the true obstacle body still clips the robot footprint.

This study keeps the sensor-only estimate, but conservatively inflates each
LiDAR hit by an uncertainty/occlusion padding before testing candidate paths.

Pipeline
--------
random physical obstacle
 -> noisy planar LiDAR
 -> local XY hit cloud
 -> robot footprint + safety margin
 -> extra occupancy inflation around LiDAR hits
 -> candidate-heading swept-footprint test
 -> confidence / escalation flag
 -> compare against privileged geometry ground truth

Recommended pilot:
    py experiments\lidar_conservative_occupancy_study.py --episodes 120 --seed 2027

Try a more conservative padding:
    py experiments\lidar_conservative_occupancy_study.py --episodes 120 --seed 2027 --occupancy-padding 0.10

Outputs
-------
data/lidar_conservative_occupancy_episodes.csv
results/lidar_conservative_occupancy_summary.csv
results/lidar_conservative_occupancy_by_scene.csv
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

PREV_PATH = EXPERIMENTS_DIR / "lidar_pointcloud_swept_footprint_study.py"

EPISODES_PATH = DATA_DIR / "lidar_conservative_occupancy_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "lidar_conservative_occupancy_summary.csv"
BY_SCENE_PATH = RESULTS_DIR / "lidar_conservative_occupancy_by_scene.csv"


def load_previous():
    if not PREV_PATH.exists():
        raise FileNotFoundError(
            f"Required prior script not found:\n  {PREV_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "lidar_swept_prev",
        PREV_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidar_swept_prev"] = module
    spec.loader.exec_module(module)
    return module


def conservative_swept_margin(
    points,
    heading_deg,
    robot_length_m,
    required_width_m,
    horizon_m,
    occupancy_padding_m,
):
    """
    Conservative sensor-only test.

    Compared with the previous swept-footprint calculation, each observed
    obstacle point is expanded by occupancy_padding_m. This represents:
      - LiDAR angular sparsity
      - range error
      - unobserved obstacle volume behind the visible surface
      - calibration/localization uncertainty

    Returns:
        feasible
        signed margin
        number of intruding points
    """
    theta = math.radians(heading_deg)
    c = math.cos(theta)
    s = math.sin(theta)

    half_width = required_width_m / 2.0 + occupancy_padding_m
    half_length = robot_length_m / 2.0 + occupancy_padding_m

    x_start = -0.15
    x_end = horizon_m + half_length

    min_margin = float("inf")
    intruding = 0

    for px, py in points:
        # point in candidate-path frame
        xh = c * px + s * py
        yh = -s * px + c * py

        if xh < x_start - occupancy_padding_m or xh > x_end:
            continue

        lateral_margin = abs(yh) - half_width
        min_margin = min(min_margin, lateral_margin)

        if lateral_margin < 0.0:
            intruding += 1

    if min_margin == float("inf"):
        min_margin = 2.5

    return intruding == 0, float(min_margin), intruding


def evaluate_headings(
    points,
    robot_length_m,
    required_width_m,
    horizon_m,
    heading_limit_deg,
    heading_step_deg,
    occupancy_padding_m,
):
    feasible = []
    margins = {}
    intrusions = {}

    h = -heading_limit_deg
    while h <= heading_limit_deg + 1e-9:
        ok, margin, n = conservative_swept_margin(
            points=points,
            heading_deg=h,
            robot_length_m=robot_length_m,
            required_width_m=required_width_m,
            horizon_m=horizon_m,
            occupancy_padding_m=occupancy_padding_m,
        )

        key = round(float(h), 4)
        margins[key] = margin
        intrusions[key] = n

        if ok:
            feasible.append(float(h))

        h += heading_step_deg

    return feasible, margins, intrusions


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2027)

    ap.add_argument(
        "--safety-margin",
        type=float,
        default=0.06,
        help="Safety margin on EACH side of robot.",
    )

    ap.add_argument(
        "--occupancy-padding",
        type=float,
        default=0.10,
        help="Extra conservative inflation around LiDAR hits.",
    )

    ap.add_argument("--horizon", type=float, default=1.05)
    ap.add_argument("--heading-limit", type=float, default=50.0)
    ap.add_argument("--heading-step", type=float, default=2.0)

    ap.add_argument("--range-noise", type=float, default=0.015)
    ap.add_argument("--dropout", type=float, default=0.01)

    ap.add_argument(
        "--llm-confidence-threshold",
        type=float,
        default=0.65,
    )

    return ap.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    prev = load_previous()
    base = prev.load_base()
    env = base.load_env()

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not connect to PyBullet.")

    rows = []

    print()
    print("=" * 120)
    print("LIDAR CONSERVATIVE OCCUPANCY-INFLATION STUDY")
    print("=" * 120)
    print(f"Episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print(
        f"Range noise sigma={args.range_noise:.3f} m | "
        f"dropout={args.dropout:.3f} | "
        f"occupancy padding={args.occupancy_padding:.3f} m"
    )
    print()

    try:
        for ep in range(1, args.episodes + 1):
            world, scene, obstacle_ids = base.randomize_obstacle_scene(
                env,
                rng,
            )

            raw_scan = base.simulate_lidar(world.base_id)

            scan = prev.noisy_scan(
                raw_scan,
                rng,
                sigma_m=args.range_noise,
                dropout_prob=args.dropout,
            )

            robot_length, robot_width = prev.robot_footprint_from_aabb(
                world.base_id
            )

            required_width = (
                robot_width + 2.0 * args.safety_margin
            )

            points = prev.scan_to_local_points(scan)

            est_feasible, margins, intrusions = evaluate_headings(
                points=points,
                robot_length_m=robot_length,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
                occupancy_padding_m=args.occupancy_padding,
            )

            true_feasible = prev.geometry_feasible_headings(
                base_id=world.base_id,
                obstacle_ids=obstacle_ids,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
            )

            est_available = int(len(est_feasible) > 0)
            true_available = int(len(true_feasible) > 0)

            est_span = prev.contiguous_span_deg(
                est_feasible,
                args.heading_step,
            )

            true_span = prev.contiguous_span_deg(
                true_feasible,
                args.heading_step,
            )

            best_h, best_margin = prev.best_heading(
                est_feasible,
                margins,
            )

            confidence = prev.compute_confidence(
                estimated_available=est_available,
                feasible_headings=est_feasible,
                heading_span_deg=est_span,
                best_margin_m=best_margin,
                num_points=len(points),
                required_width_m=required_width,
            )

            llm_escalation = int(
                confidence < args.llm_confidence_threshold
            )

            correct = int(
                est_available == true_available
            )

            best_key = round(float(best_h), 4)

            row = {
                "episode": ep,
                "scene": scene,

                "robot_length_m": robot_length,
                "robot_width_m": robot_width,
                "required_corridor_width_m": required_width,
                "occupancy_padding_m": args.occupancy_padding,

                "point_count": len(points),

                "true_traversable": true_available,
                "estimated_traversable": est_available,
                "traversability_correct": correct,

                "true_feasible_heading_count": len(true_feasible),
                "estimated_feasible_heading_count": len(est_feasible),

                "true_heading_span_deg": true_span,
                "estimated_heading_span_deg": est_span,

                "best_heading_deg": best_h,
                "best_heading_margin_m": best_margin,

                "best_heading_intruding_points": int(
                    intrusions.get(best_key, 0)
                ),

                "sensor_confidence": confidence,
                "llm_escalation_candidate": llm_escalation,
            }

            rows.append(row)

            if ep <= 8 or ep % 25 == 0 or ep == args.episodes:
                print(
                    f"[{ep:>4}/{args.episodes}] "
                    f"{scene:<15} | "
                    f"true={true_available} "
                    f"est={est_available} | "
                    f"pts={len(points):>3} | "
                    f"heads={len(est_feasible):>2} | "
                    f"span={est_span:>5.1f}° | "
                    f"best={best_h:>6.1f}° | "
                    f"margin={best_margin:+.3f} | "
                    f"conf={confidence:.2f} | "
                    f"LLM={'YES' if llm_escalation else 'no'}"
                )

    finally:
        p.disconnect()

    df = pd.DataFrame(rows)
    df.to_csv(EPISODES_PATH, index=False)

    false_positive = df[
        (df["estimated_traversable"] == 1)
        & (df["true_traversable"] == 0)
    ]

    false_negative = df[
        (df["estimated_traversable"] == 0)
        & (df["true_traversable"] == 1)
    ]

    routine = df[df["llm_escalation_candidate"] == 0]
    ambiguous = df[df["llm_escalation_candidate"] == 1]

    overall_accuracy = float(
        df["traversability_correct"].mean()
    )

    escalation_rate = float(
        df["llm_escalation_candidate"].mean()
    )

    summary = pd.DataFrame([
        {
            "group": "OVERALL",
            "episodes": len(df),
            "traversability_accuracy": overall_accuracy,
            "unsafe_false_positive_count": len(false_positive),
            "false_negative_count": len(false_negative),
            "mean_sensor_confidence": df["sensor_confidence"].mean(),
            "llm_escalation_rate": escalation_rate,
        },
        {
            "group": "ROUTINE_HIGH_CONFIDENCE",
            "episodes": len(routine),
            "traversability_accuracy": (
                routine["traversability_correct"].mean()
                if len(routine)
                else float("nan")
            ),
            "unsafe_false_positive_count": int(
                (
                    (routine["estimated_traversable"] == 1)
                    & (routine["true_traversable"] == 0)
                ).sum()
            ),
            "false_negative_count": int(
                (
                    (routine["estimated_traversable"] == 0)
                    & (routine["true_traversable"] == 1)
                ).sum()
            ),
            "mean_sensor_confidence": (
                routine["sensor_confidence"].mean()
                if len(routine)
                else float("nan")
            ),
            "llm_escalation_rate": 0.0,
        },
        {
            "group": "AMBIGUOUS_LLM_CANDIDATE",
            "episodes": len(ambiguous),
            "traversability_accuracy": (
                ambiguous["traversability_correct"].mean()
                if len(ambiguous)
                else float("nan")
            ),
            "unsafe_false_positive_count": int(
                (
                    (ambiguous["estimated_traversable"] == 1)
                    & (ambiguous["true_traversable"] == 0)
                ).sum()
            ),
            "false_negative_count": int(
                (
                    (ambiguous["estimated_traversable"] == 0)
                    & (ambiguous["true_traversable"] == 1)
                ).sum()
            ),
            "mean_sensor_confidence": (
                ambiguous["sensor_confidence"].mean()
                if len(ambiguous)
                else float("nan")
            ),
            "llm_escalation_rate": 1.0,
        },
    ])

    summary.to_csv(SUMMARY_PATH, index=False)

    by_scene = (
        df.groupby("scene", dropna=False)
        .agg(
            episodes=("episode", "count"),
            traversability_accuracy=("traversability_correct", "mean"),
            true_traversable_rate=("true_traversable", "mean"),
            estimated_traversable_rate=("estimated_traversable", "mean"),
            mean_sensor_confidence=("sensor_confidence", "mean"),
            llm_escalation_rate=("llm_escalation_candidate", "mean"),
            mean_heading_span_deg=("estimated_heading_span_deg", "mean"),
        )
        .reset_index()
    )

    by_scene.to_csv(BY_SCENE_PATH, index=False)

    print()
    print("=" * 120)
    print("CONSERVATIVE OCCUPANCY RESULTS")
    print("=" * 120)
    print(
        f"Overall traversability accuracy: "
        f"{overall_accuracy * 100:.2f}%"
    )
    print(
        f"Unsafe false traversable: "
        f"{len(false_positive)}"
    )
    print(
        f"False blocked: "
        f"{len(false_negative)}"
    )
    print(
        f"LLM-escalation candidate rate: "
        f"{escalation_rate * 100:.2f}%"
    )

    if len(routine):
        print(
            f"High-confidence routine accuracy: "
            f"{routine['traversability_correct'].mean() * 100:.2f}% "
            f"(n={len(routine)})"
        )

    if len(ambiguous):
        print(
            f"Ambiguous-case accuracy: "
            f"{ambiguous['traversability_correct'].mean() * 100:.2f}% "
            f"(n={len(ambiguous)})"
        )

    print()
    print("By scene:")
    print(by_scene.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_SCENE_PATH}")
    print()


if __name__ == "__main__":
    main()
