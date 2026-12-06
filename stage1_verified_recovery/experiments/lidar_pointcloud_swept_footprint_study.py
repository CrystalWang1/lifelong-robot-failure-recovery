r"""
experiments/lidar_pointcloud_swept_footprint_study.py

Third sensor-grounding study:
LiDAR point cloud + robot-footprint swept-corridor traversability.

Motivation
----------
The previous geometry study showed a critical failure mode:
some PARTIAL_CENTER / PARTIAL_RIGHT scenes were classified as traversable
with high confidence even when the robot footprint could not actually pass.

This version replaces the angular-sector approximation with:

    LiDAR rays
      -> local XY hit points
      -> obstacle point cloud
      -> candidate robot headings
      -> swept rectangular robot footprint
      -> minimum point-to-corridor clearance
      -> traversability + confidence

The scene name is used ONLY for analysis. The traversability estimate is
computed entirely from the simulated LiDAR scan and the robot footprint.

Recommended pilot:
    py experiments\lidar_pointcloud_swept_footprint_study.py --episodes 120 --seed 2027

Larger run:
    py experiments\lidar_pointcloud_swept_footprint_study.py --episodes 1200 --seed 2027

Outputs
-------
data/lidar_pointcloud_swept_episodes.csv
results/lidar_pointcloud_swept_summary.csv
results/lidar_pointcloud_swept_by_scene.csv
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

BASE_PATH = EXPERIMENTS_DIR / "lidar_sensor_grounded_blockage_study.py"

EPISODES_PATH = DATA_DIR / "lidar_pointcloud_swept_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "lidar_pointcloud_swept_summary.csv"
BY_SCENE_PATH = RESULTS_DIR / "lidar_pointcloud_swept_by_scene.csv"


# =============================================================================
# LOAD PRIOR LIDAR STUDY
# =============================================================================

def load_base():
    if not BASE_PATH.exists():
        raise FileNotFoundError(
            f"Required prior LiDAR study not found:\n  {BASE_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "lidar_sensor_base",
        BASE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidar_sensor_base"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# NOISE
# =============================================================================

def noisy_scan(scan, rng, sigma_m=0.015, dropout_prob=0.01, max_range=2.5):
    out = scan.copy()
    noisy_ranges = []

    for r in out["range_m"].tolist():
        if rng.random() < dropout_prob:
            nr = max_range
        else:
            nr = float(r) + rng.gauss(0.0, sigma_m)

        nr = max(0.02, min(max_range, nr))
        noisy_ranges.append(nr)

    out["range_m"] = noisy_ranges
    return out


# =============================================================================
# ROBOT FOOTPRINT
# =============================================================================

def robot_footprint_from_aabb(base_id):
    aabb_min, aabb_max = p.getAABB(base_id)

    length = float(aabb_max[0] - aabb_min[0])
    width = float(aabb_max[1] - aabb_min[1])

    return length, width


# =============================================================================
# POINT CLOUD
# =============================================================================

def scan_to_local_points(scan, max_range=2.5):
    """
    Convert LiDAR rays into robot-local XY obstacle points.

    Forward = +x
    Left    = +y
    """
    points = []

    for _, row in scan.iterrows():
        r = float(row["range_m"])

        if r >= max_range * 0.995:
            continue

        a = math.radians(float(row["angle_deg"]))

        x = r * math.cos(a)
        y = r * math.sin(a)

        points.append((x, y))

    return points


# =============================================================================
# SWEPT FOOTPRINT TEST
# =============================================================================

def transform_point_to_candidate_frame(px, py, heading_deg):
    """
    Rotate point into frame aligned with candidate heading.
    """
    theta = math.radians(heading_deg)

    c = math.cos(theta)
    s = math.sin(theta)

    xh = c * px + s * py
    yh = -s * px + c * py

    return xh, yh


def swept_corridor_margin(
    points,
    heading_deg,
    robot_length_m,
    required_width_m,
    horizon_m,
):
    """
    Straight-line swept footprint approximation.

    A candidate path is considered blocked if any LiDAR obstacle point lies
    inside the swept rectangular region:

        longitudinal extent:
            from slightly ahead of current center to horizon + half robot length

        lateral extent:
            +/- required_width / 2

    Returns:
        feasible : bool
        min_margin_m : signed minimum lateral/longitudinal safety margin
                       positive = clear
                       negative = obstacle intrudes into corridor
        intruding_points : count
    """
    half_width = required_width_m / 2.0
    half_length = robot_length_m / 2.0

    x_start = -0.15
    x_end = horizon_m + half_length

    intruding = 0
    best_signed_margin = float("inf")

    for px, py in points:
        xh, yh = transform_point_to_candidate_frame(
            px,
            py,
            heading_deg,
        )

        # Only consider points that overlap longitudinally with swept path.
        if xh < x_start or xh > x_end:
            continue

        lateral_margin = abs(yh) - half_width

        if lateral_margin < best_signed_margin:
            best_signed_margin = lateral_margin

        if lateral_margin < 0.0:
            intruding += 1

    if best_signed_margin == float("inf"):
        best_signed_margin = 2.5

    feasible = intruding == 0

    return feasible, float(best_signed_margin), intruding


def evaluate_candidate_headings(
    points,
    robot_length_m,
    required_width_m,
    horizon_m,
    heading_limit_deg,
    heading_step_deg,
):
    feasible = []
    margins = {}
    intrusions = {}

    h = -heading_limit_deg

    while h <= heading_limit_deg + 1e-9:
        ok, margin, n_intrude = swept_corridor_margin(
            points=points,
            heading_deg=h,
            robot_length_m=robot_length_m,
            required_width_m=required_width_m,
            horizon_m=horizon_m,
        )

        key = round(float(h), 4)
        margins[key] = margin
        intrusions[key] = n_intrude

        if ok:
            feasible.append(float(h))

        h += heading_step_deg

    return feasible, margins, intrusions


# =============================================================================
# CONTIGUOUS HEADING SUPPORT
# =============================================================================

def contiguous_span_deg(feasible_headings, step_deg):
    if not feasible_headings:
        return 0.0

    vals = sorted(feasible_headings)

    best = 1
    current = 1

    for a, b in zip(vals[:-1], vals[1:]):
        if abs((b - a) - step_deg) < 1e-6:
            current += 1
            best = max(best, current)
        else:
            current = 1

    return float(best * step_deg)


def best_heading(feasible, margins):
    if feasible:
        h = max(
            feasible,
            key=lambda x: margins[round(float(x), 4)],
        )
        return float(h), float(
            margins[round(float(h), 4)]
        )

    if not margins:
        return 0.0, -1.0

    best_key = max(
        margins,
        key=margins.get,
    )

    return float(best_key), float(
        margins[best_key]
    )


# =============================================================================
# PRIVILEGED PHYSICAL GROUND TRUTH
# =============================================================================

def point_in_expanded_aabb(
    x,
    y,
    aabb_min,
    aabb_max,
    half_required_width,
):
    return (
        aabb_min[0] - half_required_width
        <= x
        <= aabb_max[0] + half_required_width
        and
        aabb_min[1] - half_required_width
        <= y
        <= aabb_max[1] + half_required_width
    )


def geometry_heading_feasible(
    base_xy,
    base_yaw_deg,
    relative_heading_deg,
    obstacle_ids,
    required_width_m,
    horizon_m,
    step_m=0.03,
):
    world_heading = math.radians(
        base_yaw_deg + relative_heading_deg
    )

    half_required_width = (
        required_width_m / 2.0
    )

    s = 0.18

    while s <= horizon_m:
        x = (
            base_xy[0]
            + s * math.cos(world_heading)
        )
        y = (
            base_xy[1]
            + s * math.sin(world_heading)
        )

        for oid in obstacle_ids:
            try:
                aabb_min, aabb_max = p.getAABB(
                    oid
                )
            except Exception:
                continue

            if point_in_expanded_aabb(
                x,
                y,
                aabb_min,
                aabb_max,
                half_required_width,
            ):
                return False

        s += step_m

    return True


def geometry_feasible_headings(
    base_id,
    obstacle_ids,
    required_width_m,
    horizon_m,
    heading_limit_deg,
    heading_step_deg,
):
    base_pos, base_quat = p.getBasePositionAndOrientation(
        base_id
    )
    base_yaw_deg = math.degrees(
        p.getEulerFromQuaternion(
            base_quat
        )[2]
    )

    feasible = []

    h = -heading_limit_deg

    while h <= heading_limit_deg + 1e-9:
        ok = geometry_heading_feasible(
            base_xy=(
                base_pos[0],
                base_pos[1],
            ),
            base_yaw_deg=base_yaw_deg,
            relative_heading_deg=h,
            obstacle_ids=obstacle_ids,
            required_width_m=required_width_m,
            horizon_m=horizon_m,
        )

        if ok:
            feasible.append(float(h))

        h += heading_step_deg

    return feasible


# =============================================================================
# CONFIDENCE
# =============================================================================

def compute_confidence(
    estimated_available,
    feasible_headings,
    heading_span_deg,
    best_margin_m,
    num_points,
    required_width_m,
):
    """
    Confidence should fall near footprint-clearance boundaries.

    This is intentionally conservative:
      - few feasible headings -> lower confidence
      - narrow feasible span -> lower confidence
      - small point-cloud margin -> lower confidence
      - sparse point cloud -> lower confidence
    """
    point_support = min(
        1.0,
        num_points / 25.0,
    )

    if estimated_available:
        heading_support = min(
            1.0,
            len(feasible_headings) / 10.0,
        )

        span_support = min(
            1.0,
            heading_span_deg / 30.0,
        )

        margin_support = min(
            1.0,
            max(0.0, best_margin_m)
            / max(0.02, required_width_m * 0.35),
        )

        c = (
            0.30 * heading_support
            + 0.30 * span_support
            + 0.30 * margin_support
            + 0.10 * point_support
        )

    else:
        intrusion_strength = min(
            1.0,
            max(0.0, -best_margin_m)
            / max(0.02, required_width_m * 0.35),
        )

        c = (
            0.65 * intrusion_strength
            + 0.35 * point_support
        )

    return float(
        max(0.0, min(1.0, c))
    )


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
        "--safety-margin",
        type=float,
        default=0.06,
        help="Safety margin on EACH side of robot.",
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
        "--dropout",
        type=float,
        default=0.01,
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

    base = load_base()
    env = base.load_env()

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
    print("LIDAR POINT-CLOUD + SWEPT-FOOTPRINT TRAVERSABILITY STUDY")
    print("=" * 118)
    print(f"Episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print(
        f"Noise sigma={args.range_noise:.3f} m | "
        f"dropout={args.dropout:.3f}"
    )
    print()

    try:
        for ep in range(
            1,
            args.episodes + 1,
        ):
            world, scene, obstacle_ids = base.randomize_obstacle_scene(
                env,
                rng,
            )

            raw_scan = base.simulate_lidar(
                world.base_id,
            )

            scan = noisy_scan(
                raw_scan,
                rng,
                sigma_m=args.range_noise,
                dropout_prob=args.dropout,
            )

            robot_length, robot_width = robot_footprint_from_aabb(
                world.base_id
            )

            required_width = (
                robot_width
                + 2.0 * args.safety_margin
            )

            points = scan_to_local_points(
                scan
            )

            est_feasible, margins, intrusions = evaluate_candidate_headings(
                points=points,
                robot_length_m=robot_length,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
            )

            true_feasible = geometry_feasible_headings(
                base_id=world.base_id,
                obstacle_ids=obstacle_ids,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
            )

            est_available = int(
                len(est_feasible) > 0
            )

            true_available = int(
                len(true_feasible) > 0
            )

            est_span = contiguous_span_deg(
                est_feasible,
                args.heading_step,
            )

            true_span = contiguous_span_deg(
                true_feasible,
                args.heading_step,
            )

            best_h, best_margin = best_heading(
                est_feasible,
                margins,
            )

            confidence = compute_confidence(
                estimated_available=est_available,
                feasible_headings=est_feasible,
                heading_span_deg=est_span,
                best_margin_m=best_margin,
                num_points=len(points),
                required_width_m=required_width,
            )

            llm_escalation = int(
                confidence
                < args.llm_confidence_threshold
            )

            correct = int(
                est_available
                == true_available
            )

            raw_features = base.extract_lidar_features(
                scan
            )

            best_key = round(
                float(best_h),
                4,
            )

            row = {
                "episode": ep,
                "scene": scene,

                "robot_length_m": robot_length,
                "robot_width_m": robot_width,
                "required_corridor_width_m": required_width,
                "safety_margin_each_side_m": args.safety_margin,

                "point_count": len(points),

                **raw_features,

                "true_traversable": true_available,
                "estimated_traversable": est_available,
                "traversability_correct": correct,

                "true_feasible_heading_count": len(
                    true_feasible
                ),
                "estimated_feasible_heading_count": len(
                    est_feasible
                ),

                "true_heading_span_deg": true_span,
                "estimated_heading_span_deg": est_span,

                "best_heading_deg": best_h,
                "best_heading_margin_m": best_margin,

                "best_heading_intruding_points": int(
                    intrusions.get(
                        best_key,
                        0,
                    )
                ),

                "sensor_confidence": confidence,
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

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    overall_accuracy = float(
        df["traversability_correct"].mean()
    )

    escalation_rate = float(
        df["llm_escalation_candidate"].mean()
    )

    routine = df[
        df["llm_escalation_candidate"] == 0
    ]

    ambiguous = df[
        df["llm_escalation_candidate"] == 1
    ]

    false_positive = df[
        (df["estimated_traversable"] == 1)
        & (df["true_traversable"] == 0)
    ]

    false_negative = df[
        (df["estimated_traversable"] == 0)
        & (df["true_traversable"] == 1)
    ]

    summary = pd.DataFrame([
        {
            "group": "OVERALL",
            "episodes": len(df),
            "traversability_accuracy": overall_accuracy,
            "mean_sensor_confidence": df["sensor_confidence"].mean(),
            "llm_escalation_rate": escalation_rate,
            "false_positive_count": len(false_positive),
            "false_negative_count": len(false_negative),
        },
        {
            "group": "ROUTINE_HIGH_CONFIDENCE",
            "episodes": len(routine),
            "traversability_accuracy": (
                routine["traversability_correct"].mean()
                if len(routine)
                else float("nan")
            ),
            "mean_sensor_confidence": (
                routine["sensor_confidence"].mean()
                if len(routine)
                else float("nan")
            ),
            "llm_escalation_rate": 0.0,
            "false_positive_count": int(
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
        },
        {
            "group": "AMBIGUOUS_LLM_CANDIDATE",
            "episodes": len(ambiguous),
            "traversability_accuracy": (
                ambiguous["traversability_correct"].mean()
                if len(ambiguous)
                else float("nan")
            ),
            "mean_sensor_confidence": (
                ambiguous["sensor_confidence"].mean()
                if len(ambiguous)
                else float("nan")
            ),
            "llm_escalation_rate": 1.0,
            "false_positive_count": int(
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
        },
    ])

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    by_scene = (
        df.groupby(
            "scene",
            dropna=False,
        )
        .agg(
            episodes=("episode", "count"),
            traversability_accuracy=(
                "traversability_correct",
                "mean",
            ),
            true_traversable_rate=(
                "true_traversable",
                "mean",
            ),
            estimated_traversable_rate=(
                "estimated_traversable",
                "mean",
            ),
            mean_sensor_confidence=(
                "sensor_confidence",
                "mean",
            ),
            llm_escalation_rate=(
                "llm_escalation_candidate",
                "mean",
            ),
            mean_heading_span_deg=(
                "estimated_heading_span_deg",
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
    print("POINT-CLOUD SWEPT-FOOTPRINT RESULTS")
    print("=" * 118)

    print(
        f"Overall traversability accuracy: "
        f"{overall_accuracy*100:.2f}%"
    )

    print(
        f"False traversable (unsafe false positives): "
        f"{len(false_positive)}"
    )

    print(
        f"False blocked (false negatives): "
        f"{len(false_negative)}"
    )

    print(
        f"LLM-escalation candidate rate: "
        f"{escalation_rate*100:.2f}%"
    )

    if len(routine):
        print(
            f"High-confidence routine accuracy: "
            f"{routine['traversability_correct'].mean()*100:.2f}% "
            f"(n={len(routine)})"
        )

    if len(ambiguous):
        print(
            f"Ambiguous-case accuracy: "
            f"{ambiguous['traversability_correct'].mean()*100:.2f}% "
            f"(n={len(ambiguous)})"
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
