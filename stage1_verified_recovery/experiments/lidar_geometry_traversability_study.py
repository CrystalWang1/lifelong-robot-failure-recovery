r"""
experiments/lidar_geometry_traversability_study.py

Second sensor-grounding study: geometry-based local traversability.

Why this study
--------------
The first LiDAR study successfully detected "path blocked", but its
alternate-path label was still too coarse. In particular, NARROW_GAP scenes
were ambiguous because "an alternate path exists" depends on:

    robot footprint
    safety margin
    obstacle geometry
    local heading
    measured LiDAR range
    sensor noise

This version removes the scene-name rule for alternate-path ground truth.

Pipeline
--------
random physical obstacles
    -> PyBullet planar LiDAR
    -> optional range noise / dropout
    -> test candidate robot corridors from the scan
    -> estimate local traversability
    -> compare against geometry-derived physical ground truth
    -> flag ambiguous observations as LLM-escalation candidates

The scene name is retained ONLY for analysis. It is not used to decide
traversability.

Required existing file
----------------------
experiments/lidar_sensor_grounded_blockage_study.py

Recommended pilot
-----------------
py experiments\lidar_geometry_traversability_study.py --episodes 120 --seed 2027

Larger run
----------
py experiments\lidar_geometry_traversability_study.py --episodes 1200 --seed 2027

Outputs
-------
data/lidar_geometry_traversability_episodes.csv
results/lidar_geometry_traversability_summary.csv
results/lidar_geometry_traversability_by_scene.csv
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

EPISODES_PATH = DATA_DIR / "lidar_geometry_traversability_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "lidar_geometry_traversability_summary.csv"
BY_SCENE_PATH = RESULTS_DIR / "lidar_geometry_traversability_by_scene.csv"


# =============================================================================
# LOAD FIRST LIDAR STUDY
# =============================================================================

def load_base():
    if not BASE_PATH.exists():
        raise FileNotFoundError(
            f"Required prior LiDAR study not found:\n  {BASE_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "lidar_grounded_base",
        BASE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["lidar_grounded_base"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# SENSOR NOISE
# =============================================================================

def noisy_scan(scan, rng, sigma_m=0.015, dropout_prob=0.01, max_range=2.5):
    """
    Add small range noise and occasional missed returns.

    A dropout is represented as max-range, similar to a missed obstacle return.
    """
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

def robot_width_from_aabb(base_id):
    aabb_min, aabb_max = p.getAABB(base_id)
    return float(aabb_max[1] - aabb_min[1])


# =============================================================================
# GEOMETRY GROUND TRUTH
# =============================================================================

def point_in_expanded_aabb(x, y, aabb_min, aabb_max, half_required_width):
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
    heading_deg,
    obstacle_ids,
    half_required_width,
    horizon_m,
    step_m=0.04,
):
    """
    Privileged evaluation-only ground truth.

    The robot center is marched along a straight candidate heading.
    Obstacles are expanded by half the required robot corridor width.
    """
    theta = math.radians(heading_deg)

    s = 0.18

    while s <= horizon_m:
        x = base_xy[0] + s * math.cos(theta)
        y = base_xy[1] + s * math.sin(theta)

        for oid in obstacle_ids:
            try:
                aabb_min, aabb_max = p.getAABB(oid)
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


def geometry_traversability(
    base_id,
    obstacle_ids,
    required_width_m,
    horizon_m,
    heading_limit_deg,
    heading_step_deg,
):
    base_pos, base_quat = p.getBasePositionAndOrientation(base_id)
    base_yaw = p.getEulerFromQuaternion(base_quat)[2]

    feasible = []

    h = -heading_limit_deg
    while h <= heading_limit_deg + 1e-9:
        # Candidate headings are relative to robot forward direction.
        world_heading = math.degrees(base_yaw) + h

        if geometry_heading_feasible(
            (base_pos[0], base_pos[1]),
            world_heading,
            obstacle_ids,
            required_width_m / 2.0,
            horizon_m,
        ):
            feasible.append(float(h))

        h += heading_step_deg

    return feasible


# =============================================================================
# LIDAR-BASED CORRIDOR TEST
# =============================================================================

def min_range_in_angle_window(scan, center_deg, half_window_deg):
    d = scan[
        (scan["angle_deg"] >= center_deg - half_window_deg)
        & (scan["angle_deg"] <= center_deg + half_window_deg)
    ]

    if len(d) == 0:
        return 0.0

    return float(d["range_m"].min())


def lidar_heading_margin(
    scan,
    heading_deg,
    required_width_m,
    horizon_m,
):
    """
    Estimate whether a straight robot corridor is free using only LiDAR.

    At several distances along the proposed heading, determine the angular
    cone subtended by half the required robot width. If any return falls
    inside that cone before the sampled distance, the corridor is blocked.

    Returns:
        feasible: bool
        worst_margin_m: minimum (observed range - required distance)
    """
    half_width = required_width_m / 2.0

    sample_distances = [
        0.30,
        0.45,
        0.60,
        0.75,
        0.90,
        horizon_m,
    ]

    sample_distances = [
        d for d in sample_distances
        if d <= horizon_m + 1e-9
    ]

    margins = []

    for d in sample_distances:
        half_angle = math.degrees(
            math.atan2(
                half_width,
                max(0.05, d),
            )
        )

        observed_min = min_range_in_angle_window(
            scan,
            heading_deg,
            half_angle,
        )

        margin = observed_min - d
        margins.append(margin)

        if margin < 0.0:
            return False, float(min(margins))

    return True, float(min(margins))


def lidar_traversability(
    scan,
    required_width_m,
    horizon_m,
    heading_limit_deg,
    heading_step_deg,
):
    feasible = []
    margins = {}

    h = -heading_limit_deg

    while h <= heading_limit_deg + 1e-9:
        ok, margin = lidar_heading_margin(
            scan,
            h,
            required_width_m,
            horizon_m,
        )

        margins[round(float(h), 4)] = margin

        if ok:
            feasible.append(float(h))

        h += heading_step_deg

    return feasible, margins


# =============================================================================
# DERIVED FEATURES
# =============================================================================

def contiguous_span_deg(feasible_headings, step_deg):
    if not feasible_headings:
        return 0.0

    vals = sorted(feasible_headings)

    best_count = 1
    current_count = 1

    for a, b in zip(vals[:-1], vals[1:]):
        if abs((b - a) - step_deg) < 1e-6:
            current_count += 1
            best_count = max(best_count, current_count)
        else:
            current_count = 1

    return float(best_count * step_deg)


def best_heading(feasible_headings, margins):
    if not feasible_headings:
        return None, -999.0

    best = max(
        feasible_headings,
        key=lambda h: margins.get(round(float(h), 4), -999.0),
    )

    return float(best), float(
        margins[round(float(best), 4)]
    )


def sensor_confidence(
    estimated_available,
    feasible_headings,
    max_span_deg,
    best_margin_m,
):
    """
    Confidence intentionally falls near the geometric boundary.

    This is not a learned confidence model yet; it is an interpretable
    diagnostic score used to identify likely escalation cases.
    """
    if estimated_available:
        heading_support = min(
            1.0,
            len(feasible_headings) / 8.0,
        )

        span_support = min(
            1.0,
            max_span_deg / 24.0,
        )

        margin_support = min(
            1.0,
            max(0.0, best_margin_m) / 0.25,
        )

        c = (
            0.35 * heading_support
            + 0.35 * span_support
            + 0.30 * margin_support
        )
    else:
        # No feasible corridor: confidence is higher when the best
        # observed margin is clearly negative.
        deficit = max(
            0.0,
            -best_margin_m,
        )

        c = min(
            1.0,
            0.45 + deficit / 0.25,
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
        help="Safety margin on EACH side of the robot, in meters.",
    )

    ap.add_argument(
        "--horizon",
        type=float,
        default=1.05,
        help="Local traversability horizon in meters.",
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
        default=0.60,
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
    print("=" * 116)
    print("LIDAR GEOMETRY-BASED LOCAL TRAVERSABILITY STUDY")
    print("=" * 116)
    print(f"Episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print(
        f"Sensor noise sigma: {args.range_noise:.3f} m | "
        f"dropout: {args.dropout:.3f}"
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

            robot_width = robot_width_from_aabb(
                world.base_id
            )

            required_width = (
                robot_width
                + 2.0 * args.safety_margin
            )

            true_feasible = geometry_traversability(
                base_id=world.base_id,
                obstacle_ids=obstacle_ids,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
            )

            estimated_feasible, margins = lidar_traversability(
                scan=scan,
                required_width_m=required_width,
                horizon_m=args.horizon,
                heading_limit_deg=args.heading_limit,
                heading_step_deg=args.heading_step,
            )

            true_available = int(
                len(true_feasible) > 0
            )

            estimated_available = int(
                len(estimated_feasible) > 0
            )

            true_span = contiguous_span_deg(
                true_feasible,
                args.heading_step,
            )

            est_span = contiguous_span_deg(
                estimated_feasible,
                args.heading_step,
            )

            best_h, best_margin = best_heading(
                estimated_feasible,
                margins,
            )

            if best_h is None:
                # For non-traversable cases, find the least-bad candidate
                # so confidence can reflect how far below threshold it was.
                if margins:
                    best_key = max(
                        margins,
                        key=margins.get,
                    )
                    best_h = float(
                        best_key
                    )
                    best_margin = float(
                        margins[best_key]
                    )
                else:
                    best_h = 0.0
                    best_margin = -1.0

            confidence = sensor_confidence(
                estimated_available=estimated_available,
                feasible_headings=estimated_feasible,
                max_span_deg=est_span,
                best_margin_m=best_margin,
            )

            llm_escalation = int(
                confidence
                < args.llm_confidence_threshold
            )

            correct = int(
                estimated_available
                == true_available
            )

            lidar_features = base.extract_lidar_features(
                scan
            )

            row = {
                "episode": ep,
                "scene": scene,

                "robot_width_m": robot_width,
                "safety_margin_each_side_m": args.safety_margin,
                "required_corridor_width_m": required_width,
                "horizon_m": args.horizon,

                **lidar_features,

                "true_traversable": true_available,
                "estimated_traversable": estimated_available,
                "traversability_correct": correct,

                "true_feasible_heading_count": len(
                    true_feasible
                ),
                "estimated_feasible_heading_count": len(
                    estimated_feasible
                ),

                "true_max_contiguous_heading_span_deg": true_span,
                "estimated_max_contiguous_heading_span_deg": est_span,

                "estimated_best_heading_deg": best_h,
                "estimated_best_clearance_margin_m": best_margin,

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
                    f"est={estimated_available} | "
                    f"heads={len(estimated_feasible):>2} | "
                    f"span={est_span:>5.1f}° | "
                    f"best={best_h:>6.1f}° | "
                    f"margin={best_margin:+.3f} m | "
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

    overall_accuracy = df[
        "traversability_correct"
    ].mean()

    escalation_rate = df[
        "llm_escalation_candidate"
    ].mean()

    escalated = df[
        df["llm_escalation_candidate"] == 1
    ]

    routine = df[
        df["llm_escalation_candidate"] == 0
    ]

    summary = pd.DataFrame([
        {
            "group": "OVERALL",
            "episodes": len(df),
            "traversability_accuracy": overall_accuracy,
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
            "mean_sensor_confidence": (
                routine["sensor_confidence"].mean()
                if len(routine)
                else float("nan")
            ),
            "llm_escalation_rate": 0.0,
        },
        {
            "group": "AMBIGUOUS_LLM_CANDIDATE",
            "episodes": len(escalated),
            "traversability_accuracy": (
                escalated["traversability_correct"].mean()
                if len(escalated)
                else float("nan")
            ),
            "mean_sensor_confidence": (
                escalated["sensor_confidence"].mean()
                if len(escalated)
                else float("nan")
            ),
            "llm_escalation_rate": 1.0,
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
            mean_estimated_heading_span_deg=(
                "estimated_max_contiguous_heading_span_deg",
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
    print("=" * 116)
    print("GEOMETRY-BASED TRAVERSABILITY RESULTS")
    print("=" * 116)

    print(
        f"Overall traversability accuracy: "
        f"{overall_accuracy * 100:.2f}%"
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

    if len(escalated):
        print(
            f"Ambiguous-case accuracy: "
            f"{escalated['traversability_correct'].mean() * 100:.2f}% "
            f"(n={len(escalated)})"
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
